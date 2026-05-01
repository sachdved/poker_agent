import sys
sys.path.insert(0, '../src')

import torch
import numpy
from ml_modules import *
from sequence_modules import *
from llm_modules import *
from agent import *
from simulation import *
from utils import *
from ml_ops_utils import *
from hand_strength import *
import gc

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Running on: {device}')

# ---- Hyperparameters ----
num_players = 2
feature_dim = 128
seq_embed_dim = 32
max_seq_len = 128
num_streets = 4

num_layers = 2
num_heads = 4
ff_dim = feature_dim * 4

small_blind = 1
big_blind = 2
starting_stack_sizes = 400
batch_size = 1024

learning_rate = 3e-4
entropy_coef = 0.05
num_outer_steps = 150
num_rollouts = 16
grad_clip = 1.0

action_validator = PokerActionValidator(
    num_players=num_players,
    small_blind=small_blind,
    big_blind=big_blind,
    starting_stack_sizes=starting_stack_sizes
)

def build_agent(num_players, feature_dim, seq_embed_dim, max_seq_len, num_streets, num_layers, num_heads, ff_dim, device):
    cards = Cards(embedding_dim=feature_dim // 2, device=device)
    street_embedder = StreetPositionalEncoding(
        num_streets=num_streets, embedding_dim=seq_embed_dim,
        max_seq_len=max_seq_len, device=device
    )
    table_position_embedder = TablePositionalEncoding(
        num_players=num_players, embedding_dim=seq_embed_dim,
        max_seq_len=max_seq_len, device=device
    )
    action_embedder = ActionEncoding(
        embedding_dim=seq_embed_dim, max_seq_len=max_seq_len, device=device
    )
    pot_size_embedder = PotSizeSequenceEmbedder(
        max_seq_len=max_seq_len, pad_value=-1, device=device
    )
    poker_sequence_embedder = PokerSequenceEmbedder(
        street_input_dimension=seq_embed_dim,
        table_position_input_dimension=seq_embed_dim,
        action_input_dimension=seq_embed_dim,
        latent_dimensions=[seq_embed_dim * 2, feature_dim],
        device=device
    )
    llm = PokerTransformer(
        hidden_dim=feature_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        ff_dim=ff_dim,
        dropout=0.1,
        device=device,
    )
    self_position_embedder = SelfPositionEmbedder(
        number_of_positions=num_players, embedding_dim=feature_dim, device=device
    )
    policy_model = PolicyModel(
        num_players=num_players,
        self_position_embedder=self_position_embedder,
        active_players_hidden_dims=[128],
        stack_size_hidden_dims=[128],
        card_embeddings_hidden_dims=[feature_dim],
        final_output_hidden_dims=[256, 128],
        value_output_hidden_dims=[256, 128],
        feature_dim=feature_dim,
        card_embedding_dim=feature_dim,
        dropout_rate=0.0,
        device=device,
    )
    agent = PokerAgent(
        cards, street_embedder, table_position_embedder,
        action_embedder, pot_size_embedder, poker_sequence_embedder,
        llm, policy_model, device=device
    )
    return agent

agents = [build_agent(num_players, feature_dim, seq_embed_dim, max_seq_len, num_streets, num_layers, num_heads, ff_dim, device) for _ in range(num_players)]
optimizers = [torch.optim.AdamW(agent.parameters(), lr=learning_rate) for agent in agents]

total_params = sum(p.numel() for p in agents[0].parameters())
print(f'Params per agent: {total_params:,}')

def place_cards_at_front(deck, card_values):
    deck = deck.clone()
    for i, card_val in enumerate(card_values):
        current_pos = torch.where(deck == card_val)[1]
        deck[0, current_pos] = deck[0, i].clone()
        deck[0, i] = card_val
    return deck

def build_hand(num_players, batch_size, agents, small_blind, big_blind,
               starting_stack_sizes, hand_counter, max_seq_len,
               deck_order_shuffled, device):
    seated_agents = [agents[i % len(agents)] for i in range(num_players)]
    street_idxs = (torch.zeros((batch_size, max_seq_len)) + num_streets + 2).long()
    table_position_idxs = (torch.zeros((batch_size, max_seq_len)) + num_players).long()
    action_idxs = (torch.zeros((batch_size, max_seq_len)) + 21).long()
    pot_size_sequence = torch.zeros((batch_size, max_seq_len)) - 1

    street_idxs[:, :2] = 0
    table_position_idxs[:, 0] = 0
    table_position_idxs[:, 1] = 1
    action_idxs[:, 0] = 0
    action_idxs[:, 1] = 1
    pot_size_sequence[:, 0] = small_blind
    pot_size_sequence[:, 1] = small_blind + big_blind

    stack_sizes_init = [
        starting_stack_sizes - small_blind if i == 0
        else starting_stack_sizes - big_blind if i == 1
        else starting_stack_sizes
        for i in range(num_players)
    ]
    active_players = torch.ones((batch_size, num_players))
    stack_size = torch.Tensor(stack_sizes_init).unsqueeze(0).tile(batch_size, 1)

    player_cards = []
    for i in range(num_players):
        cards = torch.zeros((batch_size, 2, 7), dtype=torch.long, device=device)
        card_indices = deck_order_shuffled[0, i*2 : i*2+2]
        cards[:, 0, :2] = card_indices % 13
        cards[:, 1, :2] = card_indices // 13
        cards[:, 0, 2:] = 13
        cards[:, 1, 2:] = 4
        player_cards.append(cards)

    table = {
        i: [seated_agents[i], player_cards[i], torch.Tensor([i]).to(device).tile(batch_size)]
        for i in range(num_players)
    }
    return (
        street_idxs, table_position_idxs, action_idxs, pot_size_sequence,
        active_players, stack_size, table, deck_order_shuffled, seated_agents,
    )

def compute_log_probs(player_idx, player_action_batch_indices, player_masks,
                      sim_table, sim_street_idxs, sim_table_position_idxs,
                      sim_action_idxs, sim_pot_size_sequence, sim_active_players,
                      sim_stack_size):
    batch_indices = player_action_batch_indices[player_idx]
    if batch_indices.numel() == 0:
        return None
    mask = player_masks[player_idx]
    position = sim_table[player_idx][2][batch_indices]
    cards = sim_table[player_idx][1][batch_indices]

    outputs = agents[player_idx](
        position, cards,
        sim_street_idxs[batch_indices],
        sim_table_position_idxs[batch_indices],
        sim_action_idxs[batch_indices],
        sim_pot_size_sequence[batch_indices],
        sim_active_players[batch_indices].to(device),
        sim_stack_size[batch_indices].to(device),
    )
    taken_actions = sim_action_idxs[batch_indices + 1, mask - 1]
    log_probs = torch.nn.functional.log_softmax(outputs['probits'], dim=-1)
    log_probs_of_taken_actions = log_probs[torch.arange(log_probs.shape[0]), taken_actions]
    return log_probs_of_taken_actions, log_probs

# ---- Training ----
hand_counter = 0
losses = {i: [] for i in range(num_players)}
winnings = {i: [0] for i in range(num_players)}
fold_counts = {i: 0 for i in range(num_players)}
total_action_counts = {i: 0 for i in range(num_players)}

# Fixed cards: P0 = AA (Ace spades + Ace hearts), P1 = 2s 7h
forced_cards = [12, 25, 0, 18]

results_file = 'results_trivial_case.txt'
with open(results_file, 'w') as f:
    f.write('step,p0_winnings,p1_winnings,p1_fold_rate\n')

print(f'\nStarting training: {num_outer_steps} steps x {num_rollouts} rollouts = {num_outer_steps * num_rollouts} hands')
print(f'P0 has: Ace-Ace (pocket rockets)')
print(f'P1 has: 2-7 offsuit (worst hand)')
print(f'Writing results to {results_file}\n', flush=True)

for outer_step in range(num_outer_steps):
    all_hand_inputs = []
    all_rewards = {}

    for rollout in range(num_rollouts):
        deck_order_shuffled = torch.argsort(torch.rand(1, 52))
        deck_order_shuffled = place_cards_at_front(deck_order_shuffled, forced_cards)

        with torch.no_grad():
            street_idxs, table_position_idxs, action_idxs, pot_size_sequence, \
            active_players, stack_size, table, deck_order_shuffled, seated_agents = build_hand(
                num_players, batch_size, agents, small_blind, big_blind,
                starting_stack_sizes, hand_counter, max_seq_len,
                deck_order_shuffled, device
            )
            (sim_street_idxs, sim_table_position_idxs, sim_action_idxs,
             sim_pot_size_sequence, sim_active_players, sim_stack_size, sim_table) = simulate_hand(
                num_players, street_idxs, table_position_idxs, action_idxs, pot_size_sequence,
                active_players, stack_size, table, action_validator, deck_order_shuffled,
            )
        hand_counter += 1

        # Track fold behavior (final_active may be 1D or 2D depending on simulation)
        final_active = sim_active_players[-1]
        for i in range(num_players):
            total_action_counts[i] += 1
            val = final_active[i] if final_active.dim() == 1 else final_active[-1, i]
            if val == 0:
                fold_counts[i] += 1

        rewards = determine_winner(
            sim_active_players[-1], sim_pot_size_sequence[-1],
            sim_stack_size[-1], sim_table
        )

        next_to_act = action_validator.get_next_to_act(
            sim_street_idxs, sim_table_position_idxs,
            sim_action_idxs, sim_active_players
        )
        player_action_batch_indices = {
            i: torch.where(next_to_act == i)[0] for i in range(num_players)
        }
        player_masks = {
            i: (sim_action_idxs[player_action_batch_indices[i] + 1] == 21).float().argmax(dim=1)
            for i in range(num_players)
            if player_action_batch_indices[i].numel() > 0
        }

        all_hand_inputs.append({
            'player_action_batch_indices': player_action_batch_indices,
            'player_masks': player_masks,
            'sim_table': [[elem.detach() if isinstance(elem, torch.Tensor) else elem
                          for elem in sim_table[i]] for i in range(num_players)],
            'sim_street_idxs': sim_street_idxs.detach(),
            'sim_table_position_idxs': sim_table_position_idxs.detach(),
            'sim_action_idxs': sim_action_idxs.detach(),
            'sim_pot_size_sequence': sim_pot_size_sequence.detach(),
            'sim_active_players': sim_active_players.detach(),
            'sim_stack_size': sim_stack_size.detach(),
        })
        all_rewards[len(all_hand_inputs) - 1] = {i: rewards[i] for i in range(num_players)}
        for i in range(num_players):
            winnings[i].append(winnings[i][-1] + rewards[i].item())

        if rollout % 4 == 0:
            print(f'  step {outer_step} rollout {rollout}/{num_rollouts}', flush=True)

    # Compute GRPO advantages
    advantages = {}
    for player_idx in range(num_players):
        player_rewards = torch.stack([all_rewards[h][player_idx].float() for h in range(num_rollouts)])
        mean_reward = player_rewards.mean()
        std_reward = player_rewards.std() + 1e-8
        advantages[player_idx] = (player_rewards - mean_reward) / std_reward

    # Policy gradient updates
    for hand_idx, hand_inputs in enumerate(all_hand_inputs):
        for player_idx in range(num_players):
            if player_idx not in hand_inputs['player_masks']:
                continue
            result = compute_log_probs(
                player_idx,
                hand_inputs['player_action_batch_indices'],
                hand_inputs['player_masks'],
                hand_inputs['sim_table'],
                hand_inputs['sim_street_idxs'],
                hand_inputs['sim_table_position_idxs'],
                hand_inputs['sim_action_idxs'],
                hand_inputs['sim_pot_size_sequence'],
                hand_inputs['sim_active_players'],
                hand_inputs['sim_stack_size'],
            )
            if result is None:
                continue
            log_probs, full_log_probs = result
            adv = advantages[player_idx][hand_idx]
            # Proper entropy: -sum(p * log(p)) over all actions
            probs = full_log_probs.exp()
            entropy = -(probs * full_log_probs).sum(dim=-1).mean()
            loss = -(log_probs * adv).mean() - entropy_coef * entropy
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agents[player_idx].parameters(), grad_clip)
            optimizers[player_idx].step()
            optimizers[player_idx].zero_grad()
            losses[player_idx].append(loss.item())

    p1_fold_rate = fold_counts[1] / max(total_action_counts[1], 1)
    msg = (f'Step {outer_step:4d} | '
           f'P0 winnings: {winnings[0][-1]:8.1f} | '
           f'P1 winnings: {winnings[1][-1]:8.1f} | '
           f'P1 fold rate: {p1_fold_rate:.2%}')
    print(msg, flush=True)
    with open(results_file, 'a') as f:
        f.write(f'{outer_step},{winnings[0][-1]:.1f},{winnings[1][-1]:.1f},{p1_fold_rate:.4f}\n')

print(f'\n=== FINAL RESULTS ===')
print(f'P0 (AA) cumulative winnings:  {winnings[0][-1]:.1f}')
print(f'P1 (27o) cumulative winnings: {winnings[1][-1]:.1f}')
print(f'P1 fold rate: {fold_counts[1] / max(total_action_counts[1], 1):.2%}')
print(f'Total hands played: {hand_counter}')
