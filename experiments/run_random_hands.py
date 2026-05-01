"""
Randomized trivial case: each player randomly receives AA or 27o each hand.
Both agents share weights (single policy). The agent should learn:
  - With AA: raise/bet aggressively
  - With 27o: fold immediately
"""
import sys
sys.path.insert(0, '../src')

import torch
import numpy
import random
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
entropy_coef = 0.1  # Higher entropy to ensure exploration (agent must discover folding)
num_outer_steps = 150
num_rollouts = 32  # More rollouts per group = better GRPO advantage estimates
grad_clip = 1.0

action_validator = PokerActionValidator(
    num_players=num_players,
    small_blind=small_blind,
    big_blind=big_blind,
    starting_stack_sizes=starting_stack_sizes
)

# Card definitions
# AA: Ace of spades (12) + Ace of hearts (25)
# 27o: 2 of spades (0) + 7 of hearts (18)
AA_CARDS = [12, 25]
WORST_CARDS = [0, 18]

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

# Single shared agent (both seats use the same weights)
agent = build_agent(num_players, feature_dim, seq_embed_dim, max_seq_len, num_streets, num_layers, num_heads, ff_dim, device)
optimizer = torch.optim.AdamW(agent.parameters(), lr=learning_rate)
agents = [agent, agent]  # same agent in both seats

total_params = sum(p.numel() for p in agent.parameters())
print(f'Params: {total_params:,}')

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

    outputs = agent(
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
losses = []
# Track per-hand-type stats
aa_winnings = []
worst_winnings = []
aa_fold_count = 0
worst_fold_count = 0
aa_total = 0
worst_total = 0

results_file = 'results_random_hands.txt'
with open(results_file, 'w') as f:
    f.write('step,aa_fold_rate,worst_fold_rate,aa_avg_win,worst_avg_win\n')

print(f'\nStarting training: {num_outer_steps} steps x {num_rollouts} rollouts = {num_outer_steps * num_rollouts} hands')
print(f'Each hand: one player gets AA, the other gets 27o (random)')
print(f'Shared agent must learn to raise with AA, fold with 27o')
print(f'Writing results to {results_file}\n', flush=True)

for outer_step in range(num_outer_steps):
    all_hand_inputs = []
    all_rewards = {}
    hand_types = []  # track which player got AA each hand

    # GRPO requires multiple rollouts from the SAME context for variance.
    # Run half the rollouts with P0=AA and half with P0=27o.
    # Within each group, different stochastic actions create the variance GRPO needs.
    p0_aa_for_rollout = [True] * (num_rollouts // 2) + [False] * (num_rollouts // 2)
    random.shuffle(p0_aa_for_rollout)

    for rollout in range(num_rollouts):
        p0_gets_aa = p0_aa_for_rollout[rollout]
        p1_gets_aa = not p0_gets_aa

        if p0_gets_aa:
            forced = AA_CARDS + WORST_CARDS
        else:
            forced = WORST_CARDS + AA_CARDS

        hand_types.append((p0_gets_aa, p1_gets_aa))

        deck_order_shuffled = torch.argsort(torch.rand(1, 52))
        deck_order_shuffled = place_cards_at_front(deck_order_shuffled, forced)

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

        # Track fold behavior by hand type
        final_active = sim_active_players[-1]
        for i in range(num_players):
            has_aa = (p0_gets_aa and i == 0) or (p1_gets_aa and i == 1)
            folded = (final_active[i] if final_active.dim() == 1 else final_active[-1, i]) == 0
            if has_aa:
                aa_total += 1
                if folded:
                    aa_fold_count += 1
            else:
                worst_total += 1
                if folded:
                    worst_fold_count += 1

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

        if rollout % 4 == 0:
            print(f'  step {outer_step} rollout {rollout}/{num_rollouts}', flush=True)

        # Track winnings by hand type
        for i in range(num_players):
            has_aa = (p0_gets_aa and i == 0) or (p1_gets_aa and i == 1)
            if has_aa:
                aa_winnings.append(rewards[i].item())
            else:
                worst_winnings.append(rewards[i].item())

    # Compute GRPO advantages PER CARD TYPE
    # Key insight: normalize within AA group and 27o group separately.
    # Otherwise, 27o always has negative advantage (even when folding is optimal)
    # because the global mean is pulled up by AA wins.
    aa_rewards_group = []  # (hand_idx, player_idx, reward)
    wo_rewards_group = []
    for h in range(num_rollouts):
        p0_aa, p1_aa = hand_types[h]
        for pid in range(num_players):
            has_aa = (pid == 0 and p0_aa) or (pid == 1 and p1_aa)
            r = all_rewards[h][pid].float()
            if has_aa:
                aa_rewards_group.append((h, pid, r))
            else:
                wo_rewards_group.append((h, pid, r))

    # Normalize within each card type
    def normalize_group(group):
        if len(group) < 2:
            return {(h, pid): torch.tensor(0.0) for h, pid, _ in group}
        rewards = torch.stack([r for _, _, r in group])
        mean = rewards.mean()
        std = rewards.std() + 1e-8
        return {(h, pid): (r - mean) / std for h, pid, r in group}

    aa_advs = normalize_group(aa_rewards_group)
    wo_advs = normalize_group(wo_rewards_group)
    all_advs = {**aa_advs, **wo_advs}

    advantages = {pid: torch.zeros(num_rollouts) for pid in range(num_players)}
    for (h, pid), adv in all_advs.items():
        advantages[pid][h] = adv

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
            probs = full_log_probs.exp()
            entropy = -(probs * full_log_probs).sum(dim=-1).mean()
            loss = -(log_probs * adv).mean() - entropy_coef * entropy
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(), grad_clip)
            optimizer.step()
            optimizer.zero_grad()
            losses.append(loss.item())

    aa_fold_rate = aa_fold_count / max(aa_total, 1)
    worst_fold_rate = worst_fold_count / max(worst_total, 1)
    avg_aa_win = numpy.mean(aa_winnings[-32:]) if aa_winnings else 0
    avg_worst_win = numpy.mean(worst_winnings[-32:]) if worst_winnings else 0
    msg = (f'Step {outer_step:4d} | '
           f'AA fold: {aa_fold_rate:5.1%} | '
           f'27o fold: {worst_fold_rate:5.1%} | '
           f'AA avg win: {avg_aa_win:7.1f} | '
           f'27o avg win: {avg_worst_win:7.1f}')
    print(msg, flush=True)
    with open(results_file, 'a') as f:
        f.write(f'{outer_step},{aa_fold_rate:.4f},{worst_fold_rate:.4f},{avg_aa_win:.1f},{avg_worst_win:.1f}\n')

print(f'\n=== FINAL RESULTS ===')
print(f'AA fold rate:  {aa_fold_count / max(aa_total, 1):.1%}  (should be ~0%)')
print(f'27o fold rate: {worst_fold_count / max(worst_total, 1):.1%}  (should be ~100%)')
print(f'AA avg winnings:  {numpy.mean(aa_winnings):.1f}')
print(f'27o avg winnings: {numpy.mean(worst_winnings):.1f}')
print(f'Total hands: {hand_counter}')
