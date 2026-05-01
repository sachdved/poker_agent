"""
Two separate agents, fixed cards. Two-headed action space.
Agent 0 always has AA. Agent 1 always has 27o.
Each has own weights + optimizer.
Agent 0 should learn to raise. Agent 1 should learn to fold.
"""
import sys
sys.path.insert(0, '../src')

import torch
import numpy
from collections import Counter
from ml_modules import *
from sequence_modules import *
from llm_modules import *
from agent import *
from simulation import *
from utils import *
from hand_strength import *
import gc, time

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Running on: {device}')

# ---- Config ----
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
starting_stack_sizes = 40
batch_size = 64

learning_rate = 3e-4
num_outer_steps = 150
num_rollouts = 32
grad_clip = 1.0

AA_CARDS = [12, 25]
WORST_CARDS = [0, 18]
forced_cards = AA_CARDS + WORST_CARDS

action_validator = PokerActionValidator(
    num_players=num_players, small_blind=small_blind,
    big_blind=big_blind, starting_stack_sizes=starting_stack_sizes
)

ACTION_NAMES = ['fold', 'check', 'call', 'bet']

def build_agent():
    cards = Cards(embedding_dim=feature_dim // 2, device=device)
    street_embedder = StreetPositionalEncoding(num_streets=num_streets, embedding_dim=seq_embed_dim, max_seq_len=max_seq_len, device=device)
    table_position_embedder = TablePositionalEncoding(num_players=num_players, embedding_dim=seq_embed_dim, max_seq_len=max_seq_len, device=device)
    action_embedder = ActionEncoding(embedding_dim=seq_embed_dim, max_seq_len=max_seq_len, device=device)
    pot_size_embedder = PotSizeSequenceEmbedder(max_seq_len=max_seq_len, pad_value=-1, device=device)
    poker_sequence_embedder = PokerSequenceEmbedder(
        street_input_dimension=seq_embed_dim, table_position_input_dimension=seq_embed_dim,
        action_input_dimension=seq_embed_dim, latent_dimensions=[seq_embed_dim * 2, feature_dim], device=device)
    llm = PokerTransformer(hidden_dim=feature_dim, num_layers=num_layers, num_heads=num_heads, ff_dim=ff_dim, dropout=0.1, device=device)
    self_position_embedder = SelfPositionEmbedder(number_of_positions=num_players, embedding_dim=feature_dim, device=device)
    policy_model = PolicyModel(
        num_players=num_players, self_position_embedder=self_position_embedder,
        active_players_hidden_dims=[128], stack_size_hidden_dims=[128],
        card_embeddings_hidden_dims=[feature_dim],
        action_type_hidden_dims=[256, 128],
        bet_size_hidden_dims=[256, 128],
        value_output_hidden_dims=[256, 128],
        feature_dim=feature_dim, card_embedding_dim=feature_dim,
        dropout_rate=0.0, device=device)
    return PokerAgent(cards, street_embedder, table_position_embedder, action_embedder,
                      pot_size_embedder, poker_sequence_embedder, llm, policy_model, device=device)

def place_cards_at_front(deck, card_values):
    deck = deck.clone()
    for i, card_val in enumerate(card_values):
        current_pos = torch.where(deck == card_val)[1]
        deck[0, current_pos] = deck[0, i].clone()
        deck[0, i] = card_val
    return deck

def build_hand(agents_list, deck_order_shuffled):
    street_idxs = (torch.zeros((batch_size, max_seq_len)) + num_streets + 2).long()
    table_position_idxs = (torch.zeros((batch_size, max_seq_len)) + num_players).long()
    action_idxs = (torch.zeros((batch_size, max_seq_len)) + 21).long()
    pot_size_sequence = torch.zeros((batch_size, max_seq_len)) - 1
    street_idxs[:, :2] = 0
    table_position_idxs[:, 0] = 0; table_position_idxs[:, 1] = 1
    action_idxs[:, 0] = 0; action_idxs[:, 1] = 1
    pot_size_sequence[:, 0] = small_blind; pot_size_sequence[:, 1] = small_blind + big_blind
    stack_sizes_init = [starting_stack_sizes - small_blind, starting_stack_sizes - big_blind]
    active_players = torch.ones((batch_size, num_players))
    stack_size = torch.Tensor(stack_sizes_init).unsqueeze(0).tile(batch_size, 1)
    player_cards = []
    for i in range(num_players):
        cards = torch.zeros((batch_size, 2, 7), dtype=torch.long, device=device)
        ci = deck_order_shuffled[0, i*2:i*2+2]
        cards[:, 0, :2] = ci % 13; cards[:, 1, :2] = ci // 13
        cards[:, 0, 2:] = 13; cards[:, 1, 2:] = 4
        player_cards.append(cards)
    table = {i: [agents_list[i], player_cards[i], torch.Tensor([i]).to(device).tile(batch_size)] for i in range(num_players)}
    return street_idxs, table_position_idxs, action_idxs, pot_size_sequence, active_players, stack_size, table, deck_order_shuffled


def compute_action_type_log_probs(agent_ref, player_idx, pabi, pmasks, sim_table,
                                   sim_street, sim_tpos, sim_act, sim_pot, sim_active, sim_stack,
                                   decision_log_for_hand):
    """
    Re-run the agent forward pass at the player's decision points.
    Return log_prob of the action TYPE that was actually taken (from the 4-way head).
    Also return the full 4-way log probs for entropy computation.
    """
    batch_indices = pabi[player_idx]
    if batch_indices.numel() == 0:
        return None

    mask = pmasks[player_idx]
    position = sim_table[player_idx][2][batch_indices]
    cards = sim_table[player_idx][1][batch_indices]

    outputs = agent_ref(
        position, cards,
        sim_street[batch_indices], sim_tpos[batch_indices],
        sim_act[batch_indices], sim_pot[batch_indices],
        sim_active[batch_indices].to(device), sim_stack[batch_indices].to(device))

    # Get action type logits (batch, 4) and build masks
    action_type_logits = outputs['action_type_logits']

    # We need the action types that were actually taken during rollout.
    # The decision_log records them by player. Collect this player's decisions.
    player_decisions = [d for d in decision_log_for_hand if d['player'] == player_idx]

    if len(player_decisions) == 0:
        return None

    # For each decision point, get the taken action type and the legal mask
    taken_types = torch.tensor([d['sampled_type'] for d in player_decisions], device=device)
    type_masks = torch.stack([d['type_mask'] for d in player_decisions]).to(device)

    # Only use as many as we have (may differ from batch_indices if some decisions were non-model)
    n = min(len(taken_types), action_type_logits.shape[0])
    taken_types = taken_types[:n]
    type_masks = type_masks[:n]
    action_type_logits = action_type_logits[:n]

    # Mask illegal action types and compute log probs
    masked_logits = action_type_logits.masked_fill(~type_masks, float('-inf'))
    log_probs = torch.nn.functional.log_softmax(masked_logits, dim=-1)
    taken_log_probs = log_probs[torch.arange(n, device=device), taken_types]

    return taken_log_probs, log_probs


# ---- Build agents ----
agents = [build_agent(), build_agent()]
optimizers = [torch.optim.AdamW(a.parameters(), lr=learning_rate) for a in agents]
print(f'Params per agent: {sum(p.numel() for p in agents[0].parameters()):,}')

# ---- Training ----
results_file = 'results_fixed_two_agents.txt'
with open(results_file, 'w') as f:
    f.write('step,p0_win,p1_win,p0_fold_roll,p1_fold_roll,'
            'p0_fold_prob,p1_fold_prob,p0_check_prob,p1_check_prob,'
            'p0_call_prob,p1_call_prob,p0_bet_prob,p1_bet_prob,'
            'p0_fold_legal,p1_fold_legal,'
            'p0_reward_std,p1_reward_std,p0_grad_norm,p1_grad_norm\n')

winnings = {0: [0], 1: [0]}
fold_counts = {0: 0, 1: 0}
total_hands = 0
recent_folds = {0: [], 1: []}

print(f'\nAgent 0 = AA (always), Agent 1 = 27o (always)')
print(f'Steps: {num_outer_steps}, Rollouts: {num_rollouts}, Stacks: {starting_stack_sizes} ({starting_stack_sizes//big_blind}bb)')
print(f'Action space: 4-way type head (fold/check/call/bet) + continuous bet sizing')
print(f'Writing to: {results_file}\n', flush=True)

for outer_step in range(num_outer_steps):
    step_t0 = time.time()
    all_hand_data = []
    all_rewards = {}

    step_decision_probs = {0: [], 1: []}
    step_decision_types = {0: [], 1: []}
    step_legal_masks = {0: [], 1: []}

    # ---- Collect rollouts ----
    for rollout in range(num_rollouts):
        deck = torch.argsort(torch.rand(1, 52))
        deck = place_cards_at_front(deck, forced_cards)

        with torch.no_grad():
            si, tpi, ai, ps, ap, ss, table, deck = build_hand(agents, deck)
            sim = simulate_hand(num_players, si, tpi, ai, ps, ap, ss, table, action_validator, deck)
        sim_si, sim_tpi, sim_ai, sim_ps, sim_ap, sim_ss, sim_table, decision_log = sim

        rewards = determine_winner(sim_ap[-1], sim_ps[-1], sim_ss[-1], sim_table, starting_stack_size=starting_stack_sizes)
        total_hands += 1
        final_active = sim_ap[-1]
        for i in range(num_players):
            val = final_active[i] if final_active.dim() == 1 else final_active[-1, i]
            did_fold = (val == 0)
            if did_fold: fold_counts[i] += 1
            recent_folds[i].append(1 if did_fold else 0)
            if len(recent_folds[i]) > 64: recent_folds[i] = recent_folds[i][-64:]
            winnings[i].append(winnings[i][-1] + rewards[i].item())

        # Capture decision-point diagnostics
        for d in decision_log:
            pid = d['player']
            if pid in (0, 1):
                step_decision_probs[pid].append(d['type_probs'])
                step_decision_types[pid].append(d['sampled_type'])
                step_legal_masks[pid].append(d['type_mask'])

        nta = action_validator.get_next_to_act(sim_si, sim_tpi, sim_ai, sim_ap)
        pabi = {i: torch.where(nta == i)[0] for i in range(num_players)}
        pmasks = {i: (sim_ai[pabi[i] + 1] == 21).float().argmax(dim=1) for i in range(num_players) if pabi[i].numel() > 0}

        all_hand_data.append({
            'pabi': pabi, 'pmasks': pmasks,
            'sim_table': [[e.detach() if isinstance(e, torch.Tensor) else e for e in sim_table[i]] for i in range(num_players)],
            'sim_si': sim_si.detach(), 'sim_tpi': sim_tpi.detach(),
            'sim_ai': sim_ai.detach(), 'sim_ps': sim_ps.detach(),
            'sim_ap': sim_ap.detach(), 'sim_ss': sim_ss.detach(),
            'decision_log': decision_log,
        })
        all_rewards[rollout] = {i: rewards[i] for i in range(num_players)}

    # ---- GRPO advantages per player ----
    advantages = {}
    reward_stds = {}
    for pid in range(num_players):
        player_rewards = torch.stack([all_rewards[h][pid].float() for h in range(num_rollouts)])
        m = player_rewards.mean()
        s = player_rewards.std()
        reward_stds[pid] = s.item()
        s_clamped = s.clamp(min=1.0)
        advantages[pid] = (player_rewards - m) / s_clamped

    # ---- Update each agent ----
    grad_norms = {0: 0.0, 1: 0.0}
    update_count = {0: 0, 1: 0}
    for hand_idx, hd in enumerate(all_hand_data):
        for pid in range(num_players):
            if pid not in hd['pmasks']:
                continue
            result = compute_action_type_log_probs(
                agents[pid], pid, hd['pabi'], hd['pmasks'], hd['sim_table'],
                hd['sim_si'], hd['sim_tpi'], hd['sim_ai'], hd['sim_ps'], hd['sim_ap'], hd['sim_ss'],
                hd['decision_log'])
            if result is None:
                continue
            log_probs, full_log_probs = result
            adv = advantages[pid][hand_idx]
            # Entropy over the 4-way action type distribution
            valid_probs = full_log_probs.exp()
            entropy = -(valid_probs * full_log_probs).nan_to_num(0).sum(dim=-1).mean()
            loss = -(log_probs * adv).mean()
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(agents[pid].parameters(), grad_clip)
            grad_norms[pid] += gn.item()
            update_count[pid] += 1
            optimizers[pid].step()
            optimizers[pid].zero_grad()

    # ---- Diagnostics ----
    step_time = time.time() - step_t0
    p0_fr_roll = numpy.mean(recent_folds[0]) if recent_folds[0] else 0
    p1_fr_roll = numpy.mean(recent_folds[1]) if recent_folds[1] else 0

    def avg_type_probs(probs_list):
        if not probs_list:
            return [0.0] * 4
        stacked = torch.stack(probs_list) if isinstance(probs_list[0], torch.Tensor) else probs_list
        if isinstance(stacked, list):
            return [0.0] * 4
        return stacked.float().mean(dim=0).tolist()

    def fold_legal_rate(masks_list):
        if not masks_list:
            return 0.0
        return numpy.mean([m[0].item() for m in masks_list])  # type 0 = fold

    p0_probs = avg_type_probs(step_decision_probs[0])
    p1_probs = avg_type_probs(step_decision_probs[1])
    p0_fl = fold_legal_rate(step_legal_masks[0])
    p1_fl = fold_legal_rate(step_legal_masks[1])
    p0_gn = grad_norms[0] / max(update_count[0], 1)
    p1_gn = grad_norms[1] / max(update_count[1], 1)
    p0_types = dict(Counter(step_decision_types[0]))
    p1_types = dict(Counter(step_decision_types[1]))

    msg = (f'Step {outer_step:4d} ({step_time:.1f}s) | '
           f'P0(AA) fR:{p0_fr_roll:4.0%} '
           f'[f:{p0_probs[0]:.2f} ch:{p0_probs[1]:.2f} ca:{p0_probs[2]:.2f} b:{p0_probs[3]:.2f}] '
           f'fL:{p0_fl:.0%} rS:{reward_stds[0]:5.1f} gN:{p0_gn:.1f} | '
           f'P1(27) fR:{p1_fr_roll:4.0%} '
           f'[f:{p1_probs[0]:.2f} ch:{p1_probs[1]:.2f} ca:{p1_probs[2]:.2f} b:{p1_probs[3]:.2f}] '
           f'fL:{p1_fl:.0%} rS:{reward_stds[1]:5.1f} gN:{p1_gn:.1f}')
    print(msg, flush=True)
    if outer_step < 5 or outer_step % 10 == 0:
        p0_named = {ACTION_NAMES[k]: v for k, v in p0_types.items()}
        p1_named = {ACTION_NAMES[k]: v for k, v in p1_types.items()}
        print(f'       P0 sampled: {p0_named}  P1 sampled: {p1_named}', flush=True)

    with open(results_file, 'a') as f:
        f.write(f'{outer_step},{winnings[0][-1]:.1f},{winnings[1][-1]:.1f},'
                f'{p0_fr_roll:.4f},{p1_fr_roll:.4f},'
                f'{p0_probs[0]:.4f},{p1_probs[0]:.4f},'
                f'{p0_probs[1]:.4f},{p1_probs[1]:.4f},'
                f'{p0_probs[2]:.4f},{p1_probs[2]:.4f},'
                f'{p0_probs[3]:.4f},{p1_probs[3]:.4f},'
                f'{p0_fl:.4f},{p1_fl:.4f},'
                f'{reward_stds[0]:.2f},{reward_stds[1]:.2f},'
                f'{p0_gn:.4f},{p1_gn:.4f}\n')

print(f'\n=== FINAL ===')
print(f'P0 (AA)  cumulative: {winnings[0][-1]:+.1f}  fold rate: {fold_counts[0]/total_hands:.1%}')
print(f'P1 (27o) cumulative: {winnings[1][-1]:+.1f}  fold rate: {fold_counts[1]/total_hands:.1%}')
print(f'P0 action probs: fold={p0_probs[0]:.3f} check={p0_probs[1]:.3f} call={p0_probs[2]:.3f} bet={p0_probs[3]:.3f}')
print(f'P1 action probs: fold={p1_probs[0]:.3f} check={p1_probs[1]:.3f} call={p1_probs[2]:.3f} bet={p1_probs[3]:.3f}')
print(f'Zero-sum check: P0+P1 = {winnings[0][-1]+winnings[1][-1]:.1f}')
print(f'Total hands: {total_hands}', flush=True)
