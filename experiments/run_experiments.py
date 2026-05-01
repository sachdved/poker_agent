"""
Two experiments:
1. Fixed cards (P0=AA, P1=27o): verify P0 always wins and rewards are symmetric
2. Random assignment (AA vs 27o, shared agent): learn to raise AA, fold 27o

Uses short stacks (20bb) for meaningful GRPO variance.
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
import time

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
starting_stack_sizes = 40  # 20bb — short stacks for fast, meaningful hands
batch_size = 64            # time buffer (hands are short with 20bb)

learning_rate = 3e-4
entropy_coef_start = 0.05
entropy_coef_end = 0.0
entropy_decay_steps = 30  # decay from 0.05 to 0 over first 30 steps
grad_clip = 1.0

AA_CARDS = [12, 25]     # Ace spades + Ace hearts
WORST_CARDS = [0, 18]   # 2 spades + 7 hearts

action_validator = PokerActionValidator(
    num_players=num_players, small_blind=small_blind,
    big_blind=big_blind, starting_stack_sizes=starting_stack_sizes
)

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
        card_embeddings_hidden_dims=[feature_dim], final_output_hidden_dims=[256, 128],
        value_output_hidden_dims=[256, 128], feature_dim=feature_dim,
        card_embedding_dim=feature_dim, dropout_rate=0.0, device=device)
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
    seated_agents = [agents_list[i % len(agents_list)] for i in range(num_players)]
    street_idxs = (torch.zeros((batch_size, max_seq_len)) + num_streets + 2).long()
    table_position_idxs = (torch.zeros((batch_size, max_seq_len)) + num_players).long()
    action_idxs = (torch.zeros((batch_size, max_seq_len)) + 21).long()
    pot_size_sequence = torch.zeros((batch_size, max_seq_len)) - 1
    street_idxs[:, :2] = 0
    table_position_idxs[:, 0] = 0; table_position_idxs[:, 1] = 1
    action_idxs[:, 0] = 0; action_idxs[:, 1] = 1
    pot_size_sequence[:, 0] = small_blind; pot_size_sequence[:, 1] = small_blind + big_blind
    stack_sizes_init = [starting_stack_sizes - small_blind if i == 0 else starting_stack_sizes - big_blind if i == 1 else starting_stack_sizes for i in range(num_players)]
    active_players = torch.ones((batch_size, num_players))
    stack_size = torch.Tensor(stack_sizes_init).unsqueeze(0).tile(batch_size, 1)
    player_cards = []
    for i in range(num_players):
        cards = torch.zeros((batch_size, 2, 7), dtype=torch.long, device=device)
        ci = deck_order_shuffled[0, i*2:i*2+2]
        cards[:, 0, :2] = ci % 13; cards[:, 1, :2] = ci // 13
        cards[:, 0, 2:] = 13; cards[:, 1, 2:] = 4
        player_cards.append(cards)
    table = {i: [seated_agents[i], player_cards[i], torch.Tensor([i]).to(device).tile(batch_size)] for i in range(num_players)}
    return street_idxs, table_position_idxs, action_idxs, pot_size_sequence, active_players, stack_size, table, deck_order_shuffled, seated_agents

def run_rollout(agents_list, forced_cards):
    deck = torch.argsort(torch.rand(1, 52))
    deck = place_cards_at_front(deck, forced_cards)
    with torch.no_grad():
        street_idxs, table_position_idxs, action_idxs, pot_size_sequence, \
        active_players, stack_size, table, deck, seated = build_hand(agents_list, deck)
        sim = simulate_hand(num_players, street_idxs, table_position_idxs, action_idxs,
                           pot_size_sequence, active_players, stack_size, table, action_validator, deck)
    sim_street_idxs, sim_table_position_idxs, sim_action_idxs, sim_pot_size_sequence, sim_active_players, sim_stack_size, sim_table = sim
    rewards = determine_winner(sim_active_players[-1], sim_pot_size_sequence[-1], sim_stack_size[-1], sim_table, starting_stack_size=starting_stack_sizes)
    final_active = sim_active_players[-1]
    folded = [(final_active[i] if final_active.dim() == 1 else final_active[-1, i]) == 0 for i in range(num_players)]
    return rewards, folded, sim

def compute_log_probs(agent_ref, player_idx, player_action_batch_indices, player_masks,
                      sim_table, sim_street_idxs, sim_table_position_idxs,
                      sim_action_idxs, sim_pot_size_sequence, sim_active_players, sim_stack_size):
    batch_indices = player_action_batch_indices[player_idx]
    if batch_indices.numel() == 0:
        return None
    mask = player_masks[player_idx]
    position = sim_table[player_idx][2][batch_indices]
    cards = sim_table[player_idx][1][batch_indices]
    outputs = agent_ref(position, cards, sim_street_idxs[batch_indices], sim_table_position_idxs[batch_indices],
                        sim_action_idxs[batch_indices], sim_pot_size_sequence[batch_indices],
                        sim_active_players[batch_indices].to(device), sim_stack_size[batch_indices].to(device))
    taken_actions = sim_action_idxs[batch_indices + 1, mask - 1]
    log_probs = torch.nn.functional.log_softmax(outputs['probits'], dim=-1)
    log_probs_taken = log_probs[torch.arange(log_probs.shape[0]), taken_actions]
    return log_probs_taken, log_probs

# =====================================================================
# EXPERIMENT 1: Fixed cards symmetry check (no training)
# =====================================================================
print('=' * 60)
print('EXPERIMENT 1: Zero-sum symmetry check (no training)')
print('  Does AA always win regardless of seat?')
print('  Are rewards perfectly zero-sum every hand?')
print('=' * 60, flush=True)

agents_exp1 = [build_agent(), build_agent()]
n_hands = 100

# Direction A: P0=AA, P1=27o
a_aa_wins = []; a_wo_wins = []; a_aa_folded = 0; a_wo_folded = 0
t0 = time.time()
for h in range(n_hands):
    rewards, folded, _ = run_rollout(agents_exp1, AA_CARDS + WORST_CARDS)
    a_aa_wins.append(rewards[0].item())
    a_wo_wins.append(rewards[1].item())
    if folded[0]: a_aa_folded += 1
    if folded[1]: a_wo_folded += 1

# Direction B: P0=27o, P1=AA (swapped seats)
b_wo_wins = []; b_aa_wins = []; b_wo_folded = 0; b_aa_folded = 0
for h in range(n_hands):
    rewards, folded, _ = run_rollout(agents_exp1, WORST_CARDS + AA_CARDS)
    b_wo_wins.append(rewards[0].item())
    b_aa_wins.append(rewards[1].item())
    if folded[0]: b_wo_folded += 1
    if folded[1]: b_aa_folded += 1
elapsed = time.time() - t0

zero_sum_a = all(abs(a_aa_wins[i] + a_wo_wins[i]) < 0.01 for i in range(n_hands))
zero_sum_b = all(abs(b_wo_wins[i] + b_aa_wins[i]) < 0.01 for i in range(n_hands))

print(f'\n  {2*n_hands} hands in {elapsed:.1f}s ({elapsed/(2*n_hands)*1000:.0f}ms/hand)')
print(f'\n  --- Direction A: P0=AA, P1=27o ---')
print(f'  Zero-sum every hand: {zero_sum_a}')
print(f'  AA (seat 0) avg reward:  {numpy.mean(a_aa_wins):+.1f}')
print(f'  27o (seat 1) avg reward: {numpy.mean(a_wo_wins):+.1f}')
print(f'  AA win rate:  {sum(1 for w in a_aa_wins if w > 0)/n_hands:.0%}')
print(f'  AA folded:    {a_aa_folded}/{n_hands}')
print(f'  27o folded:   {a_wo_folded}/{n_hands}')

print(f'\n  --- Direction B: P0=27o, P1=AA ---')
print(f'  Zero-sum every hand: {zero_sum_b}')
print(f'  27o (seat 0) avg reward: {numpy.mean(b_wo_wins):+.1f}')
print(f'  AA (seat 1) avg reward:  {numpy.mean(b_aa_wins):+.1f}')
print(f'  AA win rate:  {sum(1 for w in b_aa_wins if w > 0)/n_hands:.0%}')
print(f'  27o folded:   {b_wo_folded}/{n_hands}')
print(f'  AA folded:    {b_aa_folded}/{n_hands}')

# Combined AA vs 27o stats (pooled across both seats)
all_aa_avg = numpy.mean(a_aa_wins + b_aa_wins)
all_wo_avg = numpy.mean(a_wo_wins + b_wo_wins)
all_aa_winrate = sum(1 for w in a_aa_wins + b_aa_wins if w > 0) / (2 * n_hands)
print(f'\n  --- Pooled across seats ---')
print(f'  AA avg reward:   {all_aa_avg:+.1f}')
print(f'  27o avg reward:  {all_wo_avg:+.1f}')
print(f'  AA win rate:     {all_aa_winrate:.0%}')
print(f'  Seat-symmetric (AA wins ~same from either seat): '
      f'{abs(numpy.mean(a_aa_wins) - numpy.mean(b_aa_wins)) < 10}', flush=True)

del agents_exp1

# =====================================================================
# EXPERIMENT 2: Shared agent, random AA/27o, GRPO training
# =====================================================================
print('\n' + '=' * 60)
print('EXPERIMENT 2: Shared agent learns card-conditional play')
print('=' * 60)

num_outer_steps = 150
num_rollouts = 32  # 16 per card type

agent = build_agent()
optimizer = torch.optim.AdamW(agent.parameters(), lr=learning_rate)
agents_exp2 = [agent, agent]

results_file = 'results_random_hands.txt'
with open(results_file, 'w') as f:
    f.write('step,aa_fold_rate,worst_fold_rate,aa_avg_win,worst_avg_win\n')

print(f'  Params:      {sum(p.numel() for p in agent.parameters()):,}')
print(f'  Steps:       {num_outer_steps}')
print(f'  Rollouts:    {num_rollouts} (half AA, half 27o per step)')
print(f'  Stacks:      {starting_stack_sizes} ({starting_stack_sizes//big_blind}bb)')
print(f'  Learning:    lr={learning_rate}, entropy={entropy_coef_start}→{entropy_coef_end} over {entropy_decay_steps} steps')
print(f'  Writing to:  {results_file}\n', flush=True)

aa_fold_count = 0; worst_fold_count = 0; aa_total = 0; worst_total = 0
aa_winnings = []; worst_winnings = []; losses = []
# Per seat+card tracking for symmetry verification
seat_card_stats = {
    (0, 'AA'): {'folds': 0, 'total': 0, 'rewards': []},
    (0, '27o'): {'folds': 0, 'total': 0, 'rewards': []},
    (1, 'AA'): {'folds': 0, 'total': 0, 'rewards': []},
    (1, '27o'): {'folds': 0, 'total': 0, 'rewards': []},
}

for outer_step in range(num_outer_steps):
    step_t0 = time.time()
    all_hand_inputs = []
    all_rewards = {}
    hand_types = []

    # Balanced: half P0=AA, half P0=27o
    p0_aa_flags = [True] * (num_rollouts // 2) + [False] * (num_rollouts // 2)
    random.shuffle(p0_aa_flags)

    for rollout in range(num_rollouts):
        p0_gets_aa = p0_aa_flags[rollout]
        p1_gets_aa = not p0_gets_aa
        forced = (AA_CARDS + WORST_CARDS) if p0_gets_aa else (WORST_CARDS + AA_CARDS)
        hand_types.append((p0_gets_aa, p1_gets_aa))

        rewards, folded, sim = run_rollout(agents_exp2, forced)
        sim_street_idxs, sim_table_position_idxs, sim_action_idxs, sim_pot_size_sequence, sim_active_players, sim_stack_size, sim_table = sim

        for i in range(num_players):
            has_aa = (p0_gets_aa and i == 0) or (p1_gets_aa and i == 1)
            card_label = 'AA' if has_aa else '27o'
            seat_card_stats[(i, card_label)]['total'] += 1
            seat_card_stats[(i, card_label)]['rewards'].append(rewards[i].item())
            if folded[i]:
                seat_card_stats[(i, card_label)]['folds'] += 1
            if has_aa:
                aa_total += 1; aa_winnings.append(rewards[i].item())
                if folded[i]: aa_fold_count += 1
            else:
                worst_total += 1; worst_winnings.append(rewards[i].item())
                if folded[i]: worst_fold_count += 1

        next_to_act = action_validator.get_next_to_act(sim_street_idxs, sim_table_position_idxs, sim_action_idxs, sim_active_players)
        pabi = {i: torch.where(next_to_act == i)[0] for i in range(num_players)}
        pmasks = {i: (sim_action_idxs[pabi[i] + 1] == 21).float().argmax(dim=1) for i in range(num_players) if pabi[i].numel() > 0}

        all_hand_inputs.append({
            'pabi': pabi, 'pmasks': pmasks,
            'sim_table': [[e.detach() if isinstance(e, torch.Tensor) else e for e in sim_table[i]] for i in range(num_players)],
            'sim_street': sim_street_idxs.detach(), 'sim_tpos': sim_table_position_idxs.detach(),
            'sim_act': sim_action_idxs.detach(), 'sim_pot': sim_pot_size_sequence.detach(),
            'sim_active': sim_active_players.detach(), 'sim_stack': sim_stack_size.detach(),
        })
        all_rewards[len(all_hand_inputs) - 1] = {i: rewards[i] for i in range(num_players)}

    # ---- GRPO advantages per card type ----
    # Group rewards by what cards the ACTING PLAYER had
    aa_group = []  # (hand_idx, player_idx, reward)
    wo_group = []
    for h in range(num_rollouts):
        p0_aa, p1_aa = hand_types[h]
        for pid in range(num_players):
            has_aa = (pid == 0 and p0_aa) or (pid == 1 and p1_aa)
            r = all_rewards[h][pid].float()
            if has_aa:
                aa_group.append((h, pid, r))
            else:
                wo_group.append((h, pid, r))

    def normalize_group(group):
        if len(group) < 2:
            return {(h, pid): torch.tensor(0.0) for h, pid, _ in group}
        rewards_t = torch.stack([r for _, _, r in group])
        m = rewards_t.mean(); s = rewards_t.std().clamp(min=1.0)
        return {(h, pid): (r - m) / s for h, pid, r in group}

    all_advs = {**normalize_group(aa_group), **normalize_group(wo_group)}
    advantages = {pid: torch.zeros(num_rollouts) for pid in range(num_players)}
    for (h, pid), adv in all_advs.items():
        advantages[pid][h] = adv

    # ---- Policy gradient updates ----
    for hand_idx, hi in enumerate(all_hand_inputs):
        for player_idx in range(num_players):
            if player_idx not in hi['pmasks']:
                continue
            result = compute_log_probs(agent, player_idx, hi['pabi'], hi['pmasks'], hi['sim_table'],
                                       hi['sim_street'], hi['sim_tpos'], hi['sim_act'], hi['sim_pot'],
                                       hi['sim_active'], hi['sim_stack'])
            if result is None:
                continue
            log_probs, full_log_probs = result
            adv = advantages[player_idx][hand_idx]
            probs = full_log_probs.exp()
            entropy = -(probs * full_log_probs).sum(dim=-1).mean()
            entropy_coef = max(entropy_coef_end, entropy_coef_start * (1 - outer_step / entropy_decay_steps))
            loss = -(log_probs * adv).mean() - entropy_coef * entropy
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(), grad_clip)
            optimizer.step()
            optimizer.zero_grad()
            losses.append(loss.item())

    step_time = time.time() - step_t0
    aa_fr = aa_fold_count / max(aa_total, 1)
    wo_fr = worst_fold_count / max(worst_total, 1)
    aa_avg = numpy.mean(aa_winnings[-32:]) if aa_winnings else 0
    wo_avg = numpy.mean(worst_winnings[-32:]) if worst_winnings else 0
    cur_ent = max(entropy_coef_end, entropy_coef_start * (1 - outer_step / entropy_decay_steps))
    msg = (f'Step {outer_step:4d} ({step_time:.1f}s) | '
           f'AA fold: {aa_fr:5.1%} | 27o fold: {wo_fr:5.1%} | '
           f'AA win: {aa_avg:+7.1f} | 27o win: {wo_avg:+7.1f} | '
           f'ent: {cur_ent:.3f}')
    print(msg, flush=True)
    with open(results_file, 'a') as f:
        f.write(f'{outer_step},{aa_fr:.4f},{wo_fr:.4f},{aa_avg:.1f},{wo_avg:.1f}\n')

print(f'\n=== FINAL RESULTS ===')
print(f'  AA fold rate:  {aa_fold_count / max(aa_total, 1):.1%}  (should be ~0%)')
print(f'  27o fold rate: {worst_fold_count / max(worst_total, 1):.1%}  (should be ~100%)')
print(f'  AA avg winnings:  {numpy.mean(aa_winnings):+.1f}')
print(f'  27o avg winnings: {numpy.mean(worst_winnings):+.1f}')
print(f'  Total hands: {aa_total + worst_total}')

print(f'\n=== SEAT SYMMETRY CHECK ===')
print(f'  {"Seat":>4} {"Cards":>4} {"Fold%":>7} {"AvgWin":>8} {"N":>5}')
for (seat, card), s in sorted(seat_card_stats.items()):
    fr = s['folds'] / max(s['total'], 1)
    avg = numpy.mean(s['rewards']) if s['rewards'] else 0
    print(f'  {seat:>4} {card:>4} {fr:>6.1%} {avg:>+8.1f} {s["total"]:>5}')

s0aa = seat_card_stats[(0, 'AA')]; s1aa = seat_card_stats[(1, 'AA')]
s0wo = seat_card_stats[(0, '27o')]; s1wo = seat_card_stats[(1, '27o')]
aa_fold_sym = abs(s0aa['folds']/max(s0aa['total'],1) - s1aa['folds']/max(s1aa['total'],1))
wo_fold_sym = abs(s0wo['folds']/max(s0wo['total'],1) - s1wo['folds']/max(s1wo['total'],1))
print(f'\n  AA fold rate gap between seats:  {aa_fold_sym:.1%}')
print(f'  27o fold rate gap between seats: {wo_fold_sym:.1%}')
print(f'  Symmetric = seat shouldn\'t matter, only cards.', flush=True)
