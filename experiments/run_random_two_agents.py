"""
Two separate agents (one per seat), random AA/27o assignment.
Larger model, lower LR, more rollouts, PPO-style clipping.
Designed to scale toward 8 players.
"""
import sys
sys.path.insert(0, '../src')

import torch
import numpy
import random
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
feature_dim = 256
seq_embed_dim = 64
max_seq_len = 128
num_streets = 4
num_layers = 4
num_heads = 8
ff_dim = feature_dim * 4

small_blind = 1
big_blind = 2
starting_stack_sizes = 40
batch_size = 64

learning_rate = 5e-5
num_outer_steps = 200
num_rollouts = 64
grad_clip = 0.5
ppo_clip_eps = 0.2
ppo_epochs = 3
epsilon = 0.15  # epsilon-greedy: 15% random legal actions during rollouts

AA_CARDS = [12, 25]
WORST_CARDS = [0, 18]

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
        active_players_hidden_dims=[256, 256], stack_size_hidden_dims=[256, 256],
        card_embeddings_hidden_dims=[256, 256],
        action_type_hidden_dims=[512, 256],
        bet_size_hidden_dims=[512, 256],
        value_output_hidden_dims=[512, 256],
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


def compute_ppo_loss(agent_ref, player_idx, pabi, pmasks, sim_table,
                     sim_street, sim_tpos, sim_act, sim_pot, sim_active, sim_stack,
                     decision_log, advantage, clip_eps):
    """
    PPO clipped objective for the action type head.
    Uses old log_probs from the decision_log (rollout policy)
    and new log_probs from the current policy.
    """
    batch_indices = pabi[player_idx]
    if batch_indices.numel() == 0:
        return None

    player_decisions = [d for d in decision_log if d['player'] == player_idx]
    if len(player_decisions) == 0:
        return None

    mask = pmasks[player_idx]
    position = sim_table[player_idx][2][batch_indices]
    cards = sim_table[player_idx][1][batch_indices]

    outputs = agent_ref(
        position, cards,
        sim_street[batch_indices], sim_tpos[batch_indices],
        sim_act[batch_indices], sim_pot[batch_indices],
        sim_active[batch_indices].to(device), sim_stack[batch_indices].to(device))

    action_type_logits = outputs['action_type_logits']

    taken_types = torch.tensor([d['sampled_type'] for d in player_decisions], device=device)
    type_masks = torch.stack([d['type_mask'] for d in player_decisions]).to(device)
    # Old log probs from rollout policy (stored in decision_log)
    old_log_probs = torch.tensor(
        [torch.log(d['type_probs'][d['sampled_type']] + 1e-8).item() for d in player_decisions],
        device=device
    )

    n = min(len(taken_types), action_type_logits.shape[0])
    taken_types = taken_types[:n]
    type_masks = type_masks[:n]
    old_log_probs = old_log_probs[:n]
    action_type_logits = action_type_logits[:n]

    # New log probs from current policy
    masked_logits = action_type_logits.masked_fill(~type_masks, float('-inf'))
    new_log_probs_full = torch.nn.functional.log_softmax(masked_logits, dim=-1)
    new_log_probs = new_log_probs_full[torch.arange(n, device=device), taken_types]

    # PPO clipped ratio
    ratio = torch.exp(new_log_probs - old_log_probs.detach())
    clipped_ratio = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps)
    surr1 = ratio * advantage
    surr2 = clipped_ratio * advantage
    policy_loss = -torch.min(surr1, surr2).mean()

    return policy_loss, ratio.detach().mean().item()


# ---- Build agents ----
agents = [build_agent(), build_agent()]
optimizers = [torch.optim.AdamW(a.parameters(), lr=learning_rate) for a in agents]
total_params = sum(p.numel() for p in agents[0].parameters())
print(f'Params per agent: {total_params:,}')

# ---- Training ----
results_file = 'results_random_two_agents.txt'
with open(results_file, 'w') as f:
    f.write('step,'
            'p0_aa_foldP,p0_27_foldP,p1_aa_foldP,p1_27_foldP,'
            'p0_aa_foldR,p0_27_foldR,p1_aa_foldR,p1_27_foldR,'
            'p0_reward_std,p1_reward_std,'
            'p0_avg_ratio,p1_avg_ratio\n')

stats = {
    (s, c): {'folds': 0, 'total': 0, 'recent_folds': [], 'fold_probs': [], 'bet_probs': []}
    for s in range(2) for c in ('AA', '27o')
}

print(f'\nAgent 0 in seat 0, Agent 1 in seat 1 (separate weights)')
print(f'Each hand: random AA/27o assignment')
print(f'Steps: {num_outer_steps}, Rollouts: {num_rollouts}, PPO epochs: {ppo_epochs}, clip: {ppo_clip_eps}, eps-greedy: {epsilon}')
print(f'Model: feature_dim={feature_dim}, layers={num_layers}, heads={num_heads}')
print(f'LR: {learning_rate}, grad_clip: {grad_clip}, stacks: {starting_stack_sizes}')
print(f'Writing to: {results_file}\n', flush=True)

for outer_step in range(num_outer_steps):
    step_t0 = time.time()
    all_hand_data = []
    all_rewards = {}
    hand_types = []

    for key in stats:
        stats[key]['fold_probs'] = []
        stats[key]['bet_probs'] = []

    p0_aa_flags = [True] * (num_rollouts // 2) + [False] * (num_rollouts // 2)
    random.shuffle(p0_aa_flags)

    # ---- Collect rollouts ----
    for rollout in range(num_rollouts):
        p0_gets_aa = p0_aa_flags[rollout]
        p1_gets_aa = not p0_gets_aa
        forced = (AA_CARDS + WORST_CARDS) if p0_gets_aa else (WORST_CARDS + AA_CARDS)
        hand_types.append((p0_gets_aa, p1_gets_aa))

        deck = torch.argsort(torch.rand(1, 52))
        deck = place_cards_at_front(deck, forced)

        with torch.no_grad():
            si, tpi, ai, ps, ap, ss, table, deck = build_hand(agents, deck)
            sim = simulate_hand(num_players, si, tpi, ai, ps, ap, ss, table, action_validator, deck, epsilon=epsilon)
        sim_si, sim_tpi, sim_ai, sim_ps, sim_ap, sim_ss, sim_table, decision_log = sim

        rewards = determine_winner(sim_ap[-1], sim_ps[-1], sim_ss[-1], sim_table, starting_stack_size=starting_stack_sizes)
        final_active = sim_ap[-1]

        for i in range(num_players):
            has_aa = (p0_gets_aa and i == 0) or (p1_gets_aa and i == 1)
            card_label = 'AA' if has_aa else '27o'
            key = (i, card_label)
            val = final_active[i] if final_active.dim() == 1 else final_active[-1, i]
            did_fold = (val == 0)
            stats[key]['total'] += 1
            if did_fold: stats[key]['folds'] += 1
            stats[key]['recent_folds'].append(1 if did_fold else 0)
            if len(stats[key]['recent_folds']) > 128:
                stats[key]['recent_folds'] = stats[key]['recent_folds'][-128:]

        for d in decision_log:
            pid = d['player']
            has_aa = (p0_gets_aa and pid == 0) or (p1_gets_aa and pid == 1)
            card_label = 'AA' if has_aa else '27o'
            key = (pid, card_label)
            tp = d['type_probs']
            stats[key]['fold_probs'].append(tp[0].item())
            stats[key]['bet_probs'].append(tp[3].item())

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

    # ---- GRPO advantages: per player, per card type ----
    aa_group = {0: [], 1: []}
    wo_group = {0: [], 1: []}
    for h in range(num_rollouts):
        p0_aa, p1_aa = hand_types[h]
        for pid in range(num_players):
            has_aa = (pid == 0 and p0_aa) or (pid == 1 and p1_aa)
            r = all_rewards[h][pid].float()
            if has_aa:
                aa_group[pid].append((h, r))
            else:
                wo_group[pid].append((h, r))

    def normalize_group(group):
        if len(group) < 2:
            return {h: torch.tensor(0.0) for h, _ in group}
        rewards_t = torch.stack([r for _, r in group])
        m = rewards_t.mean()
        s = rewards_t.std().clamp(min=1.0)
        return {h: (r - m) / s for h, r in group}

    advantages = {pid: torch.zeros(num_rollouts) for pid in range(num_players)}
    reward_stds = {pid: 0.0 for pid in range(num_players)}

    for pid in range(num_players):
        aa_advs = normalize_group(aa_group[pid])
        wo_advs = normalize_group(wo_group[pid])
        for h, adv in {**aa_advs, **wo_advs}.items():
            advantages[pid][h] = adv
        all_r = [r for _, r in aa_group[pid] + wo_group[pid]]
        if all_r:
            reward_stds[pid] = torch.stack(all_r).std().item()

    # ---- PPO update: multiple epochs over the rollout data ----
    avg_ratios = {0: [], 1: []}
    for epoch in range(ppo_epochs):
        for hand_idx, hd in enumerate(all_hand_data):
            for pid in range(num_players):
                if pid not in hd['pmasks']:
                    continue
                result = compute_ppo_loss(
                    agents[pid], pid, hd['pabi'], hd['pmasks'], hd['sim_table'],
                    hd['sim_si'], hd['sim_tpi'], hd['sim_ai'], hd['sim_ps'], hd['sim_ap'], hd['sim_ss'],
                    hd['decision_log'], advantages[pid][hand_idx], ppo_clip_eps)
                if result is None:
                    continue
                loss, ratio = result
                avg_ratios[pid].append(ratio)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(agents[pid].parameters(), grad_clip)
                optimizers[pid].step()
                optimizers[pid].zero_grad()

    # ---- Diagnostics ----
    step_time = time.time() - step_t0

    def get_stats(seat, card):
        s = stats[(seat, card)]
        fr = numpy.mean(s['recent_folds']) if s['recent_folds'] else 0
        fp = numpy.mean(s['fold_probs']) if s['fold_probs'] else 0
        bp = numpy.mean(s['bet_probs']) if s['bet_probs'] else 0
        return fr, fp, bp

    p0_aa_fr, p0_aa_fp, p0_aa_bp = get_stats(0, 'AA')
    p0_wo_fr, p0_wo_fp, p0_wo_bp = get_stats(0, '27o')
    p1_aa_fr, p1_aa_fp, p1_aa_bp = get_stats(1, 'AA')
    p1_wo_fr, p1_wo_fp, p1_wo_bp = get_stats(1, '27o')
    p0_ratio = numpy.mean(avg_ratios[0]) if avg_ratios[0] else 1.0
    p1_ratio = numpy.mean(avg_ratios[1]) if avg_ratios[1] else 1.0

    msg = (f'Step {outer_step:4d} ({step_time:.1f}s) | '
           f'S0: AA[f:{p0_aa_fp:.2f} b:{p0_aa_bp:.2f}] 27[f:{p0_wo_fp:.2f} b:{p0_wo_bp:.2f}] | '
           f'S1: AA[f:{p1_aa_fp:.2f} b:{p1_aa_bp:.2f}] 27[f:{p1_wo_fp:.2f} b:{p1_wo_bp:.2f}] | '
           f'r:{p0_ratio:.2f}/{p1_ratio:.2f} rS:{reward_stds[0]:.1f}/{reward_stds[1]:.1f}')
    print(msg, flush=True)

    with open(results_file, 'a') as f:
        f.write(f'{outer_step},'
                f'{p0_aa_fp:.4f},{p0_wo_fp:.4f},{p1_aa_fp:.4f},{p1_wo_fp:.4f},'
                f'{p0_aa_fr:.4f},{p0_wo_fr:.4f},{p1_aa_fr:.4f},{p1_wo_fr:.4f},'
                f'{reward_stds[0]:.2f},{reward_stds[1]:.2f},'
                f'{p0_ratio:.4f},{p1_ratio:.4f}\n')

print(f'\n=== FINAL ===')
print(f'{"Seat":>4} {"Cards":>4} {"FoldRate":>9} {"FoldProb":>9} {"Total":>6}')
for (seat, card), s in sorted(stats.items()):
    fr = s['folds'] / max(s['total'], 1)
    fp = numpy.mean(s['fold_probs']) if s['fold_probs'] else 0
    print(f'{seat:>4} {card:>4} {fr:>8.1%} {fp:>8.3f} {s["total"]:>6}')
print(f'\nTarget: fold~0 with AA, fold~1 with 27o, symmetric across seats', flush=True)
