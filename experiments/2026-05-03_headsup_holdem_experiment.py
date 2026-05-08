"""
Arbitrary heads-up poker training — 200bb stacks, fully random hands.

Two independent agents play heads-up Texas Hold'em through self-play.
Each rollout deals random hole cards from a fresh 52-card shuffle.
Uses GRPO with global per-player advantage normalization and PPO-style clipping.

Usage:
    python experiments/run_huh_200bb.py
    python experiments/run_huh_200bb.py --resume experiments/checkpoints_huh_200bb/checkpoint_0500.pt
    python experiments/run_huh_200bb.py --steps 5000 --rollouts 64
"""
import sys, os
sys.path.insert(0, '../src')

import torch
import numpy as np
import random
import argparse
import time
import gc
import csv
from ml_modules import PolicyModel, SelfPositionEmbedder, Cards
from sequence_modules import (
    StreetPositionalEncoding, TablePositionalEncoding,
    ActionEncoding, PotSizeSequenceEmbedder,
    PokerSequenceEmbedder,
)
from llm_modules import PokerTransformer
from agent import PokerAgent
from utils import PokerActionValidator, get_min_bet_size_or_raise_size
from simulation import simulate_hand
from hand_strength import determine_winner

num_players = 2
feature_dim = 512
seq_embed_dim = 512
max_seq_len = 512
num_streets = 4

# Transformer (state encoder)
hidden_dim = 512
num_heads = 8
num_layers = 8
dim_feedforward = 1024
dropout = 0.05

small_blind = 1
big_blind = 2
starting_stack = 400
batch_size = 64

learning_rate = 1e-5
num_steps = 20000
num_rollouts = 256
grad_clip = 1.0
ppo_clip_eps = 0.2
ppo_epochs = 1
entropy_start = 0.05
entropy_end = 0.05

device = "cuda" if torch.cuda.is_available() else "cpu"

checkpoints_dir = os.path.join(os.path.dirname("./"), 'checkpoints_huh_200bb')
os.makedirs(checkpoints_dir, exist_ok=True)
results_csv = os.path.join(os.path.dirname("./"), 'results_huh_200bb.csv')

def build_agent():
    cards = Cards(embedding_dim=feature_dim // 2, device=device)
    street_embedder = StreetPositionalEncoding(
        num_streets=num_streets, embedding_dim=seq_embed_dim,
        max_seq_len=max_seq_len, device=device)
    table_position_embedder = TablePositionalEncoding(
        num_players=num_players, embedding_dim=seq_embed_dim,
        max_seq_len=max_seq_len, device=device)
    action_embedder = ActionEncoding(
        embedding_dim=seq_embed_dim, max_seq_len=max_seq_len, device=device)
    pot_size_embedder = PotSizeSequenceEmbedder(
        max_seq_len=max_seq_len, pad_value=-1, device=device)
    poker_sequence_embedder = PokerSequenceEmbedder(
        street_input_dimension=seq_embed_dim,
        table_position_input_dimension=seq_embed_dim,
        action_input_dimension=seq_embed_dim,
        latent_dimensions=[seq_embed_dim * 2, feature_dim],
        device=device)
    transformer = PokerTransformer(
        hidden_dim=hidden_dim, num_layers=num_layers, num_heads=num_heads,
        ff_dim=dim_feedforward, dropout=dropout, device=device)
    self_position_embedder = SelfPositionEmbedder(
        number_of_positions=num_players, embedding_dim=feature_dim, device=device)
    policy_model = PolicyModel(
        num_players=num_players, self_position_embedder=self_position_embedder,
        active_players_hidden_dims=[512, 1024],
        stack_size_hidden_dims=[512, 1024],
        card_embeddings_hidden_dims=[1024, 1024],
        action_type_hidden_dims=[512, 256],
        bet_size_hidden_dims=[512, 256],
        value_output_hidden_dims=[512, 256],
        feature_dim=feature_dim, card_embedding_dim=feature_dim,
        dropout_rate=0.0, device=device)
    return PokerAgent(
        cards, street_embedder, table_position_embedder, action_embedder,
        pot_size_embedder, poker_sequence_embedder, transformer,
        policy_model, device=device)

# ─── Build hand tensors ─────────────────────────────────────────────
def build_hand(deck):
    """Build initial simulation state tensors from a shuffled deck."""
    street_idxs = (torch.zeros((batch_size, max_seq_len)) + num_streets + 2).long()
    table_position_idxs = (torch.zeros((batch_size, max_seq_len)) + num_players).long()
    action_idxs = (torch.zeros((batch_size, max_seq_len)) + 21).long()
    pot_size_sequence = torch.zeros((batch_size, max_seq_len)) - 1

    # Post blinds
    street_idxs[:, :2] = 0
    table_position_idxs[:, 0], table_position_idxs[:, 1] = 0, 1
    action_idxs[:, 0], action_idxs[:, 1] = 0, 1
    pot_size_sequence[:, 0] = small_blind
    pot_size_sequence[:, 1] = small_blind + big_blind

    active_players = torch.ones((batch_size, num_players))
    stack_size = torch.tensor(
        [starting_stack - small_blind, starting_stack - big_blind],
        dtype=torch.float, device=device).unsqueeze(0).repeat(batch_size, 1)

    player_cards = []
    for i in range(num_players):
        cards = torch.zeros((batch_size, 2, 7), dtype=torch.long, device=device)
        ci = deck[0, i * 2:i * 2 + 2]
        cards[:, 0, :2] = ci % 13
        cards[:, 1, :2] = ci // 13
        cards[:, 0, 2:] = 13
        cards[:, 1, 2:] = 4
        player_cards.append(cards)

    table = {
        i: [agents[i], player_cards[i],
            torch.tensor([i], device=device).repeat(batch_size)]
        for i in range(num_players)
    }
    return street_idxs, table_position_idxs, action_idxs, pot_size_sequence, \
           active_players, stack_size, table


# ─── PPO loss helper ────────────────────────────────────────────────
def compute_ppo_loss(agent, player_idx, batch_indices, position_masks,
                    sim_table, sim_street, sim_tpos, sim_action,
                    sim_pot, sim_active, sim_stack,
                    decision_log, advantage, clip_eps,
                    value_target=None):
    """Re-run agent forward on decision points, compute clipped PPO loss.

    Computes loss for both heads:
      Head 1: action type (fold/check/call/bet) — all decisions
      Head 2: bet size class — only decisions where action_type == bet

    Also computes a value head loss (for downstream evaluation):
      Value head predicts pot size won, scaled by starting stack.
      Not used for policy gradient — trained separately via MSE.
    """
    if batch_indices.numel() == 0:
        return None, 0.0, 0.0, 0.0

    decs = [d for d in decision_log if d['player'] == player_idx]
    if len(decs) == 0:
        return None, 0.0, 0.0, 0.0

    bidx = batch_indices
    position = sim_table[player_idx][2][bidx]
    cards = sim_table[player_idx][1][bidx]

    out = agent(
        position, cards,
        sim_street[bidx], sim_tpos[bidx],
        sim_action[bidx], sim_pot[bidx],
        sim_active[bidx].to(device), sim_stack[bidx].to(device))

    # ── Head 1: action type ──
    logits = out['action_type_logits']
    taken = torch.tensor([d['sampled_type'] for d in decs], device=device)
    masks = torch.stack([d['type_mask'] for d in decs]).to(device)
    old_lp_values = []
    for d in decs:
        prob = d['type_probs'][d['sampled_type']].item()
        old_lp_values.append(float(np.log(prob + 1e-8)))
    old_lps = torch.tensor(old_lp_values, device=device)

    n = min(len(taken), logits.shape[0])
    taken, masks, old_lps, logits = taken[:n], masks[:n], old_lps[:n], logits[:n]

    masked = logits.masked_fill(~masks, float('-inf'))
    new_lps_full = torch.nn.functional.log_softmax(masked, dim=-1)
    new_lps = new_lps_full[torch.arange(n, device=device), taken]

    ratio = torch.exp(new_lps - old_lps.detach())
    clipped = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps)
    surr1 = ratio * advantage
    surr2 = clipped * advantage
    policy_loss = -torch.min(surr1, surr2).mean()

    # ── Head 2: bet size (only decisions where action_type == bet) ──
    bet_decs = [(i, d) for i, d in enumerate(decs) if d['sampled_type'] == PolicyModel.ACTION_BET]
    if bet_decs:
        bet_size_logits = out['bet_size_logits'][:n]
        for _, d in bet_decs:
            if d['sampled_type'] != PolicyModel.ACTION_BET:
                continue
        bet_taken = torch.tensor([d['sampled_bet_class'] for _, d in bet_decs], device=device)
        bet_masks = torch.stack([d['bet_size_mask'] for _, d in bet_decs]).to(device)
        bet_old_lps = torch.tensor(
            [np.log(d['bet_probs'][d['sampled_bet_class']] + 1e-8) for _, d in bet_decs],
            device=device
        )
        nb = min(len(bet_taken), bet_size_logits.shape[0])
        bet_taken, bet_masks, bet_old_lps, bet_size_logits = (
            bet_taken[:nb], bet_masks[:nb], bet_old_lps[:nb], bet_size_logits[:nb]
        )
        bet_masked = bet_size_logits.masked_fill(~bet_masks, float('-inf'))
        bet_new_lps_full = torch.nn.functional.log_softmax(bet_masked, dim=-1)
        bet_new_lps = bet_new_lps_full[torch.arange(nb, device=device), bet_taken]
        bet_ratio = torch.exp(bet_new_lps - bet_old_lps.detach())
        bet_clipped = bet_ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps)
        bet_surr1 = bet_ratio * advantage
        bet_surr2 = bet_clipped * advantage
        policy_loss = policy_loss - torch.min(bet_surr1, bet_surr2).mean()

    # Entropy bonus
    probs = torch.softmax(masked, dim=-1)
    entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=-1).mean()

    # Value head loss: train value head to predict pot size won, scaled by starting stack.
    # Used for downstream evaluation only — not for policy gradient decisions.
    value_pred = out['value_pred'].squeeze(-1)
    if value_target is not None:
        # Negative MSE (maximization convention): -(pred - target)^2
        value_loss = -(value_pred - value_target.to(device)).pow(2).mean()
    else:
        value_loss = 0.0

    return policy_loss, entropy, ratio.detach().mean().item(), value_loss.item()

suits = {0:"C", 1:"D", 2:"H", 3:"S"}
ranks = {
    0: "2",
    1: "3",
    2: "4",
    3: "5",
    4: "6",
    5: "7",
    6: "8",
    7: "9",
    8: "T",
    9: "J",
    10: "Q",
    11: "K",
    12: "A" 
}

# ─── Eval function ──────────────────────────────────────────────────
def run_eval(eval_hands, num_eval_hands=200):
    """Run evaluation hands with fixed card assignments, no gradients."""
    results = {}
    for name, p0_cards, p1_cards in eval_hands:
        results[name] = {'p0_decisions': [], 'p1_decisions': []}

    for _ in range(num_eval_hands):
        for name, p0_cards, p1_cards in eval_hands:
            forced = p0_cards + p1_cards
            rest = [c for c in range(52) if c not in forced]
            deck = torch.cat([
                torch.tensor(forced, dtype=torch.long),
                torch.tensor(rest, dtype=torch.long)[torch.randperm(len(rest))],
            ]).unsqueeze(0)

            with torch.no_grad():
                si, tpi, ai, ps, ap, ss, tbl = build_hand(deck)
                sim = simulate_hand(
                    num_players, si, tpi, ai, ps, ap, ss,
                    {i: [agents[i], tbl[i][1], tbl[i][2]] for i in range(num_players)},
                    action_validator, deck)
            sim_si, sim_tpi, sim_ai, sim_ps, sim_ap, sim_ss, sim_table, dlog = sim

            for d in dlog:
                pid = d['player']
                key = f'p{pid}_decisions'
                results[name][key].append(d)

    # Print summary
    print('  Eval summary (averaged across {} hands each):'.format(num_eval_hands))
    for name, p0_c, p1_c in eval_hands:
        p0_decis = results[name]['p0_decisions']
        p1_decis = results[name]['p1_decisions']
        p0_types = np.array([d['sampled_type'] for d in p0_decis]) if p0_decis else []
        p1_types = np.array([d['sampled_type'] for d in p1_decis]) if p1_decis else []
        p0_probs = np.array([d['type_probs'] for d in p0_decis]) if p0_decis else []
        p1_probs = np.array([d['type_probs'] for d in p1_decis]) if p1_decis else []

        line = f'    {name} (P0={p0_c}, P1={p1_c}): '
        if p0_probs.size > 0:
            line += f'P0 fold={p0_probs[:,0].mean():.2f} check={p0_probs[:,1].mean():.2f} call={p0_probs[:,2].mean():.2f} bet={p0_probs[:,3].mean():.2f} | '
        if p1_probs.size > 0:
            line += f'P1 fold={p1_probs[:,0].mean():.2f} check={p1_probs[:,1].mean():.2f} call={p1_probs[:,2].mean():.2f} bet={p1_probs[:,3].mean():.2f}'
        print(line)

# ─── Initialize ─────────────────────────────────────────────────────
agents = [build_agent(), build_agent()]
optimizers = [torch.optim.AdamW(a.parameters(), lr=learning_rate, weight_decay=1e-2)
              for a in agents]

total_params = sum(p.numel() for p in agents[0].parameters())
print(f'Params per agent: {total_params:,}')
print(f'Config: steps={num_steps}, rollouts={num_rollouts}, lr={learning_rate}, '
      f'grad_clip={grad_clip}, stacks={starting_stack}')
print(f'Checkpoints: {checkpoints_dir}')
print(f'Results CSV: {results_csv}')
print()

action_validator = PokerActionValidator(
    num_players=num_players, small_blind=small_blind,
    big_blind=big_blind, starting_stack_sizes=starting_stack)

# Eval hand set: (display_name, p0_card_indices, p1_card_indices)
# Card indices: rank + suit*13, where rank 0=2..12=A
AA_CARDS = [12, 25]        # A spades, A hearts
KK_CARDS = [11, 24]        # K spades, K hearts
QQ_CARDS = [10, 23]        # Q spades, Q hearts
AQ_CARDS = [12, 23]        # A spades, Q hearts
KJ_CARDS = [11, 22]        # K spades, J hearts
TW7_CARDS = [0, 18]        # 2 spades, 7 hearts
NN_CARDS = [8, 21]         # 9 spades, 9 hearts
MM_CARDS = [7, 19]         # 8 spades, 8 hearts

eval_hands_list = [
    ('AA_vs_27o', AA_CARDS, TW7_CARDS),
    ('27o_vs_AA', TW7_CARDS, AA_CARDS),
    ('KK_vs_QQ', KK_CARDS, QQ_CARDS),
    ('AQ_vs_KJ', AQ_CARDS, KJ_CARDS),
    ('99_vs_88', NN_CARDS, MM_CARDS),
]

start_step = 0

csv_header = [
    'step', 'time_s',
    'p0_r_avg', 'p0_r_std', 'p0_fold_rate', 'p0_check_rate', 'p0_call_rate',
    'p0_bet_rate', 'p0_win_rate', 'p0_avg_win', 'p0_avg_lose',
    'p0_grad_norm', 'p0_loss', 'p0_value_loss',
    'p1_r_avg', 'p1_r_std', 'p1_fold_rate', 'p1_check_rate', 'p1_call_rate',
    'p1_bet_rate', 'p1_win_rate', 'p1_avg_win', 'p1_avg_lose',
    'p1_grad_norm', 'p1_loss', 'p1_value_loss',
    'entropy_coef', 'learning_rate'
]
csv_file_open = open(results_csv, 'a', newline='')
csv_writer = csv.writer(csv_file_open)
if start_step == 0 or not os.path.exists(results_csv):
    csv_writer.writerow(csv_header)
    csv_file_open.flush()


print(f'\n{"="*80}')
print(f'Heads-up 200bb training — {num_steps} steps x {num_rollouts} rollouts')
print(f'Total hands: {num_steps * num_rollouts:,}')
print(f'{"="*80}\n', flush=True)

for step in range(start_step, num_steps):
    step_t0 = time.time()

    # Entropy coefficient: linear decay
    entropy_coef = entropy_start + (entropy_end - entropy_start) * (step / num_steps)

    step_rewards = {0: [], 1: []}
    all_hand_data = []

    deck = torch.argsort(torch.rand(1, 52)) # create new deck set.

    # --- Collect rollouts ---
    for counter in range(num_rollouts):

        if counter%16==0:
            deck = torch.argsort(torch.rand(1, 52))

        deck[0, 4:] = deck[0, 4:][torch.randperm(48)] # shuffle the runouts.

        with torch.no_grad():
            si, tpi, ai, ps, ap, ss, table = build_hand(deck)
            sim = simulate_hand(
                num_players, si, tpi, ai, ps, ap, ss,
                {i: [agents[i], table[i][1], table[i][2]] for i in range(num_players)},
                action_validator, deck)

        sim_si, sim_tpi, sim_ai, sim_ps, sim_ap, sim_ss, sim_table, decision_log = sim

        # Compute rewards
        final_stacks = sim_ss[-1]
        final_active = sim_ap[-1]
        hand_table = {
            i: [None, sim_table[i][1], sim_table[i][2][-1]] for i in range(num_players)
        }
        rew_tensor = determine_winner(
            active_players=final_active,
            pot_size_sequence=sim_ps[-1],
            stack_sizes=final_stacks,
            table=hand_table,
            starting_stack_size=starting_stack,
        )

        for pid in range(num_players):
            step_rewards[pid].append(rew_tensor[pid].item())

        # Store decision indices for gradient update
        nta = action_validator.get_next_to_act(sim_si, sim_tpi, sim_ai, sim_ap)
        pabi = {i: torch.where(nta == i)[0] for i in range(num_players)}
        pmasks = {
            i: (sim_ai[pabi[i] + 1] == 21).float().argmax(dim=1)
            for i in range(num_players) if pabi[i].numel() > 0
        }

        all_hand_data.append({
            'pabi': pabi, 'pmasks': pmasks,
            'sim_table': [
                [e.detach() if isinstance(e, torch.Tensor) else e
                 for e in sim_table[i]]
                for i in range(num_players)
            ],
            'sim_si': sim_si.detach(), 'sim_tpi': sim_tpi.detach(),
            'sim_ai': sim_ai.detach(), 'sim_ps': sim_ps.detach(),
            'sim_ap': sim_ap.detach(), 'sim_ss': sim_ss.detach(),
            'decision_log': decision_log,
        })

        # Free memory every 32 rollouts
        if (counter + 1) % 32 == 0:
            gc.collect()

    # --- GRPO: normalize rewards per player across all rollouts ---
    advantages = {}
    for pid in range(num_players):
        r_tensor = torch.tensor(step_rewards[pid])
        mean_r, std_r = r_tensor.mean(), max(r_tensor.std(), 1e-6)
        advantages[pid] = (r_tensor - mean_r) / std_r

    # --- PPO gradient updates ---
    grad_norms = {0: 0.0, 1: 0.0}
    losses = {0: 0.0, 1: 0.0}
    value_losses = {0: 0.0, 1: 0.0}
    ratio_avgs = {0: [], 1: []}
    
#    for pid in range(num_players):
#        total_loss = None
#        for hand_idx, hd in enumerate(all_hand_data):
#            if pid not in hd['pmasks']:
#                continue
#            loss, entropy, ratio = compute_ppo_loss(
#                agents[pid], pid,
#                hd['pabi'][pid], hd['pmasks'].get(pid),
#                hd['sim_table'], hd['sim_si'], hd['sim_tpi'],
#                hd['sim_ai'], hd['sim_ps'], hd['sim_ap'], hd['sim_ss'],
#                hd['decision_log'], advantages[pid][hand_idx], ppo_clip_eps)
#            if loss is None:
#                continue

#            if total_loss is None:
#                total_loss = loss - entropy_coef * entropy
#            else:
#                total_loss += loss - entropy_coef * entropy
#            ratio_avgs[pid].append(ratio)

#        optimizers[pid].zero_grad()
#        total_loss.backward()
#        gn = torch.nn.utils.clip_grad_norm_(agents[pid].parameters(), grad_clip)
#        optimizers[pid].step()

#        grad_norms[pid] = gn.item() if isinstance(gn, torch.Tensor) else float(gn)
#        losses[pid] = total_loss.item()

    ppo_batch_size = 16

    for ppo_repeat in range(3):
    
        for pid in range(num_players):
    
            hand_indices = [
                i for i, hd in enumerate(all_hand_data)
                if pid in hd['pmasks']
            ]
        
            # shuffle for SGD behavior
            random.shuffle(hand_indices)
        
            for start in range(0, len(hand_indices), ppo_batch_size):
        
                batch_idxs = hand_indices[start:start + ppo_batch_size]
        
                total_loss = 0.0
                count = 0
        
                for hand_idx in batch_idxs:
                    hd = all_hand_data[hand_idx]
        
                    loss, entropy, ratio, vloss = compute_ppo_loss(
                        agents[pid], pid,
                        hd['pabi'][pid], hd['pmasks'].get(pid),
                        hd['sim_table'], hd['sim_si'], hd['sim_tpi'],
                        hd['sim_ai'], hd['sim_ps'], hd['sim_ap'], hd['sim_ss'],
                        hd['decision_log'],
                        advantages[pid][hand_idx],
                        ppo_clip_eps,
                        value_target=advantages[pid][hand_idx] / starting_stack,
                    )

                    if loss is None:
                        continue

                    total_loss += (loss - entropy_coef * entropy + vloss)
                    count += 1
                    ratio_avgs[pid].append(ratio)
                    value_losses[pid] += vloss
        
                if count == 0:
                    continue
        
                total_loss = total_loss / count
        
                optimizers[pid].zero_grad()
                total_loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(
                    agents[pid].parameters(),
                    grad_clip
                )
                optimizers[pid].step()
        
                grad_norms[pid] = float(gn)
                losses[pid] = total_loss.item()

    # Average value losses across all PPO batches for logging
    total_vl_count = sum(1 for hd in all_hand_data for pid in range(num_players)
                         if pid in hd['pmasks'])
    if total_vl_count > 0:
        for pid in range(num_players):
            value_losses[pid] /= max(total_vl_count, 1)

    # --- Per-step console output ---
    step_time = time.time() - step_t0
    r0_arr = np.array(step_rewards[0])
    r1_arr = np.array(step_rewards[1])

    # Action type stats from decision logs
    action_counts = {0: [0] * 4, 1: [0] * 4}  # fold, check, call, bet
    action_totals = {0: 0, 1: 0}
    for hd in all_hand_data:
        for d in hd['decision_log']:
            pid = d['player']
            action_totals[pid] += 1
            for at in range(4):
                action_counts[pid][at] += d['type_probs'][at].item()

    p0_fr = action_counts[0][0] / max(action_totals[0], 1)
    p0_br = action_counts[0][3] / max(action_totals[0], 1)
    p1_fr = action_counts[1][0] / max(action_totals[1], 1)
    p1_br = action_counts[1][3] / max(action_totals[1], 1)

    print(f'Step {step + 1:05d}/{num_steps} ({step_time:.1f}s) | '
          f'P0: r_avg={r0_arr.mean():+6.1f} r_std={r0_arr.std():6.1f} '
          f'fold={p0_fr:.1%} bet={p0_br:.1%} | '
          f'P1: r_avg={r1_arr.mean():+6.1f} r_std={r1_arr.std():6.1f} '
          f'fold={p1_fr:.1%} bet={p1_br:.1%} | '
          f'ent={entropy_coef:.4f} lr={learning_rate:.2e}',
          flush=True)

    # --- Detail output every 100 steps ---
    p0_cr = action_counts[0][1] / max(action_totals[0], 1)
    p0_ca = action_counts[0][2] / max(action_totals[0], 1)
    p1_cr = action_counts[1][1] / max(action_totals[1], 1)
    p1_ca = action_counts[1][2] / max(action_totals[1], 1)

    p0_wins = sum(1 for r in step_rewards[0] if r > 0) / len(step_rewards[0])
    p1_wins = sum(1 for r in step_rewards[1] if r > 0) / len(step_rewards[1])
    p0_avg_win = np.mean([r for r in step_rewards[0] if r > 0]) if any(r > 0 for r in step_rewards[0]) else 0
    p0_avg_lose = np.mean([r for r in step_rewards[0] if r < 0]) if any(r < 0 for r in step_rewards[0]) else 0
    p1_avg_win = np.mean([r for r in step_rewards[1] if r > 0]) if any(r > 0 for r in step_rewards[1]) else 0
    p1_avg_lose = np.mean([r for r in step_rewards[1] if r < 0]) if any(r < 0 for r in step_rewards[1]) else 0

    if (step + 1) % 1 == 0:
        print(f'  --- Step {step + 1} detail ---')
        print(f'  P0 hole cards: {
                (
                    ranks[deck[0][0].item()%13]
                    +suits[deck[0][0].item()//13]
                    +ranks[deck[0][1].item()%13]
                    +suits[deck[0][1].item()//13]
                )
            }'
        )
        print(f'  P1 hole cards: {
                (
                    ranks[deck[0][2].item()%13]
                    +suits[deck[0][2].item()//13]
                    +ranks[deck[0][3].item()%13]
                    +suits[deck[0][3].item()//13]
                )
            }'
        )
        print(f'  P0: check={p0_cr:.1%} call={p0_ca:.1%} win={p0_wins:.0%} '
              f'avg_win=+{p0_avg_win:.1f} avg_lose={p0_avg_lose:.1f} '
              f'grad={grad_norms[0]:.2f} loss={losses[0]:.2f} val_loss={value_losses[0]:.4f}')
        print(f'  P1: check={p1_cr:.1%} call={p1_ca:.1%} win={p1_wins:.0%} '
              f'avg_win=+{p1_avg_win:.1f} avg_lose={p1_avg_lose:.1f} '
              f'grad={grad_norms[1]:.2f} loss={losses[1]:.2f} val_loss={value_losses[1]:.4f}')
        print(f'  Hands played: {(step + 1) * num_rollouts:,}', flush=True)

    # --- CSV logging ---
    csv_writer.writerow([
        step + 1, round(step_time, 1),
        round(r0_arr.mean(), 3), round(r0_arr.std(), 3),
        round(p0_fr, 4), round(p0_cr, 4), round(p0_ca, 4),
        round(p0_br, 4), round(p0_wins, 4), round(p0_avg_win, 3), round(p0_avg_lose, 3),
        round(grad_norms[0], 4), round(losses[0], 4), round(value_losses[0], 4),
        round(r1_arr.mean(), 3), round(r1_arr.std(), 3),
        round(p1_fr, 4), round(p1_cr, 4), round(p1_ca, 4),
        round(p1_br, 4), round(p1_wins, 4), round(p1_avg_win, 3), round(p1_avg_lose, 3),
        round(grad_norms[1], 4), round(losses[1], 4), round(value_losses[1], 4),
        round(entropy_coef, 6), round(learning_rate, 6),
    ])
    csv_file_open.flush()

    # --- Checkpointing ---
    if (step + 1) % 100 == 0:
        torch.save(agents[0].state_dict(),
                   os.path.join(checkpoints_dir, 'agent_0.pt'))
        torch.save(agents[1].state_dict(),
                   os.path.join(checkpoints_dir, 'agent_1.pt'))

    if (step + 1) % 100 == 0:
        ckpt_path = os.path.join(checkpoints_dir, f'checkpoint_{step + 1:05d}.pt')
        torch.save({
            'agent_0': agents[0].state_dict(),
            'agent_1': agents[1].state_dict(),
            'optimizer_0': optimizers[0].state_dict(),
            'optimizer_1': optimizers[1].state_dict(),
            'step': step + 1,
        }, ckpt_path)
        print(f'  Saved checkpoint: {ckpt_path}', flush=True)

    # --- Periodic eval every 1000 steps ---
    if (step + 1) % 100 == 0:
        print(f'\n  === Eval at step {step + 1} ===')
        run_eval(eval_hands_list, num_eval_hands=200)
        print()

    # GPU memory cleanup every 100 steps
    if (step + 1) % 100 == 0 and device == 'cuda':
        torch.cuda.empty_cache()

    del all_hand_data
    gc.collect()

# ─── Final checkpoint ───────────────────────────────────────────────
final_ckpt = os.path.join(checkpoints_dir, f'checkpoint_{num_steps:05d}.pt')
torch.save({
    'agent_0': agents[0].state_dict(),
    'agent_1': agents[1].state_dict(),
    'optimizer_0': optimizers[0].state_dict(),
    'optimizer_1': optimizers[1].state_dict(),
    'step': num_steps,
}, final_ckpt)
torch.save(agents[0].state_dict(), os.path.join(checkpoints_dir, 'agent_0.pt'))
torch.save(agents[1].state_dict(), os.path.join(checkpoints_dir, 'agent_1.pt'))
print(f'\nFinal checkpoint saved: {final_ckpt}')

# ─── Final eval ─────────────────────────────────────────────────────
print('\n=== Final eval ===')
run_eval(eval_hands_list, num_eval_hands=200)

csv_file_open.close()
print(f'\nTraining complete. Results written to {results_csv}')
