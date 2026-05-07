# Training Plan: Arbitrary Heads-Up Hold'em (200bb)

## Objective

Train two separate agents with independent weights to play heads-up Texas Hold'em with 200 big blinds (400 chips, SB=1, BB=2), using self-play reinforcement learning with GRPO (Group Relative Policy Optimization). Each agent plays from a fixed seat position.

## Environment Configuration

| Parameter | Value | Rationale |
|---|---|---|
| Starting stack | 400 (200bb) | Full-depth play, meaningful bet sizing |
| Small blind | 1 | - |
| Big blind | 2 | - |
| Device | `cuda` (RTX 5090, 32GB) | GPU required for 10k steps |
| Steps | 10000 | Extended training for convergence |
| Rollouts per step | 128 | High-variance advantage estimation |
| Agents | 2 (independent weights) | Seat 0 and Seat 1 each get their own policy |
| Total hands | 1,280,000 | 10000 × 128 |

## Model Architecture

Use the existing `PokerAgent` with the two-headed policy model (action type + bet size fraction). Do **not** use the LLM path; use `PokerSequenceTransformer` for the state encoder to keep training self-contained and fast.

### Agent construction (follow `test_aa_vs_27.py:build_agent()` pattern)

```
feature_dim     = 256         # Increased from 128 for 200bb nuance
seq_embed_dim   = 64          # Increased from 32 for richer sequence features
max_seq_len     = 128         # Same as existing (sufficient for 200bb hands)
num_streets     = 4           # preflop, flop, turn, river

# Transformer (state encoder)
hidden_dim      = 256
num_heads       = 8
num_layers      = 4
dim_feedforward = 1024
dropout         = 0.05

# Policy head hidden layers
action_type_hidden   = [512, 256]
bet_size_hidden      = [512, 256]
card_embeddings_hidden = [1024, 1024]
stack_size_hidden    = [512, 1024]
active_players_hidden = [512, 1024]
final_output_hidden  = [512, 256]
value_hidden         = [512, 256]
```

Expected parameter count per agent: ~8-10M (fits comfortably in 32GB VRAM with 2 agents + optimizer states + activation buffers for 128-batch rollouts).

**Why larger than `test_aa_vs_27.py`:** 200bb require nuanced bet sizing, position-aware strategy, and implicit hand-range reasoning that 128-dim features can't capture. The `run_random_two_agents.py` config (256-dim) is the right starting point.

## Hand Generation

### Hole cards: randomly sampled from full 52-card deck

Each rollout deals both players a random 2-card hand from a fresh shuffle. This exposes both agents to the full hand-strength spectrum during training:

- Premium: AA, KK, QQ, AKs
- Strong: TT-99, AJ, KQ
- Medium: pairs 22-88, broadway draws
- Weak: 27o, 32o, 54o

### Board runouts: random for each rollout

The remaining 50 cards after the hole deal are shuffled fresh each rollout. This means:

- Same hole cards across rollouts within a step can see **different board textures** (wet vs dry, suited connectors hitting, etc.)
- This is essential: agents must learn expected-value strategy against a distribution of runouts, not exploit a fixed board

**Implementation:** The `build_hand()` function (see `test_aa_vs_27.py`) already supports random deck shuffling. Use `torch.argsort(torch.rand(1, 52))` for each rollout's deck. Remove the `place_cards_at_front` constraint used in the fixed-card experiments.

### Seat alternation

In heads-up, the button alternates. For simplicity, keep Seat 0 always as small blind, Seat 1 as big blind. Both agents learn to handle BTN/SB transitions post-flop (the existing simulation handles this correctly in `utils.py:_get_first_to_act_postflop`).

## Training Loop Structure

### Per step:

```python
for step in range(10000):
    step_t0 = time.time()
    step_rewards = {0: [], 1: []}
    step_data = []          # (log_probs, rewards, entropy) tuples per player
    all_hand_inputs = []    # simulation state tensors

    # --- Collect 128 rollouts ---
    for _ in range(128):
        deck = torch.argsort(torch.rand(1, 52))

        with torch.no_grad():
            si, tpi, ai, ps, ap, ss, table = build_hand(2, batch_size, agents, 1, 2, 400, deck)
            sim = simulate_hand(2, si, tpi, ai, ps, ap, ss, table, validator, deck)

        # Sim returns: sim_si, sim_tpi, sim_ai, sim_ps, sim_ap, sim_ss, sim_table, decision_log
        rewards = determine_winner(sim_ap[-1], sim_ps[-1], sim_ss[-1], sim_table, 400)

        for pid in range(2):
            step_rewards[pid].append(rewards[pid].item())

        # Store detached tensors for backward pass
        all_hand_inputs.append({ ... detached state ... })

    # --- GRPO advantage normalization ---
    for pid in range(2):
        r_tensor = torch.tensor(step_rewards[pid])
        mean_r, std_r = r_tensor.mean(), max(r_tensor.std(), 1e-6)
        advantages = (r_tensor - mean_r) / std_r

    # --- Policy gradient updates ---
    for hand_input in all_hand_inputs:
        for pid in range(2):
            # Re-run agent forward at decision points
            # Compute log_prob of actions taken
            # Policy loss = -(log_prob * advantage).mean()
            # Entropy bonus = entropy * entropy_coeff
            # Total loss = policy_loss + entropy_bonus
            loss.backward()
            clip_grad_norm_(grad_clip)
            optimizer.step()
            optimizer.zero_grad()
```

### Key differences from existing scripts:

1. **No fixed card assignment** — fully random deals
2. **No epsilon-greedy** — entropy bonus handles exploration
3. **Single epoch per step** (not PPO multi-epoch) — simpler, with 128 rollouts the gradient signal is already well-estimated
4. **GRPO normalization is global per player** — not split by card type, since we're sampling from the full distribution

## Hyperparameters

| Parameter | Value | Rationale |
|---|---|---|
| Learning rate | 3e-4 | AdamW default, sufficient for 10k steps |
| Weight decay | 1e-2 | Regularization |
| Entropy coefficient | 0.01 → 0.001 (linear decay over 10k steps) | Early exploration, late exploitation |
| Gradient clipping | 1.0 | Prevents gradient explosion |
| Batch size (sequence length) | 1024 | Long enough for 200bb hands |
| Warmup steps | 0 | Not needed with GRPO |

## Checkpointing

### Model weight saving

Save agent state dicts periodically. Use a checkpoint directory under `experiments/checkpoints_huh_200bb/`.

| Save frequency | Details |
|---|---|
| Every 500 steps | Full checkpoint: both agent states, optimizer states, step number |
| Every 100 steps | Agent state dicts only (lightweight, ~40MB each) |
| Final step | Full checkpoint |

Directory structure:
```
experiments/
  checkpoints_huh_200bb/
    agent_0.pt                    # latest agent 0 weights
    agent_1.pt                    # latest agent 1 weights
    checkpoint_0500.pt            # full checkpoint at step 500
    checkpoint_1000.pt
    ...
    checkpoint_10000.pt           # final
```

A 10M-parameter agent state dict is ~40MB (float32). Two agents + optimizers per full checkpoint = ~320MB. At 20 full checkpoints (every 500 steps), total disk = ~6.4GB. Manageable.

**Load capability:** The script must accept a `--resume` flag that loads a checkpoint and continues training from the saved step with optimizer state restored.

## Per-Step Reporting

### Console output (every step):

```
Step 00128/10000 (4.2s) | P0: r_avg=+3.2 r_std=18.7 fold_rate=12.3% bet_rate=45.2% | P1: r_avg=-3.1 r_std=19.1 fold_rate=11.8% bet_rate=44.7% | ent=0.008 lr=2.97e-4
```

Fields:
- `r_avg`: mean reward across 128 rollouts (should be ~zero-sum: P0 + P1 ≈ 0)
- `r_std`: reward standard deviation (measures learning signal variance)
- `fold_rate`: fraction of decision points where agent chose fold
- `bet_rate`: fraction of decision points where agent chose bet
- `ent`: current entropy coefficient
- `lr`: current learning rate

### Console output (every 100 steps, additional detail):

```
--- Step 00100 detail ---
P0: check_rate=22.1% call_rate=20.5% avg_bet_size=14.3bb  | P1: check_rate=21.8% call_rate=21.0% avg_bet_size=13.9bb
P0: win_rate=48.4% avg_win=+8.7 avg_lose=-12.3             | P1: win_rate=51.6% avg_win=+9.1 avg_lose=-11.8
P0: grad_norm=0.82 loss=-2.41                                | P1: grad_norm=0.79 loss=-2.38
Hands played: 12,800
```

### CSV logging (every step, append to file):

File: `experiments/results_huh_200bb.csv`

```csv
step,time_s,p0_r_avg,p0_r_std,p0_fold_rate,p0_check_rate,p0_call_rate,p0_bet_rate,p0_win_rate,p0_avg_win,p0_avg_lose,p0_grad_norm,p0_loss,p1_r_avg,p1_r_std,p1_fold_rate,p1_check_rate,p1_call_rate,p1_bet_rate,p1_win_rate,p1_avg_win,p1_avg_lose,p1_grad_norm,p1_loss,entropy_coef,learning_rate
```

### Periodic diagnostics (every 1000 steps):

Run 200 evaluation hands (no gradient) with a curated set of known hands to assess strategy quality:

| Eval hand | Seat 0 | Seat 1 | Expected behavior |
|---|---|---|---|
| AA vs 27o | AA | 27o | P0 bets 90%+, P1 folds 80%+ |
| 27o vs AA | 27o | AA | P0 folds 80%+, P1 bets 90%+ |
| KK vs QQ | KK | QQ | P0 raises, P1 calls/raises |
| AQ vs KJ | AQ | KJ | Coordinated aggression |
| 99 vs 88 | 99 | 88 | Similar aggression, P0 slightly ahead |

Print fold/check/call/bet probabilities for both agents at each decision point, averaged across the 200 eval hands.

## Memory Management

200bb hands can be long (many betting rounds per street). With 128 rollouts and batch_size=1024:

- **Detach all simulation tensors** before storing in `all_hand_inputs`
- **Clear `decision_log`** and model outputs after each rollout
- **Call `gc.collect()`** after every 32 rollouts to free CPU memory from decision logs
- **Use `torch.cuda.empty_cache()`** sparingly (every 100 steps) to guard against GPU fragmentation
- The `test_aa_vs_27.py` pattern of re-running the agent forward on decision indices during the gradient pass already avoids storing activations during rollout

## Implementation File

Create: `experiments/run_huh_200bb.py`

This follows the structure of `run_random_two_agents.py` (separate agents, two-headed policy, decision log) with these modifications:

1. **`build_hand()`**: random hole cards (no `place_cards_at_front`)
2. **Hand generation**: `torch.argsort(torch.rand(1, 52))` per rollout
3. **GRPO**: per-player global normalization across all 128 rollouts
4. **Checkpointing**: `torch.save()` state dicts at configured intervals
5. **Resume**: `--resume <checkpoint_path>` argument
6. **Reporting**: per-step console + CSV + periodic eval
7. **Entropy decay**: linear schedule from 0.01 → 0.001
8. **No epsilon-greedy**: removed exploration mechanism (rely on entropy bonus)
9. **Larger stacks**: `starting_stack_sizes = 400`, `small_blind = 1`, `big_blind = 2`

## Expected Timeline

| Milestone | Step | Hands played | Expected behavior |
|---|---|---|---|
| Blinding period | 0-500 | 0-64K | Random actions, high entropy, rewards ≈ 0 |
| Early learning | 500-2000 | 64K-256K | Agents learn to not call with garbage, raise with premium |
| Strategy formation | 2000-5000 | 256K-640K | Position-aware betting, fold equity understood |
| Refinement | 5000-8000 | 640K-1M | Nuanced bet sizing, semi-bluffing |
| Convergence | 8000-10000 | 1M-1.28M | Stable win rates, consistent stratification by hand strength |

At ~4-8s per step (128 rollouts × ~300 actions/hand × forward+backward), expect 11-22 hours total wall time on RTX 5090.

## Success Criteria

After 10,000 steps, both agents should:

1. **Never fold AA/KK preflop** — fold rate < 1% with top pairs
2. **Fold 27o/32o when faced with a raise** — fold rate > 70%
3. **Show position awareness** — higher bet rate on BTN vs SB
4. **Approximate zero-sum** — P0 avg reward + P1 avg reward ≈ 0 ± 3bb
5. **Beat random baseline** — win rate > 55% against random play at 200bb

## Dependencies & Imports

```python
import sys, os, gc, time, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import torch
import numpy as np
from ml_modules import PolicyModel, SelfPositionEmbedder, Cards
from sequence_modules import (
    StreetPositionalEncoding, TablePositionalEncoding,
    ActionEncoding, PotSizeSequenceEmbedder,
    PokerSequenceEmbedder, PokerSequenceTransformer,
)
from agent import PokerAgent
from utils import PokerActionValidator
from simulation import simulate_hand
from hand_strength import determine_winner
from ml_ops_utils import print_gpu_memory
```

No new dependencies beyond what's already installed in the `poker_environment` conda env.

## File Structure After Completion

```
experiments/
  run_huh_200bb.py              # main training script
  results_huh_200bb.csv         # per-step CSV log
  checkpoints_huh_200bb/
    agent_0.pt                  # latest weights (updated every 100 steps)
    agent_1.pt
    checkpoint_0500.pt          # full checkpoints every 500 steps
    checkpoint_1000.pt
    ...
    checkpoint_10000.pt
```
