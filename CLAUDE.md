# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This project fine-tunes a neural network policy to play Texas Hold'em poker through self-play reinforcement learning using a GRPO (Group Relative Policy Optimization) framework. An LLM (Qwen3 1.7B) or a lighter transformer acts as a feature extractor, encoding game state embeddings that feed into a trainable policy network which outputs action probabilities over a 21-action space.

## Environment

- Python env: `~/.miniconda3/envs/poker_environment/` (torch 2.10+cu128, transformers 5.2)
- GPU: NVIDIA RTX 5090 (32 GB VRAM)
- Local models live in `./models/` — the default LLM is `qwen3-1point7b/`
- No package manager or test runner is configured; everything runs directly with `python` or in Jupyter notebooks

## Quick Start — AA vs 27 Learning Test

The `test_aa_vs_27.py` script is the smoke test for whether the model learns. It sets up a heads-up game where Player 0 always gets AA and Player 1 always gets 27 offsuit. After ~30 steps of 50 rollouts each, P0 should show positive average reward and P1 should lose only the blinds (i.e., learn to fold):

```bash
python test_aa_vs_27.py
```

This runs entirely on CPU with a small transformer (no LLM loaded), so it's fast and doesn't need GPU.

## Architecture

### Data flow per decision step

1. **Simulation state** — `simulation.py:simulate_hand()` steps through a poker hand action by action, maintaining tensor sequences for streets, table positions, actions, pot sizes, active players, and stacks.
2. **PokerActionValidator** — `utils.py` determines whose turn it is and what actions are legal based on betting history.
3. **PokerAgent forward pass** — `src/agent.py`:
   - Cards are encoded by `Cards` (rank + suit embeddings)
   - Game state sequences pass through `StreetPositionalEncoding`, `TablePositionalEncoding`, `ActionEncoding`, `PotSizeSequenceEmbedder` (all in `sequence_modules.py`)
   - These are combined by `PokerSequenceEmbedder` into per-timestep embeddings
   - Embeddings go through either the LLM (hooked at layer 27 post-LN) or `PokerSequenceTransformer` for a contextualized state vector
   - `PolicyModel` (`ml_modules.py`) concatenates the LLM state with self-position, active-players, stack-size, and card embeddings, then outputs 21 action logits + a value prediction
4. **Action sampling** — legal actions are masked with `-inf`, then sampled from softmax via `Categorical`
5. **Reward** — `hand_strength.py:determine_winner()` computes reward as final stack minus starting stack, using a 6-tuple hand rank evaluator
6. **Gradient update** — advantage is the raw reward (GRPO: group-normalized), loss is `-(log_prob * reward).mean() - entropy_coeff * entropy`

### Action space (21 actions)

| Index | Meaning |
|-------|---------|
| 0-1 | Post small/big blind |
| 2 | Fold |
| 3 | Check |
| 4 | Call |
| 5-16 | Bet/raise sizes (12 logarithmically spaced sizes, min to all-in) |
| 17-18 | Inactive (folded / all-in) |
| 19 | Street complete |
| 20 | Hand complete |

### Key modules

| File | Purpose |
|------|---------|
| `src/agent.py` | `PokerAgent` — combines embeddings, LLM/transformer, and policy network |
| `src/ml_modules.py` | `PolicyModel`, `Cards`, `SelfPositionEmbedder` |
| `src/sequence_modules.py` | `PokerSequenceEmbedder`, `PokerSequenceTransformer`, street/table/action/pot encoders |
| `src/simulation.py` | `simulate_hand()` — step-by-step hand simulation |
| `src/utils.py` | `PokerActionValidator` — legal action mask, next-to-act logic, `Player`, `Board` |
| `src/hand_strength.py` | `determine_winner()`, `hand_strength()` — 7-card evaluator |
| `src/llm_modules.py` | `load_model()` — loads Qwen3 from `./models/` |
| `src/ml_ops_utils.py` | `print_gpu_memory()` utility |

### Training loop structure (from `test_aa_vs_27.py`)

```
for step in range(STEPS):
  for _ in range(ROLLOUTS):
    build_hand()          # deal fixed hands, init tensors
    simulate_hand()       # agents play through the hand
    compute rewards       # delta from starting stack
    for each player:
      re-run agent forward on decisions made
      compute loss = -(log_prob * reward).mean() - entropy * ent
      backward + optimizer.step()
```

Note: the gradient update re-runs the agent forward pass on the decision history rather than caching outputs during simulation. The action taken is extracted from the `action_idxs` tensor for each decision point.

## Common Tasks

- **Run the learning test**: `python test_aa_vs_27.py`
- **Run a notebook in experiments/**: `jupyter notebook experiments/<name>.ipynb`
- **Add a new training experiment**: copy `test_aa_vs_27.py` and modify the hand deal logic; the `build_agent()` and `build_hand()` functions are the key abstractions to reuse
- **Change the LLM**: edit `llm_modules.py:load_model()` model path, or pass `sequence_transformer` instead of `llm` to `PokerAgent` to skip the LLM entirely (transformer-only mode, used in the test script)
