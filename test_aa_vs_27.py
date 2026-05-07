"""
Test: does the agent learn correct strategy in AA vs 27o heads-up?

Player 0 always gets AA, Player 1 always gets 27o.
Expected: P0 (AA) should bet/raise aggressively -> positive avg reward
          P1 (27o) should fold -> reward near 0 (just loses blinds)
"""
import sys, os, gc
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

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

# Card values 0-51: rank = val % 13 [0=2 .. 12=A], suit = val // 13
AA = [12, 25]    # A spades, A hearts
TWO7 = [0, 18]   # 2 spades, 7 hearts

def make_deck(hand0, hand1):
    rest = [c for c in range(52) if c not in hand0 and c not in hand1]
    return torch.cat([
        torch.tensor(hand0 + hand1, dtype=torch.long),
        torch.tensor(rest, dtype=torch.long)[torch.randperm(48)],
    ]).unsqueeze(0)

def build_agent(NP, ED, MS, dev):
    sp = SelfPositionEmbedder(number_of_positions=NP, device=dev)
    return PokerAgent(
        Cards(device=dev),
        StreetPositionalEncoding(num_streets=4, embedding_dim=ED, max_seq_len=MS, device=dev),
        TablePositionalEncoding(num_players=NP, embedding_dim=ED, max_seq_len=MS, device=dev),
        ActionEncoding(embedding_dim=ED, max_seq_len=MS, device=dev),
        PotSizeSequenceEmbedder(max_seq_len=MS, pad_value=-1, device=dev),
        PokerSequenceEmbedder(
            street_input_dimension=ED, table_position_input_dimension=ED,
            action_input_dimension=ED,
            latent_dimensions=[ED, ED*2, ED*4, ED*8, ED*16],
            device=dev,
        ),
        policy_model=PolicyModel(
            num_players=NP, self_position_embedder=sp,
            active_players_hidden_dims=[512, 1024],
            stack_size_hidden_dims=[512, 1024],
            card_embeddings_hidden_dims=[1024, 1024],
            final_output_hidden_dims=[512, 256],
            value_output_hidden_dims=[512, 256],
            dropout_rate=0, device=dev,
        ),
        sequence_transformer=PokerSequenceTransformer(
            input_dim=2048, hidden_dim=384, nhead=4, num_layers=3,
            dim_feedforward=1024, max_seq_len=MS,
            dropout=0.05, device=dev,
        ),
        device=dev,
    )

def build_hand(B, NP, sb, bb, stk, deck, MS, dev):
    si = (torch.zeros((B, MS)) + 6).long()
    ti = (torch.zeros((B, MS)) + NP).long()
    ai = (torch.zeros((B, MS)) + 21).long()
    pq = torch.zeros((B, MS)) - 1
    si[:, :2] = 0
    ti[:, 0], ti[:, 1] = 0, 1
    ai[:, 0], ai[:, 1] = 0, 1
    pq[:, 0] = sb
    pq[:, 1] = sb + bb
    ac = torch.ones((B, NP))
    sk = torch.tensor([stk-sb, stk-bb], dtype=torch.float, device=dev).tile(B, 1)
    pc = []
    for i in range(NP):
        c = torch.zeros((B, 2, 7), dtype=torch.long, device=dev)
        idx = deck[0, i*2:i*2+2]
        c[:, 0, :2] = idx % 13
        c[:, 1, :2] = idx // 13
        c[:, 0, 2:], c[:, 1, 2:] = 13, 4
        pc.append(c)
    tbl = {i: [None, pc[i], torch.full((B,), i, device=dev)] for i in range(NP)}
    return si, ti, ai, pq, ac, sk, tbl

def eval_p1_action_probs(agents, dev, NP, MS, sb, bb, stk, val):
    """
    Run a single hand with P1=27o, freeze agents, and track P1's action
    probabilities at every decision point.
    """
    with torch.no_grad():
        eval_deck = make_deck(AA, TWO7)
        s, tp, a, pq, ac, sk, tbl = build_hand(8, NP, sb, bb, stk, eval_deck, MS, dev)
        ss, stp, sa, sp, sact, ssk, stbl = simulate_hand(
            NP, s, tp, a, pq, ac, sk,
            {i: [agents[i], tbl[i][1], tbl[i][2]] for i in range(NP)},
            val, eval_deck,
        )
        # Get P1's decision points
        who = val.get_next_to_act(ss, stp, sa, sact)
        p1_decisions = torch.where(who == 1)[0]
        out = agents[1](
            stbl[1][2][p1_decisions], stbl[1][1][p1_decisions],
            ss[p1_decisions], stp[p1_decisions], sa[p1_decisions], sp[p1_decisions],
            sact[p1_decisions], ssk[p1_decisions].float(),
        )
        probs = torch.nn.functional.softmax(out['probits'], dim=-1)
        # Action indices: fold=2, check=3, call=4, bet_sizes=5-16
        fold_probs = probs[:, 2].mean().item()
        check_probs = probs[:, 3].mean().item()
        call_probs = probs[:, 4].mean().item()
        bet_probs = probs[:, 5:17].sum(dim=1).mean().item()
        return f"p1_fold={fold_probs:.3f} p1_check={check_probs:.3f} p1_call={call_probs:.3f} p1_bet={bet_probs:.3f}"

def main():
    dev = "cpu"
    NP, ED, MS = 2, 128, 128
    B, sb, bb, stk = 128, 1, 2, 400
    STEPS, ROLLOUTS = 30, 50
    ENTROPY = 0.01

    agents = [build_agent(NP, ED, MS, dev) for _ in range(NP)]
    opts = [torch.optim.AdamW(a.parameters(), lr=5e-4, weight_decay=1e-2) for a in agents]
    params = sum(p.numel() for p in agents[0].parameters())
    print(f"Agent params: {params:,} | Device: {dev}")
    print(f"Scenario: P0=AA vs P1=27o | Steps={STEPS}, Rollouts={ROLLOUTS}")
    print("-" * 60)

    val = PokerActionValidator(NP, sb, bb, stk)

    # Print initial action probabilities
    print(f"INIT | {eval_p1_action_probs(agents, dev, NP, MS, sb, bb, stk, val)}")

    for step in range(STEPS):
        step_rewards = {i: [] for i in range(NP)}
        step_data = []

        for _ in range(ROLLOUTS):
            deck = make_deck(AA, TWO7)
            inp = build_hand(B, NP, sb, bb, stk, deck, MS, dev)
            s, tp, a, pq, ac, sk, tbl = inp

            with torch.no_grad():
                ss, stp, sa, sp, sact, ssk, stbl = simulate_hand(
                    NP, s, tp, a, pq, ac, sk,
                    {i: [agents[i], tbl[i][1], tbl[i][2]] for i in range(NP)},
                    val, deck,
                )

            final_stacks = ssk[-1]
            final_active = sact[-1]
            hand_table = {i: [None, stbl[i][1], stbl[i][2][-1]] for i in range(NP)}
            rew_tensor = determine_winner(
                active_players=final_active,
                pot_size_sequence=sp[-1],
                stack_sizes=final_stacks,
                table=hand_table,
                starting_stack_size=stk,
            )
            rew = {i: rew_tensor[i].item() for i in range(NP)}
            for i in range(NP):
                step_rewards[i].append(rew[i])

            who = val.get_next_to_act(ss, stp, sa, sact)
            for pid in range(NP):
                dec = torch.where(who == pid)[0]
                if dec.numel() == 0:
                    continue

                out = agents[pid](
                    stbl[pid][2][dec], stbl[pid][1][dec],
                    ss[dec], stp[dec], sa[dec], sp[dec],
                    sact[dec], ssk[dec].float(),
                )

                taken = torch.zeros_like(dec, dtype=torch.long)
                for j, di in enumerate(dec):
                    row = sa[di + 1]
                    for ci in range(sa.shape[1]):
                        if row[ci] != 21:
                            taken[j] = row[ci]
                            break

                lp = torch.nn.functional.log_softmax(out['probits'], dim=-1)
                lpt = lp[torch.arange(lp.shape[0]), taken]
                step_data.append((pid, lpt, rew[pid], out))

        # GRPO: normalize rewards across rollouts within this step
        for pid in range(NP):
            r_arr = np.array(step_rewards[pid])
            r_mean = r_arr.mean()
            r_std = max(r_arr.std(), 1e-6)

            all_lpts = []
            all_advs = []
            all_ents = []
            for p, lpt, r, out in step_data:
                if p != pid:
                    continue
                adv = (r - r_mean) / r_std
                all_lpts.append(lpt)
                all_advs.append(torch.full_like(lpt, adv))
                all_ents.append(-(lpt * lpt.exp()).mean().detach())

            cat_lpts = torch.cat(all_lpts)
            cat_advs = torch.cat(all_advs)
            cat_ents = torch.tensor(all_ents, device=dev)

            policy_loss = (cat_lpts * cat_advs).mean()
            entropy_bonus = cat_ents.mean()
            total_loss = -policy_loss - ENTROPY * entropy_bonus

            opts[pid].zero_grad()
            total_loss.backward()
            opts[pid].step()

        # Print results for this step
        r0, r1 = np.mean(step_rewards[0]), np.mean(step_rewards[1])
        w0 = sum(1 for w in step_rewards[0] if w > 0) / len(step_rewards[0])
        if (step + 1) % 5 == 0 or step == STEPS - 1:
            action_str = eval_p1_action_probs(agents, dev, NP, MS, sb, bb, stk, val)
            print(f"Step {step+1:2d}/{STEPS} | "
                  f"P0(AA) avg={r0:7.1f} win={w0:.0%} | "
                  f"P1(27o) avg={r1:7.1f} | {action_str}")
        else:
            print(f"Step {step+1:2d}/{STEPS} | "
                  f"P0(AA) avg={r0:7.1f} win={w0:.0%} | "
                  f"P1(27o) avg={r1:7.1f}")

if __name__ == "__main__":
    main()
