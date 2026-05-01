import torch
import typing
import numpy
import random
from agent import *
from llm_modules import *
from ml_modules import *
from ml_ops_utils import *
from sequence_modules import *
from utils import *
import gc


def _build_action_type_mask(legal_actions):
    """
    Convert the 21-action legal mask into a 4-action type mask:
        0 = fold, 1 = check, 2 = call, 3 = bet/raise
    """
    mask = torch.zeros(4, dtype=torch.bool, device=legal_actions.device)
    mask[0] = legal_actions[2]                            # fold
    mask[1] = legal_actions[3]                            # check
    mask[2] = legal_actions[4]                            # call
    mask[3] = legal_actions[5:17].any()                   # any bet/raise size
    return mask


def _bet_frac_to_chips(bet_frac, min_bet, stack_size):
    """
    Map a [0, 1] bet fraction to actual chip amount.
    0.0 → min_bet, 1.0 → all-in (stack_size).
    Returns integer chip amount, clamped to [min_bet, stack_size].
    """
    bet_frac = bet_frac.item() if isinstance(bet_frac, torch.Tensor) else bet_frac
    min_bet = min_bet.item() if isinstance(min_bet, torch.Tensor) else min_bet
    stack_size = stack_size.item() if isinstance(stack_size, torch.Tensor) else stack_size
    min_bet = min(min_bet, stack_size)
    chips = min_bet + bet_frac * (stack_size - min_bet)
    return max(min_bet, min(round(chips), stack_size))


def _chips_to_sequence_action(chips, min_bet, stack_size, has_min_bet_action):
    """
    Map chip amount back to the closest old-style action index (5-16)
    for recording in the action sequence.
    """
    if stack_size <= 0 or chips >= stack_size:
        return 16  # all-in

    if has_min_bet_action:
        spacing = 16 - 5 + 1
        base = 5
    else:
        spacing = 16 - 6 + 1
        base = 6

    min_bet = float(min_bet) if isinstance(min_bet, torch.Tensor) else min_bet
    stack_size = float(stack_size) if isinstance(stack_size, torch.Tensor) else stack_size
    min_bet = min(min_bet, stack_size)
    if stack_size <= min_bet:
        return 16

    mult = (stack_size / min_bet) ** (1 / (spacing - 1))
    sizes = [min(round(min_bet * (mult ** i)), stack_size) for i in range(spacing)]

    best_idx = 0
    best_dist = abs(sizes[0] - chips)
    for i, s in enumerate(sizes):
        d = abs(s - chips)
        if d < best_dist:
            best_dist = d
            best_idx = i
    return base + best_idx


def simulate_hand(
    num_players : int,
    street_idxs : torch.Tensor,
    table_position_idxs : torch.Tensor,
    action_idxs : torch.Tensor,
    pot_size_sequence : torch.Tensor,
    active_players : torch.Tensor,
    stack_size : torch.Tensor,
    table : typing.Dict,
    action_validator : PokerActionValidator,
    deck_order_shuffled : torch.Tensor,
    epsilon : float = 0.0,
):

    curr_street_index = 2
    curr_batch_index = 1
    END_OF_HAND_TOKEN_ACTIONS = 20
    END_OF_HAND_TOKEN_STREETS = 5
    END_OF_STREET_TOKEN_ACTIONS = 19
    END_OF_STREET_TOKEN_STREETS = 4

    end_of_hand_happened = False

    all_in_players = torch.zeros_like(active_players, dtype=torch.bool)
    max_steps = street_idxs.shape[1] - 2

    # Diagnostics: per-decision data
    decision_log = []

    while not end_of_hand_happened and curr_batch_index < max_steps:

        legal_actions = action_validator.get_legal_actions_mask(
            street_idxs, table_position_idxs, action_idxs, pot_size_sequence,
            active_players, player_stacks=stack_size, all_in_players=all_in_players
        )
        who_is_acting = action_validator.get_next_to_act(
            street_idxs, table_position_idxs, action_idxs, active_players,
            all_in_players=all_in_players
        )

        next_to_act = who_is_acting[[curr_batch_index-1]]
        legal_actions = legal_actions[curr_batch_index-1]

        # ---- Control flow actions (no model call) ----

        if legal_actions[-1] == True:
            end_of_hand_happened = True
            action_idxs[curr_batch_index:, curr_street_index] = END_OF_HAND_TOKEN_ACTIONS
            street_idxs[curr_batch_index:, curr_street_index] = END_OF_HAND_TOKEN_STREETS
            pot_size_sequence[curr_batch_index:, curr_street_index] = pot_size_sequence[curr_batch_index, curr_street_index - 1]
            table_position_idxs[curr_batch_index:, curr_street_index] = num_players

        elif legal_actions[-2] == True:
            action_idxs[curr_batch_index:, curr_street_index] = END_OF_STREET_TOKEN_ACTIONS
            street_idxs[curr_batch_index:, curr_street_index] = END_OF_STREET_TOKEN_STREETS
            pot_size_sequence[curr_batch_index:, curr_street_index] = pot_size_sequence[curr_batch_index, curr_street_index - 1]
            table_position_idxs[curr_batch_index:, curr_street_index] = num_players

            if street_idxs[curr_batch_index, curr_street_index - 1] == 1:
                current_street = "flop"
            elif street_idxs[curr_batch_index, curr_street_index - 1] == 2:
                current_street = "turn"
            elif street_idxs[curr_batch_index, curr_street_index - 1] == 3:
                current_street = "river"

            for key in table.keys():
                _, cards, _ = table[key]
                if current_street == "flop":
                    cards[curr_batch_index:, 0, 2:5] = deck_order_shuffled[0,(2*num_players):(2*num_players+3)]%13
                    cards[curr_batch_index:, 1, 2:5] = deck_order_shuffled[0,(2*num_players):(2*num_players+3)]//13
                    table[key][1] = cards
                elif current_street == "turn":
                    cards[curr_batch_index:, 0, 5] = deck_order_shuffled[0,(2*num_players+3)]%13
                    cards[curr_batch_index:, 1, 5] = deck_order_shuffled[0,(2*num_players+3)]//13
                    table[key][1] = cards
                elif current_street == "river":
                    cards[curr_batch_index:, 0, 6] = deck_order_shuffled[0,(2*num_players+4)]%13
                    cards[curr_batch_index:, 1, 6] = deck_order_shuffled[0,(2*num_players+4)]//13
                    table[key][1] = cards

            if (action_idxs[curr_batch_index]==16).any():
                action_idxs[curr_batch_index:, curr_street_index + 1] = END_OF_HAND_TOKEN_ACTIONS
                street_idxs[curr_batch_index:, curr_street_index + 1] = END_OF_HAND_TOKEN_STREETS
                pot_size_sequence[curr_batch_index:, curr_street_index + 1] = pot_size_sequence[curr_batch_index, curr_street_index - 1]
                table_position_idxs[curr_batch_index:, curr_street_index + 1] = num_players
                for key in table.keys():
                    _, cards, _ = table[key]
                    cards[curr_batch_index:, 0, 2:7] = deck_order_shuffled[0,(2*num_players):(2*num_players+5)]%13
                    cards[curr_batch_index:, 1, 2:7] = deck_order_shuffled[0,(2*num_players):(2*num_players+5)]//13
                    table[key][1] = cards
                end_of_hand_happened = True

        elif legal_actions[17] or legal_actions[18]:
            if street_idxs[curr_batch_index, curr_street_index - 1] < 4:
                current_street = street_idxs[curr_batch_index, curr_street_index - 1]
            else:
                current_street = street_idxs[curr_batch_index, curr_street_index - 2] + 1
            inactive_action = 17 if legal_actions[17] else 18
            street_idxs[curr_batch_index:, curr_street_index] = current_street
            table_position_idxs[curr_batch_index:, curr_street_index] = next_to_act.item()
            action_idxs[curr_batch_index:, curr_street_index] = inactive_action
            pot_size_sequence[curr_batch_index:, curr_street_index] = pot_size_sequence[curr_batch_index, curr_street_index - 1]

        # ---- Player decision (model call) ----
        else:
            player, cards, position = table[next_to_act.item()]
            cards = cards[[curr_batch_index]]
            position = position[[curr_batch_index]]

            agent_device = next(player.parameters()).device
            outputs = player(
                position, cards,
                street_idxs[[curr_batch_index]],
                table_position_idxs[[curr_batch_index]],
                action_idxs[[curr_batch_index]],
                pot_size_sequence[[curr_batch_index]],
                active_players.to(agent_device)[[curr_batch_index]],
                stack_size.to(agent_device)[[curr_batch_index]]
            )

            action_type_logits = outputs['action_type_logits']  # (1, 4)
            bet_size_frac = outputs['bet_size_frac']            # (1, 1)

            # Build 4-action type mask from the 21-action legal mask
            type_mask = _build_action_type_mask(legal_actions).to(agent_device)

            # Mask and sample action type
            masked_type_logits = action_type_logits.masked_fill(~type_mask.unsqueeze(0), float('-inf'))

            if torch.isinf(masked_type_logits).all():
                action_type = torch.tensor([PolicyModel.ACTION_FOLD])
                type_probs = torch.zeros(1, 4)
                type_probs[0, PolicyModel.ACTION_FOLD] = 1.0
            else:
                type_probs = torch.softmax(masked_type_logits, dim=-1)
                # Epsilon-greedy: with probability epsilon, pick a random legal action
                if epsilon > 0 and random.random() < epsilon:
                    legal_indices = torch.where(type_mask)[0]
                    action_type = legal_indices[torch.randint(len(legal_indices), (1,))]
                else:
                    action_type = torch.distributions.Categorical(type_probs).sample()

            decision_log.append({
                'player': next_to_act.item(),
                'action_type_logits': action_type_logits.detach().cpu().squeeze(),
                'type_probs': type_probs.detach().cpu().squeeze(),
                'type_mask': type_mask.detach().cpu(),
                'sampled_type': action_type.item(),
                'bet_size_frac': bet_size_frac.detach().cpu().item(),
            })

            # Determine current street
            if street_idxs[curr_batch_index, curr_street_index - 1] != 4:
                current_street = street_idxs[curr_batch_index, curr_street_index - 1]
            else:
                current_street = street_idxs[curr_batch_index, curr_street_index - 2] + 1

            pos_cpu = position.int().to('cpu')
            my_stack = stack_size[curr_batch_index, pos_cpu].squeeze()

            # ---- Execute sampled action ----

            if action_type.item() == PolicyModel.ACTION_FOLD:
                street_idxs[curr_batch_index:, curr_street_index] = current_street
                table_position_idxs[curr_batch_index:, curr_street_index] = pos_cpu
                action_idxs[curr_batch_index:, curr_street_index] = 2
                pot_size_sequence[curr_batch_index:, curr_street_index] = pot_size_sequence[curr_batch_index, curr_street_index - 1]
                active_players[curr_batch_index:, pos_cpu] = 0

            elif action_type.item() == PolicyModel.ACTION_CHECK:
                street_idxs[curr_batch_index:, curr_street_index] = current_street
                table_position_idxs[curr_batch_index:, curr_street_index] = pos_cpu
                action_idxs[curr_batch_index:, curr_street_index] = 3
                pot_size_sequence[curr_batch_index:, curr_street_index] = max(pot_size_sequence[curr_batch_index])

            elif action_type.item() == PolicyModel.ACTION_CALL:
                amount_to_call = min(
                    my_stack - min(stack_size[curr_batch_index]),
                    my_stack
                )
                street_idxs[curr_batch_index:, curr_street_index] = current_street
                table_position_idxs[curr_batch_index:, curr_street_index] = pos_cpu
                action_idxs[curr_batch_index:, curr_street_index] = 4
                pot_size_sequence[curr_batch_index:, curr_street_index] = (
                    pot_size_sequence[curr_batch_index, curr_street_index - 1] + amount_to_call
                )
                stack_size[curr_batch_index:, pos_cpu] -= amount_to_call
                if stack_size[curr_batch_index, pos_cpu] <= 0:
                    stack_size[curr_batch_index:, pos_cpu] = 0
                    action_idxs[curr_batch_index:, curr_street_index] = 16
                    all_in_players[curr_batch_index:, pos_cpu] = 1

            elif action_type.item() == PolicyModel.ACTION_BET:
                min_bet = get_min_bet_size_or_raise_size(
                    pot_size_sequence[[curr_batch_index]],
                    street_idxs[[curr_batch_index]],
                    action_idxs[[curr_batch_index]],
                    current_street
                )
                has_min_bet = legal_actions[5].item()
                bet_chips = _bet_frac_to_chips(bet_size_frac[0, 0], min_bet, my_stack)
                seq_action = _chips_to_sequence_action(bet_chips, min_bet, my_stack.item(), has_min_bet)

                street_idxs[curr_batch_index:, curr_street_index] = current_street
                table_position_idxs[curr_batch_index:, curr_street_index] = pos_cpu
                action_idxs[curr_batch_index:, curr_street_index] = seq_action
                pot_size_sequence[curr_batch_index:, curr_street_index] = (
                    pot_size_sequence[curr_batch_index, curr_street_index - 1] + bet_chips
                )
                stack_size[curr_batch_index:, pos_cpu] -= bet_chips
                if stack_size[curr_batch_index, pos_cpu] <= 0:
                    stack_size[curr_batch_index:, pos_cpu] = 0
                    action_idxs[curr_batch_index:, curr_street_index] = 16
                    all_in_players[curr_batch_index:, pos_cpu] = 1

            del outputs
            gc.collect()

        curr_street_index += 1
        curr_batch_index += 1

    if not end_of_hand_happened:
        action_idxs[curr_batch_index:, curr_street_index] = END_OF_HAND_TOKEN_ACTIONS
        street_idxs[curr_batch_index:, curr_street_index] = END_OF_HAND_TOKEN_STREETS
        pot_size_sequence[curr_batch_index:, curr_street_index] = pot_size_sequence[curr_batch_index, curr_street_index - 1]
        table_position_idxs[curr_batch_index:, curr_street_index] = num_players
        curr_batch_index += 1

    return (
        street_idxs[:curr_batch_index],
        table_position_idxs[:curr_batch_index],
        action_idxs[:curr_batch_index],
        pot_size_sequence[:curr_batch_index],
        active_players[:curr_batch_index],
        stack_size[:curr_batch_index],
        table,
        decision_log
    )
