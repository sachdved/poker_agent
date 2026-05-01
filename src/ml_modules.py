import torch
import numpy
import typing

class Cards(torch.nn.Module):
    """
    Encodes the cards in a 52 card deck, including a mask card, to represent the hidden cards.
    """
    def __init__(
        self,
        number_of_ranks : int = 14,
        number_of_suits : int = 5,
        embedding_dim : int = 1024,
        device : str = 'cpu'
    ):
        super().__init__()
        self.device = device
        self.rank_embedder = torch.nn.Embedding(number_of_ranks, embedding_dim)
        self.suit_embedder = torch.nn.Embedding(number_of_suits, embedding_dim)
        self.to(self.device)

    def forward(
        self,
        rank_idxs,
        suit_idxs
    ):
        return torch.cat(
            [self.rank_embedder(rank_idxs), self.suit_embedder(suit_idxs)],
            dim = -1
        )

class SelfPositionEmbedder(torch.nn.Module):
    """
    Encodes the position of self in each scenario.
    """
    def __init__(
        self,
        number_of_positions : int,
        embedding_dim : int = 2048,
        device : str = "cpu"
    ):
        super().__init__()
        self.device = device
        self.number_of_positions = number_of_positions
        self.position_embedder = torch.nn.Embedding(number_of_positions, embedding_dim)
        self.to(self.device)

    def forward(
        self,
        position_idx
    ):
        position_idx = position_idx.long()
        return self.position_embedder(position_idx)


class PolicyModel(torch.nn.Module):
    """
    Two-headed policy model.

    Head 1 (action type): 4 logits for fold / check / call / bet.
        These are masked based on legal actions, then softmax'd to sample.
    Head 2 (bet sizing): single sigmoid output in [0, 1] representing
        fraction of remaining stack to bet (0 = min bet, 1 = all-in).
        Only used when head 1 selects 'bet'.

    This avoids the old problem where 12 discrete bet-size actions
    outnumbered fold/check/call in the softmax.
    """
    # Action type indices (head 1)
    ACTION_FOLD = 0
    ACTION_CHECK = 1
    ACTION_CALL = 2
    ACTION_BET = 3
    NUM_ACTION_TYPES = 4

    def __init__(
        self,
        num_players : int,
        self_position_embedder : torch.nn.Module,
        active_players_hidden_dims : typing.List[int],
        stack_size_hidden_dims : typing.List[int],
        card_embeddings_hidden_dims : typing.List[int],
        action_type_hidden_dims : typing.List[int],
        bet_size_hidden_dims : typing.List[int],
        value_output_hidden_dims : typing.List[int],
        card_embedding_dim : int = 2048,
        feature_dim : int = 2048,
        dropout_rate : float = 0.1,
        card_aggregation : str = "deepset",
        device : str = "cpu"
    ):
        super(PolicyModel, self).__init__()

        self.self_position_embedder = self_position_embedder
        self.num_players = num_players
        self.card_embedding_dim = card_embedding_dim
        self.feature_dim = feature_dim
        self.card_aggregation = card_aggregation
        self.device = device

        # ---- Input branches (each projects to feature_dim) ----

        active_players_layers = []
        prev_dim = num_players
        for hidden_dim in active_players_hidden_dims:
            active_players_layers.append(torch.nn.Linear(prev_dim, hidden_dim))
            active_players_layers.append(torch.nn.ReLU())
            active_players_layers.append(torch.nn.Dropout(dropout_rate))
            prev_dim = hidden_dim
        active_players_layers.append(torch.nn.Linear(prev_dim, feature_dim))
        self.active_players_net = torch.nn.Sequential(*active_players_layers).to(self.device)

        stack_size_layers = []
        prev_dim = num_players
        for hidden_dim in stack_size_hidden_dims:
            stack_size_layers.append(torch.nn.Linear(prev_dim, hidden_dim))
            stack_size_layers.append(torch.nn.ReLU())
            stack_size_layers.append(torch.nn.Dropout(dropout_rate))
            prev_dim = hidden_dim
        stack_size_layers.append(torch.nn.Linear(prev_dim, feature_dim))
        self.stack_size_net = torch.nn.Sequential(*stack_size_layers).to(self.device)

        if card_aggregation == "deepset":
            card_phi_layers = []
            prev_dim = card_embedding_dim
            for hidden_dim in card_embeddings_hidden_dims:
                card_phi_layers.append(torch.nn.Linear(prev_dim, hidden_dim))
                card_phi_layers.append(torch.nn.ReLU())
                card_phi_layers.append(torch.nn.Dropout(dropout_rate))
                prev_dim = hidden_dim
            card_phi_layers.append(torch.nn.Linear(prev_dim, feature_dim))
            self.card_phi_net = torch.nn.Sequential(*card_phi_layers).to(self.device)

            card_rho_layers = []
            prev_dim = feature_dim
            for hidden_dim in card_embeddings_hidden_dims:
                card_rho_layers.append(torch.nn.Linear(prev_dim, hidden_dim))
                card_rho_layers.append(torch.nn.ReLU())
                card_rho_layers.append(torch.nn.Dropout(dropout_rate))
                prev_dim = hidden_dim
            card_rho_layers.append(torch.nn.Linear(prev_dim, feature_dim))
            self.card_rho_net = torch.nn.Sequential(*card_rho_layers).to(self.device)
        else:
            card_sum_layers = []
            prev_dim = card_embedding_dim
            for hidden_dim in card_embeddings_hidden_dims:
                card_sum_layers.append(torch.nn.Linear(prev_dim, hidden_dim))
                card_sum_layers.append(torch.nn.ReLU())
                card_sum_layers.append(torch.nn.Dropout(dropout_rate))
                prev_dim = hidden_dim
            card_sum_layers.append(torch.nn.Linear(prev_dim, feature_dim))
            self.card_sum_net = torch.nn.Sequential(*card_sum_layers).to(self.device)

        # LayerNorm each branch
        self.active_players_norm = torch.nn.LayerNorm(feature_dim).to(self.device)
        self.stack_size_norm = torch.nn.LayerNorm(feature_dim).to(self.device)
        self.card_norm = torch.nn.LayerNorm(feature_dim).to(self.device)
        self.llm_state_norm = torch.nn.LayerNorm(feature_dim).to(self.device)
        self.self_position_norm = torch.nn.LayerNorm(feature_dim).to(self.device)

        combined_dim = 5 * feature_dim

        # ---- Head 1: action type (fold / check / call / bet) ----
        action_type_layers = []
        prev_dim = combined_dim
        for hidden_dim in action_type_hidden_dims:
            action_type_layers.append(torch.nn.Linear(prev_dim, hidden_dim))
            action_type_layers.append(torch.nn.ReLU())
            action_type_layers.append(torch.nn.Dropout(dropout_rate))
            prev_dim = hidden_dim
        action_type_layers.append(torch.nn.Linear(prev_dim, self.NUM_ACTION_TYPES))
        self.action_type_net = torch.nn.Sequential(*action_type_layers).to(self.device)

        # ---- Head 2: bet sizing (sigmoid → [0, 1] fraction of stack) ----
        bet_size_layers = []
        prev_dim = combined_dim
        for hidden_dim in bet_size_hidden_dims:
            bet_size_layers.append(torch.nn.Linear(prev_dim, hidden_dim))
            bet_size_layers.append(torch.nn.ReLU())
            bet_size_layers.append(torch.nn.Dropout(dropout_rate))
            prev_dim = hidden_dim
        bet_size_layers.append(torch.nn.Linear(prev_dim, 1))
        self.bet_size_net = torch.nn.Sequential(*bet_size_layers).to(self.device)

        # ---- Value head ----
        value_layers = []
        prev_dim = combined_dim
        for hidden_dim in value_output_hidden_dims:
            value_layers.append(torch.nn.Linear(prev_dim, hidden_dim))
            value_layers.append(torch.nn.ReLU())
            value_layers.append(torch.nn.Dropout(dropout_rate))
            prev_dim = hidden_dim
        value_layers.append(torch.nn.Linear(prev_dim, 1))
        self.value_output_net = torch.nn.Sequential(*value_layers).to(self.device)

    def forward(
        self,
        self_position : torch.Tensor,
        active_players : torch.Tensor,
        stack_sizes : torch.Tensor,
        card_embeddings : torch.Tensor,
        llm_state_embedding : torch.Tensor,
        card_mask : torch.Tensor = None,
    ):
        """
        Returns:
            action_type_logits: (batch, 4) raw logits for fold/check/call/bet
            bet_size_frac: (batch, 1) sigmoid output in [0, 1]
            value_pred: (batch, 1)
        """
        self_position_embed = self.self_position_embedder(self_position)
        active_emb = self.active_players_net(active_players)
        stack_emb = self.stack_size_net(stack_sizes)

        if self.card_aggregation == "deepset":
            batch_size, num_cards, card_dim = card_embeddings.shape
            cards_flat = card_embeddings.view(batch_size * num_cards, card_dim)
            phi_out = self.card_phi_net(cards_flat)
            phi_out = phi_out.view(batch_size, num_cards, self.feature_dim)
            if card_mask is not None:
                phi_out = phi_out * card_mask.unsqueeze(-1).float().to(phi_out.device)
                num_real = card_mask.sum(dim=1, keepdim=True).clamp(min=1).float().to(phi_out.device)
                aggregated = phi_out.sum(dim=1) / num_real
            else:
                aggregated = phi_out.sum(dim=1)
            card_emb = self.card_rho_net(aggregated)
        else:
            if card_mask is not None:
                card_embeddings = card_embeddings * card_mask.unsqueeze(-1).float().to(card_embeddings.device)
                num_real = card_mask.sum(dim=1, keepdim=True).clamp(min=1).float().to(card_embeddings.device)
                summed_cards = card_embeddings.sum(dim=1) / num_real
            else:
                summed_cards = card_embeddings.sum(dim=1)
            card_emb = self.card_sum_net(summed_cards)

        combined = torch.cat([
            self.self_position_norm(self_position_embed),
            self.active_players_norm(active_emb),
            self.stack_size_norm(stack_emb),
            self.card_norm(card_emb),
            self.llm_state_norm(llm_state_embedding),
        ], dim=1)

        action_type_logits = self.action_type_net(combined)
        bet_size_frac = torch.sigmoid(self.bet_size_net(combined))
        value_pred = self.value_output_net(combined)

        return action_type_logits, bet_size_frac, value_pred
