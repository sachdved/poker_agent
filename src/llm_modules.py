import torch
import torch.nn as nn

class PokerTransformer(nn.Module):
    """
    Custom transformer encoder for processing poker game sequences.
    Replaces the pre-trained LLM with a fully trainable model.

    Takes sequence embeddings (street, position, action, pot combined)
    and produces contextual representations of the game state.
    """
    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 4,
        ff_dim: int = 1024,
        dropout: float = 0.1,
        device: str = "cpu",
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.device = device

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(hidden_dim),
        )

        self._init_weights()
        self.to(device)

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, inputs_embeds, attention_mask=None):
        if attention_mask is not None:
            src_key_padding_mask = ~attention_mask.bool()
        else:
            src_key_padding_mask = None

        output = self.encoder(
            inputs_embeds,
            src_key_padding_mask=src_key_padding_mask,
        )
        return output
