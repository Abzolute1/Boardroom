from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .encoders import BOARD_CHANNELS, CLOCK_FEATURES, METADATA_FEATURES, PLY_FEATURES, PROMOTION_PAD, SQUARE_PAD


class BoardEncoder(nn.Module):
    def __init__(self, in_channels: int, cnn_channels: int, embedding_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, cnn_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(cnn_channels, cnn_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout2d(dropout),
            nn.Flatten(),
            nn.Linear(cnn_channels * 8 * 8, embedding_dim),
            nn.ReLU(),
        )

    def forward(self, boards: torch.Tensor) -> torch.Tensor:
        return self.net(boards)


class EloEstimatorNet(nn.Module):
    def __init__(self, config: dict[str, Any]):
        super().__init__()
        model_cfg = config.get("model", config)
        board_channels = int(model_cfg.get("board_channels", BOARD_CHANNELS))
        cnn_channels = int(model_cfg.get("cnn_channels", 32))
        embedding_dim = int(model_cfg.get("embedding_dim", 64))
        hidden_dim = int(model_cfg.get("hidden_dim", 128))
        num_layers = int(model_cfg.get("num_layers", 1))
        dropout = float(model_cfg.get("dropout", 0.1))
        metadata_dim = int(model_cfg.get("metadata_dim", METADATA_FEATURES))
        self.sequence_model_name = str(model_cfg.get("sequence_model", "lstm")).lower()
        self.auxiliary_heads = bool(model_cfg.get("auxiliary_heads", False))
        self.per_move_rating_head_enabled = bool(model_cfg.get("per_move_rating_head", self.auxiliary_heads))
        self.rating_band_head_enabled = bool(model_cfg.get("rating_band_head", self.auxiliary_heads))
        self.move_policy_head_enabled = bool(model_cfg.get("move_policy_head", False))

        self.board_encoder = BoardEncoder(board_channels, cnn_channels, embedding_dim, dropout)
        square_dim = max(8, embedding_dim // 4)
        promo_dim = max(4, embedding_dim // 8)
        self.from_embedding = nn.Embedding(SQUARE_PAD + 1, square_dim, padding_idx=SQUARE_PAD)
        self.to_embedding = nn.Embedding(SQUARE_PAD + 1, square_dim, padding_idx=SQUARE_PAD)
        self.promotion_embedding = nn.Embedding(PROMOTION_PAD + 1, promo_dim, padding_idx=PROMOTION_PAD)
        self.move_encoder = nn.Sequential(
            nn.Linear(square_dim * 2 + promo_dim, embedding_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.clock_encoder = nn.Sequential(nn.Linear(CLOCK_FEATURES, embedding_dim), nn.ReLU(), nn.Dropout(dropout))
        self.ply_encoder = nn.Sequential(nn.Linear(PLY_FEATURES, embedding_dim), nn.ReLU(), nn.Dropout(dropout))
        self.token_project = nn.Sequential(nn.Linear(embedding_dim * 4, hidden_dim), nn.ReLU(), nn.Dropout(dropout))

        if self.sequence_model_name == "transformer":
            heads = int(model_cfg.get("transformer_heads", 4))
            layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=heads,
                dim_feedforward=hidden_dim * 4,
                dropout=dropout,
                batch_first=True,
                activation="gelu",
            )
            self.sequence_encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
            sequence_out_dim = hidden_dim
        elif self.sequence_model_name == "gru":
            self.sequence_encoder = nn.GRU(
                hidden_dim,
                hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            sequence_out_dim = hidden_dim * 2
        else:
            self.sequence_encoder = nn.LSTM(
                hidden_dim,
                hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                bidirectional=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            sequence_out_dim = hidden_dim * 2

        self.attention = nn.Linear(sequence_out_dim, 1)
        self.metadata_encoder = nn.Sequential(nn.Linear(metadata_dim, embedding_dim), nn.ReLU(), nn.Dropout(dropout))
        self.head = nn.Sequential(
            nn.Linear(sequence_out_dim + embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        if self.per_move_rating_head_enabled:
            self.per_move_rating_head = nn.Sequential(
                nn.Linear(sequence_out_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
            )
        if self.rating_band_head_enabled:
            # Five ordered thresholds: >=1000, >=1400, >=1800, >=2200, >=2600.
            self.rating_band_head = nn.Sequential(
                nn.Linear(sequence_out_dim + embedding_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 5),
            )
        if self.move_policy_head_enabled:
            self.policy_from_head = nn.Linear(sequence_out_dim, SQUARE_PAD + 1)
            self.policy_to_head = nn.Linear(sequence_out_dim, SQUARE_PAD + 1)
            self.policy_promotion_head = nn.Linear(sequence_out_dim, PROMOTION_PAD + 1)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor | dict[str, torch.Tensor]:
        boards = batch["boards"].float()
        bsz, steps, channels, height, width = boards.shape
        flat_boards = boards.reshape(bsz * steps, channels, height, width)
        board_emb = self.board_encoder(flat_boards).reshape(bsz, steps, -1)

        from_emb = self.from_embedding(batch["from_squares"].long())
        to_emb = self.to_embedding(batch["to_squares"].long())
        promo_emb = self.promotion_embedding(batch["promotions"].long())
        move_emb = self.move_encoder(torch.cat([from_emb, to_emb, promo_emb], dim=-1))
        clock_emb = self.clock_encoder(batch["clock_features"].float())
        ply_emb = self.ply_encoder(batch["ply_features"].float())
        tokens = self.token_project(torch.cat([board_emb, move_emb, clock_emb, ply_emb], dim=-1))
        mask = batch["sequence_mask"].float()

        if self.sequence_model_name == "transformer":
            encoded = self.sequence_encoder(tokens, src_key_padding_mask=mask <= 0)
        else:
            encoded, _ = self.sequence_encoder(tokens)

        attn_logits = self.attention(encoded).squeeze(-1)
        attn_logits = attn_logits.masked_fill(mask <= 0, torch.finfo(attn_logits.dtype).min)
        attn_weights = torch.softmax(attn_logits, dim=-1)
        attn_weights = torch.where(torch.isfinite(attn_weights), attn_weights, torch.zeros_like(attn_weights))
        pooled = torch.sum(encoded * attn_weights.unsqueeze(-1), dim=1)
        metadata = self.metadata_encoder(batch["metadata_features"].float())
        final_features = torch.cat([pooled, metadata], dim=-1)
        rating = self.head(final_features).squeeze(-1)
        if not (self.per_move_rating_head_enabled or self.rating_band_head_enabled or self.move_policy_head_enabled):
            return rating

        outputs: dict[str, torch.Tensor] = {"rating": rating}
        if self.per_move_rating_head_enabled:
            outputs["move_ratings"] = self.per_move_rating_head(encoded).squeeze(-1)
        if self.rating_band_head_enabled:
            outputs["rating_band_logits"] = self.rating_band_head(final_features)
        if self.move_policy_head_enabled:
            outputs["policy_from_logits"] = self.policy_from_head(encoded)
            outputs["policy_to_logits"] = self.policy_to_head(encoded)
            outputs["policy_promotion_logits"] = self.policy_promotion_head(encoded)
        return outputs


def primary_rating_output(output: torch.Tensor | dict[str, torch.Tensor]) -> torch.Tensor:
    if isinstance(output, dict):
        return output["rating"]
    return output
