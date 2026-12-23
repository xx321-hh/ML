import math

import torch
from torch import nn

from ts_benchmark.baselines.srsnet.layers.HorizonConditionedSRS import (
    HorizonConditionedSRS,
)
from ts_benchmark.baselines.srsnet.layers.RevIN import RevIN


class SegmentForecastHead(nn.Module):
    """Use interval-specific output projections with a matched parameter budget.

    In linear mode, the sum of the segment projections has the same number of
    parameters as one ``nf -> pred_len`` SRSNet head. In MLP mode, the hidden
    trunk is shared and only the output projections are interval-specific, so
    the total head parameter count is also matched.
    """

    def __init__(
        self,
        nf,
        group_lengths,
        head_dropout=0,
        mode="linear",
        segment_head_mode="independent",
    ):
        super().__init__()
        if segment_head_mode not in {"independent", "shared"}:
            raise ValueError(
                "segment_head_mode must be 'independent' or 'shared'"
            )
        self.segment_head_mode = segment_head_mode
        self.group_lengths = list(group_lengths)
        self.flatten = nn.Flatten(start_dim=-2)
        if mode == "linear":
            hidden_size = nf
            self.trunk = None
        else:
            hidden_size = nf // 2
            self.trunk = nn.Sequential(nn.Linear(nf, hidden_size), nn.SiLU())

        output_lengths = (
            [max(self.group_lengths)]
            if segment_head_mode == "shared"
            else self.group_lengths
        )
        self.projections = nn.ModuleList(
            nn.Linear(hidden_size, output_length)
            for output_length in output_lengths
        )
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x, group, apply_dropout=True):
        features = self.flatten(x)
        if self.trunk is not None:
            features = self.trunk(features)
        projection_index = 0 if self.segment_head_mode == "shared" else group
        prediction = self.projections[projection_index](features)
        if self.segment_head_mode == "shared":
            prediction = prediction[..., : self.group_lengths[group]]
        return self.dropout(prediction) if apply_dropout else prediction


class HCSRSNetModel(nn.Module):
    """SRSNet with horizon-interval-conditioned patch selection."""

    def __init__(self, config):
        super().__init__()
        self.seq_len = config.seq_len
        self.pred_len = config.pred_len
        self.patch_len = config.patch_len
        self.stride = config.stride
        self.num_horizon_groups = int(
            getattr(config, "horizon_groups", 3)
        )
        if self.num_horizon_groups > self.pred_len:
            raise ValueError(
                "horizon_groups cannot exceed pred_len "
                f"({self.num_horizon_groups} > {self.pred_len})"
            )

        self.patch_num = (
            math.ceil((self.seq_len - self.patch_len) / self.stride) + 1
        )
        self.patch_embedding = HorizonConditionedSRS(
            d_model=config.d_model,
            patch_len=self.patch_len,
            stride=self.stride,
            seq_len=self.seq_len,
            dropout=config.dropout,
            hidden_size=config.hidden_size,
            num_horizon_groups=self.num_horizon_groups,
            alpha=config.alpha,
            pos=config.pos,
            cross_channel_selection=getattr(
                config, "cross_channel_selection", False
            ),
        )

        boundaries = [
            (group * self.pred_len) // self.num_horizon_groups
            for group in range(self.num_horizon_groups + 1)
        ]
        self.group_lengths = [
            boundaries[group + 1] - boundaries[group]
            for group in range(self.num_horizon_groups)
        ]

        self.head_nf = config.d_model * self.patch_num
        self.segment_head_mode = getattr(
            config, "segment_head_mode", "independent"
        )
        self.head = SegmentForecastHead(
            self.head_nf,
            self.group_lengths,
            head_dropout=config.dropout,
            mode=config.head_mode,
            segment_head_mode=self.segment_head_mode,
        )
        self.revin = RevIN(
            num_features=config.enc_in,
            affine=config.affine,
            subtract_last=config.subtract_last,
        )

    def forward(self, x_enc):
        x_enc = self.revin(x_enc, "norm").permute(0, 2, 1)
        embeddings = self.patch_embedding(x_enc)
        prediction_norm = self._predict_normalized(embeddings)
        return self.revin(prediction_norm, "denorm")

    def forward_with_details(self, x_enc):
        """Return forecast and selector scores for training diagnostics/losses."""
        x_normalized = self.revin(x_enc, "norm")
        embeddings, details = self.patch_embedding(
            x_normalized.permute(0, 2, 1), return_details=True
        )
        prediction_norm = self._predict_normalized(embeddings)
        return self.revin(prediction_norm, "denorm"), details

    def _predict_normalized(self, embeddings, apply_dropout=True):
        segment_predictions = []
        for group, group_length in enumerate(self.group_lengths):
            group_embedding = embeddings[:, :, group].permute(0, 1, 3, 2)
            group_prediction = self.head(
                group_embedding, group, apply_dropout=apply_dropout
            )
            segment_predictions.append(group_prediction[..., :group_length])

        return torch.cat(segment_predictions, dim=-1).transpose(1, 2)

    def _normalize_target_with_current_stats(self, target):
        center = self.revin.last if self.revin.subtract_last else self.revin.mean
        normalized = (target - center) / self.revin.stdev
        if self.revin.affine:
            normalized = (
                normalized * self.revin.affine_weight + self.revin.affine_bias
            )
        return normalized

    def _counterfactual_rank_loss(
        self,
        x_channel_first,
        target,
        details,
        group,
        num_samples,
        rank_margin,
        utility_deadzone,
    ):
        scores = details["scores"]  # [B, C, K, G, n], retains selector graph
        batch, channels, candidate_count, _, patch_num = scores.shape
        if candidate_count <= 1 or num_samples < 1:
            return scores.sum() * 0.0

        num_samples = min(int(num_samples), candidate_count - 1)
        slots = torch.randint(
            patch_num, (batch, channels), device=scores.device
        )
        group_scores = scores[:, :, :, group, :]
        slot_scores = torch.gather(
            group_scores,
            dim=-1,
            index=slots[:, :, None, None].expand(
                -1, -1, candidate_count, 1
            ),
        ).squeeze(-1)

        selected_indices = details["selected_indices"][:, :, group, :]
        selected_index = torch.gather(
            selected_indices, dim=-1, index=slots.unsqueeze(-1)
        ).squeeze(-1)

        # Probe high-scoring alternatives, excluding the current hard choice.
        alternative_ranking = slot_scores.detach().clone()
        alternative_ranking.scatter_(
            dim=-1,
            index=selected_index.unsqueeze(-1),
            value=float("-inf"),
        )
        alternative_indices = torch.topk(
            alternative_ranking, k=num_samples, dim=-1
        ).indices
        alternative_scores = torch.gather(
            slot_scores, dim=-1, index=alternative_indices
        )
        selected_score = torch.gather(
            slot_scores, dim=-1, index=selected_index.unsqueeze(-1)
        ).squeeze(-1)

        candidates = details["candidates"]
        candidates_expanded = candidates.unsqueeze(2).expand(
            -1, -1, num_samples, -1, -1
        )
        alternative_patches = torch.gather(
            candidates_expanded,
            dim=3,
            index=alternative_indices.unsqueeze(-1)
            .unsqueeze(-1)
            .expand(-1, -1, -1, 1, self.patch_len),
        ).squeeze(3)

        selected_group = details["selected_raw"][:, :, group, :]
        counterfactual_selected = (
            selected_group.unsqueeze(2)
            .expand(-1, -1, num_samples, -1, -1)
            .clone()
        )
        replacement_index = (
            slots.unsqueeze(-1)
            .unsqueeze(-1)
            .unsqueeze(-1)
            .expand(-1, -1, num_samples, 1, self.patch_len)
        )
        counterfactual_selected.scatter_(
            dim=3,
            index=replacement_index,
            src=alternative_patches.unsqueeze(3),
        )

        # Counterfactual probes are deterministic and do not backpropagate
        # through the forecaster. Their detached utility labels supervise scores.
        group_start = (group * self.pred_len) // self.num_horizon_groups
        group_end = ((group + 1) * self.pred_len) // self.num_horizon_groups
        target_future = target[:, -self.pred_len :, :]
        target_normalized = self._normalize_target_with_current_stats(
            target_future
        )
        target_group = target_normalized[:, group_start:group_end, :].permute(
            0, 2, 1
        )
        queries = details["queries"][:, :, group, :]

        with torch.no_grad():
            base_embedding = self.patch_embedding.embed_selected_group(
                x_channel_first.detach(),
                selected_group.detach(),
                queries.detach(),
                group,
                apply_dropout=False,
            )
            base_prediction = self.head(
                base_embedding.permute(0, 1, 3, 2),
                group,
                apply_dropout=False,
            )
            base_loss = (
                (base_prediction - target_group).square().mean(dim=-1)
            )

            repeated_x = (
                x_channel_first.detach()
                .unsqueeze(1)
                .expand(-1, num_samples, -1, -1)
                .reshape(batch * num_samples, channels, -1)
            )
            repeated_selected = (
                counterfactual_selected.detach()
                .permute(0, 2, 1, 3, 4)
                .reshape(
                    batch * num_samples,
                    channels,
                    patch_num,
                    self.patch_len,
                )
            )
            repeated_queries = (
                queries.detach()
                .unsqueeze(1)
                .expand(-1, num_samples, -1, -1)
                .reshape(batch * num_samples, channels, -1)
            )
            alternative_embedding = self.patch_embedding.embed_selected_group(
                repeated_x,
                repeated_selected,
                repeated_queries,
                group,
                apply_dropout=False,
            )
            alternative_prediction = self.head(
                alternative_embedding.permute(0, 1, 3, 2),
                group,
                apply_dropout=False,
            )
            alternative_prediction = alternative_prediction.reshape(
                batch, num_samples, channels, -1
            )
            alternative_loss = (
                alternative_prediction
                - target_group.unsqueeze(1)
            ).square().mean(dim=-1).permute(0, 2, 1)
            utility = base_loss.unsqueeze(-1) - alternative_loss

        score_difference = alternative_scores - selected_score.unsqueeze(-1)
        better = utility > utility_deadzone
        worse = utility < -utility_deadzone
        pair_loss = torch.where(
            better,
            torch.nn.functional.softplus(
                rank_margin - score_difference
            ),
            torch.where(
                worse,
                torch.nn.functional.softplus(
                    rank_margin + score_difference
                ),
                torch.zeros_like(score_difference),
            ),
        )
        valid = better | worse
        return (pair_loss * valid).sum() / valid.sum().clamp_min(1)

    def forward_with_counterfactual_loss(
        self,
        x_enc,
        target,
        group,
        num_samples=2,
        rank_margin=0.1,
        utility_deadzone=1e-5,
    ):
        """Training-only utility probes; target is never used for selection."""
        x_normalized = self.revin(x_enc, "norm")
        x_channel_first = x_normalized.permute(0, 2, 1)
        embeddings, details = self.patch_embedding(
            x_channel_first, return_details=True
        )
        prediction_normalized = self._predict_normalized(embeddings)
        prediction = self.revin(prediction_normalized, "denorm")
        rank_loss = self._counterfactual_rank_loss(
            x_channel_first,
            target,
            details,
            group,
            num_samples,
            rank_margin,
            utility_deadzone,
        )
        return prediction, rank_loss
