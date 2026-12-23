import torch
import torch.nn as nn


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-torch.log(torch.tensor(10000.0)) / d_model)
        )
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return self.pe[:, : x.size(1)]


class HorizonConditionedSRS(nn.Module):
    """Build a separate SRS representation for each forecast interval.

    The interval query is generated only from the historical candidate patches
    and a learned interval embedding. No target/future values are used here.
    """

    def __init__(
        self,
        d_model,
        patch_len,
        stride,
        seq_len,
        dropout,
        hidden_size,
        num_horizon_groups=3,
        alpha=2.0,
        pos=True,
        cross_channel_selection=False,
    ):
        super().__init__()
        if num_horizon_groups < 1:
            raise ValueError("num_horizon_groups must be at least 1")

        self.patch_len = patch_len
        self.stride = stride
        self.seq_len = seq_len
        self.num_horizon_groups = num_horizon_groups
        self.cross_channel_selection = cross_channel_selection
        self.patch_num = (seq_len - patch_len + stride - 1) // stride + 1
        self.padding = patch_len + (self.patch_num - 1) * stride - seq_len
        self.padding_patch_layer = nn.ReplicationPad1d((0, self.padding))

        # Shared patch encoder, conditioned scorer, and conditioned reassembler.
        self.patch_encoder = nn.Sequential(
            nn.Linear(patch_len, hidden_size),
            nn.ReLU(),
        )
        self.interval_embedding = nn.Embedding(num_horizon_groups, hidden_size)
        self.query_net = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.Tanh(),
        )

        self.select_patch_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.select_query_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.select_context_proj = (
            nn.Linear(hidden_size, hidden_size, bias=False)
            if cross_channel_selection
            else None
        )
        self.select_score = nn.Linear(hidden_size, self.patch_num)

        self.shuffle_patch_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.shuffle_query_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.shuffle_score = nn.Linear(hidden_size, 1)

        self.value_embedding_org = nn.Linear(patch_len, d_model, bias=False)
        self.value_embedding_rec = nn.Linear(patch_len, d_model, bias=False)
        self.horizon_embedding = nn.Embedding(num_horizon_groups, d_model)
        self.position_embedding = PositionalEmbedding(d_model) if pos else None
        self.pos = pos
        self.dropout = nn.Dropout(dropout)

        # Same adaptive fusion parameterization as the original SRS.
        self.alpha = nn.Parameter(torch.ones(self.patch_num, d_model) * alpha)

    @staticmethod
    def _attach_score_gradient(patches, scores):
        """Keep hard forward selection while attaching gradients to its score.

        This follows the score-gradient idea in SRS: the forward multiplier is
        one, but the selected score remains in the gradient graph. A safe
        branch avoids division by very small or zero scores.
        """
        detached = scores.detach()
        valid = detached.abs() > 1e-6
        denominator = torch.where(valid, detached, torch.ones_like(detached))
        ratio = scores / denominator
        straight_through_one = 1.0 + (scores - detached)
        gate = torch.where(valid, ratio, straight_through_one)
        return patches * gate.unsqueeze(-1)

    def _make_queries(self, patch_features):
        # patch_features: [batch, channels, candidates, hidden]
        context = patch_features.mean(dim=2)
        group_ids = torch.arange(
            self.num_horizon_groups, device=patch_features.device
        )
        interval = self.interval_embedding(group_ids)

        context = context.unsqueeze(2).expand(
            -1, -1, self.num_horizon_groups, -1
        )
        interval = interval.view(
            1, 1, self.num_horizon_groups, -1
        ).expand(patch_features.shape[0], patch_features.shape[1], -1, -1)
        return self.query_net(torch.cat((context, interval), dim=-1))

    def _select(
        self, candidates, patch_features, queries, channel_context=None
    ):
        # scores: [batch, channels, candidates, groups, patch_num]
        selection_features = (
            self.select_patch_proj(patch_features).unsqueeze(3)
            + self.select_query_proj(queries).unsqueeze(2)
        )
        if channel_context is not None:
            selection_features = selection_features + self.select_context_proj(
                channel_context
            ).unsqueeze(3)
        scores = self.select_score(torch.tanh(selection_features))
        indices = scores.argmax(dim=2)  # [batch, channels, groups, patch_num]

        candidates_by_group = candidates.unsqueeze(2).expand(
            -1, -1, self.num_horizon_groups, -1, -1
        )
        gather_index = indices.unsqueeze(-1).expand(
            -1, -1, -1, -1, self.patch_len
        )
        selected_raw = torch.gather(
            candidates_by_group, dim=3, index=gather_index
        )
        selected_scores = torch.gather(
            scores, dim=2, index=indices.unsqueeze(2)
        ).squeeze(2)
        selected = self._attach_score_gradient(selected_raw, selected_scores)
        return selected, selected_raw, indices, scores

    def _reassemble(self, selected, queries):
        selected_features = self.patch_encoder(selected)
        scores = self.shuffle_score(
            torch.tanh(
                self.shuffle_patch_proj(selected_features)
                + self.shuffle_query_proj(queries).unsqueeze(3)
            )
        ).squeeze(-1)

        order = torch.argsort(scores, dim=-1, descending=True)
        gather_index = order.unsqueeze(-1).expand(
            -1, -1, -1, -1, self.patch_len
        )
        sorted_patches = torch.gather(selected, dim=3, index=gather_index)
        sorted_scores = torch.gather(scores, dim=3, index=order)
        return self._attach_score_gradient(sorted_patches, sorted_scores)

    def _embed_sorted_patches(
        self, original_patches, sorted_patches, group_ids, apply_dropout=True
    ):
        # original_patches: [B, C, n, p]
        # sorted_patches:   [B, C, G, n, p]
        original_embedding = self.value_embedding_org(original_patches)
        selected_embedding = self.value_embedding_rec(sorted_patches)
        weight = torch.sigmoid(self.alpha).view(
            1, 1, 1, self.patch_num, -1
        )
        embedding = (
            weight * original_embedding.unsqueeze(2)
            + (1.0 - weight) * selected_embedding
        )

        if self.pos:
            batch, channels = original_embedding.shape[:2]
            flat_original = original_embedding.reshape(
                batch * channels, self.patch_num, -1
            )
            position = self.position_embedding(flat_original).view(
                1, 1, 1, self.patch_num, -1
            )
            embedding = embedding + position

        horizon_position = self.horizon_embedding(group_ids).view(
            1, 1, len(group_ids), 1, -1
        )
        embedding = embedding + horizon_position
        return self.dropout(embedding) if apply_dropout else embedding

    def embed_selected_group(
        self, x, selected, query, group_id, apply_dropout=False
    ):
        """Encode one group's selected patches, including dynamic reassembly.

        This is also used for training-only counterfactual probes. ``selected``
        has shape [B, C, n, p] and was selected exclusively from historical x.
        """
        x = self.padding_patch_layer(x)
        original_patches = x.unfold(
            dimension=-1, size=self.patch_len, step=self.stride
        )
        sorted_patches = self._reassemble(
            selected.unsqueeze(2), query.unsqueeze(2)
        )
        group_ids = torch.tensor([group_id], device=x.device)
        embedding = self._embed_sorted_patches(
            original_patches,
            sorted_patches,
            group_ids,
            apply_dropout=apply_dropout,
        )
        return embedding.squeeze(2)

    def forward(self, x, return_details=False):
        # x: [batch, channels, seq_len]
        x_padded = self.padding_patch_layer(x)
        original_patches = x_padded.unfold(
            dimension=-1, size=self.patch_len, step=self.stride
        )
        candidates = x_padded.unfold(
            dimension=-1, size=self.patch_len, step=1
        )
        patch_features = self.patch_encoder(candidates)
        queries = self._make_queries(patch_features)

        channel_context = None
        if self.cross_channel_selection:
            # Each channel is informed by the contemporaneous patch features
            # of the other channels, excluding its own representation.
            channel_count = patch_features.shape[1]
            if channel_count > 1:
                channel_sum = patch_features.sum(dim=1, keepdim=True)
                channel_context = (
                    channel_sum - patch_features
                ) / float(channel_count - 1)
            else:
                channel_context = torch.zeros_like(patch_features)

        selected, selected_raw, indices, scores = self._select(
            candidates, patch_features, queries, channel_context
        )
        sorted_patches = self._reassemble(selected, queries)
        group_ids = torch.arange(self.num_horizon_groups, device=x.device)
        embedding = self._embed_sorted_patches(
            original_patches, sorted_patches, group_ids
        )

        if not return_details:
            return embedding
        details = {
            "candidates": candidates,
            "queries": queries,
            "scores": scores,
            "selected_indices": indices,
            "selected_raw": selected_raw,
        }
        return embedding, details
