import torch
import torch.nn.functional as F


def corrupt_context(
    x,
    span_len=24,
    corruption_prob=0.5,
    spike_scale=4.0,
    eval_type=None,
):
    """Add a localized missing block or anomalous block to history inputs.

    Args:
        x: Historical windows [batch, time, channels].
        span_len: Length of each contiguous corruption.
        corruption_prob: Per-sample/channel corruption probability in training.
        spike_scale: Anomaly magnitude in per-window standard deviations.
        eval_type: None for randomized training augmentation; otherwise one of
            ``mixed``, ``missing`` or ``spike``. Evaluation corruptions are
            deterministic and placed in the most recent history block.

    Returns:
        Corrupted input and a boolean mask with the same shape as ``x``.
    """
    if x.ndim != 3:
        raise ValueError("Expected history input with shape [B, T, C]")

    batch, seq_len, channels = x.shape
    span_len = max(1, min(int(span_len), seq_len))
    device = x.device
    time = torch.arange(seq_len, device=device).view(1, seq_len, 1)
    mean = x.mean(dim=1, keepdim=True)
    std = x.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-5)

    if eval_type is None:
        start = torch.randint(
            seq_len - span_len + 1, (batch, channels), device=device
        )
        active = torch.rand(batch, channels, device=device) < corruption_prob
        mask = (
            (time >= start.unsqueeze(1))
            & (time < (start + span_len).unsqueeze(1))
            & active.unsqueeze(1)
        )
        use_missing = torch.rand(batch, channels, device=device) < 0.5
        use_missing = use_missing.unsqueeze(1)
    else:
        if eval_type not in {"mixed", "missing", "spike"}:
            raise ValueError(
                "eval_type must be one of 'mixed', 'missing' or 'spike'"
            )
        start = torch.full(
            (batch, channels),
            seq_len - span_len,
            dtype=torch.long,
            device=device,
        )
        mask = (
            (time >= start.unsqueeze(1))
            & (time < (start + span_len).unsqueeze(1))
        )
        if eval_type == "missing":
            use_missing = torch.ones(
                1, 1, channels, dtype=torch.bool, device=device
            )
        elif eval_type == "spike":
            use_missing = torch.zeros(
                1, 1, channels, dtype=torch.bool, device=device
            )
        else:
            # Alternate channel corruption types for a deterministic mixed test.
            channel_ids = torch.arange(channels, device=device)
            use_missing = (channel_ids % 2 == 0).view(1, 1, channels)

    missing_values = mean.expand_as(x)
    if eval_type is None:
        anomaly = x + torch.randn_like(x) * std * float(spike_scale)
    else:
        signs = torch.where(
            torch.arange(channels, device=device) % 2 == 0,
            1.0,
            -1.0,
        ).view(1, 1, channels)
        anomaly = x + signs * std * float(spike_scale)

    replacement = torch.where(use_missing, missing_values, anomaly)
    corrupted = torch.where(mask, replacement, x)
    return corrupted, mask


def selector_robustness_losses(
    clean_scores,
    corrupted_scores,
    corruption_mask,
    patch_len,
    padding,
    temperature=1.0,
):
    """Compute selector stability and corrupted-candidate mass penalties.

    The KL term compares clean/corrupted selector distributions only over
    candidate patches that do not overlap the synthetic corruption. The mass
    term discourages selecting candidate patches that do overlap it.
    """
    if temperature <= 0:
        raise ValueError("temperature must be positive")

    # [B, T, C] -> candidate-level corruption mask [B, C, K].
    mask = corruption_mask.permute(0, 2, 1).to(dtype=clean_scores.dtype)
    if padding:
        mask = F.pad(mask, (0, padding), mode="replicate")
    affected = mask.unfold(-1, size=patch_len, step=1).bool().any(dim=-1)

    if affected.shape[2] != clean_scores.shape[2]:
        raise ValueError(
            "Corruption candidate mask does not match selector candidate count"
        )

    affected_scores = affected.unsqueeze(-1).unsqueeze(-1)
    clean_logits = clean_scores / temperature
    corrupt_logits = corrupted_scores / temperature
    clean_unaffected = clean_logits.masked_fill(affected_scores, -1e4)
    corrupt_unaffected = corrupt_logits.masked_fill(affected_scores, -1e4)

    clean_log_prob = torch.log_softmax(clean_unaffected, dim=2).detach()
    corrupt_log_prob = torch.log_softmax(corrupt_unaffected, dim=2)
    clean_prob = clean_log_prob.exp()
    consistency_loss = (
        clean_prob * (clean_log_prob - corrupt_log_prob)
    ).sum(dim=2).mean()

    corrupt_prob = torch.softmax(corrupt_logits, dim=2)
    corrupted_mass_loss = (
        corrupt_prob * affected_scores.to(dtype=corrupt_prob.dtype)
    ).sum(dim=2).mean()
    return consistency_loss, corrupted_mass_loss
