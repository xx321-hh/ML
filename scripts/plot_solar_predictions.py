#!/usr/bin/env python3
"""Plot SRSNet versus robust HCSRSNet on a fixed Solar test window.

From the project root (in the srsnet environment):
    python scripts/plot_solar_predictions.py --train --gpu 0
    python scripts/plot_solar_predictions.py --train --horizon 192 --test-offset 144
    python scripts/plot_solar_predictions.py --predictions PATH/predictions.npz

Training uses the four-GPU scripts' settings, but runs the models sequentially.
No test-window/channel selection by prediction error is performed. The plotted
errors describe this window only, not the full rolling benchmark. No existing
weights are inferred from metrics-only CSV reports.
"""

import argparse
import gc
import json
import os
from pathlib import Path
import sys
from datetime import datetime


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return number


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train", action="store_true",
                      help="retrain both models; may take substantial time and GPU memory")
    mode.add_argument("--predictions", type=Path,
                      help="redraw a saved predictions.npz without training or PyTorch")
    parser.add_argument("--data-path", type=Path,
                        default=ROOT / "dataset/forecasting/Solar.csv")
    parser.add_argument("--gpu", type=nonnegative_int, default=0,
                        help="physical GPU ID; honored in --train mode")
    parser.add_argument("--cpu", action="store_true",
                        help="train on CPU instead (slow)")
    parser.add_argument("--horizon", type=int, choices=[96, 192, 336, 720], default=96)
    parser.add_argument("--test-offset", type=nonnegative_int, default=0,
                        help="forecast origin offset from start of the held-out 20%%")
    parser.add_argument("--channels", type=nonnegative_int, nargs="+", default=[0, 1],
                        help="zero-based channel indices, in --train mode; default: 0 1")
    parser.add_argument("--batch-size", type=positive_int, default=32)
    parser.add_argument("--epochs", type=positive_int, default=100)
    parser.add_argument("--seed", type=nonnegative_int, default=2026)
    parser.add_argument("--history-steps", type=positive_int, default=144,
                        help="number of historical steps visible in the figure")
    parser.add_argument("--output-dir", type=Path,
                        help="new empty output directory; default: timestamped under result/Solar")
    return parser.parse_args()


def model_params(horizon, batch_size, epochs):
    """Match the common and model-specific parameters of the benchmark scripts."""
    common = dict(
        alpha=3.5, batch_size=batch_size, d_model=256, dropout=0.1,
        head_mode="linear", horizon=horizon, lradj="type1", norm=True,
        num_epochs=epochs, patch_len=24, patience=5, pos=False,
        robust_eval_corruption=True, robust_eval_type="mixed",
        robust_span_len=24, robust_spike_scale=4.0, robust_val_corruption=True,
        seq_len=512, stride=24,
    )
    robust = dict(
        common, counterfactual_weight=0, cross_channel_selection=False,
        horizon_groups=3, robust_consistency_temperature=1.0,
        robust_consistency_weight=0.05, robust_corrupted_mass_weight=0.05,
        robust_corruption_prob=0.5, robust_train_every=2, robust_train_weight=0.5,
        segment_head_mode="independent",
    )
    return {"SRSNet": common, "HCSRSNet": robust}


def generate_predictions(args, output_dir):
    # Set visibility before importing torch or any project modules that use it.
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if args.cpu else str(args.gpu)
    import numpy as np
    import torch
    from ts_benchmark.baselines.srsnet import SRSNet, HCSRSNet
    from ts_benchmark.baselines.srsnet.utils.robust_augmentation import corrupt_context
    from ts_benchmark.data.utils import read_data
    from ts_benchmark.utils.random_utils import fix_random_seed

    if not args.cpu and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA device unavailable. Check --gpu or use --cpu.")
    series = read_data(str(args.data_path))
    if not np.isfinite(series.to_numpy()).all():
        raise ValueError("Solar data contains NaN or infinite values.")
    if len(set(args.channels)) != len(args.channels):
        raise ValueError("--channels must not contain duplicates.")
    if max(args.channels) >= series.shape[1]:
        raise ValueError("Channel indices must be less than {}.".format(series.shape[1]))
    tv_end = int(len(series) * 0.8)
    train_end = int(tv_end * 0.75)
    params = model_params(args.horizon, args.batch_size, args.epochs)
    seq_len = params["SRSNet"]["seq_len"]
    if train_end - seq_len - args.horizon + 1 < args.batch_size:
        raise ValueError("Training split too short for seq_len, horizon and batch_size.")
    if tv_end - train_end < args.horizon:
        raise ValueError("Validation split too short for the prediction horizon.")
    origin = tv_end + args.test_offset
    if origin < seq_len or origin + args.horizon > len(series):
        raise ValueError("Selected window extends outside the held-out test split.")
    history = series.iloc[origin - seq_len:origin]
    truth = series.iloc[origin:origin + args.horizon]
    selected = args.channels
    predictions = {}
    corrupted_history = None
    metadata = {
        "dataset": "Solar", "data_path": str(args.data_path.resolve()),
        "seed": args.seed, "horizon": args.horizon, "seq_len": seq_len,
        "tv_ratio": 0.8, "train_ratio_in_tv": 0.75,
        "train_end": train_end, "train_valid_end": tv_end,
        "test_offset": args.test_offset, "forecast_origin": origin,
        "channels": selected, "params": params,
        "note": "Retrained models; one fixed test window, not rolling benchmark metrics.",
        "versions": {"torch": torch.__version__, "numpy": np.__version__},
    }
    print("Fixed window: origin={}, horizon={}, channels={}".format(
        origin, args.horizon, selected), flush=True)
    for name, adapter in (("SRSNet", SRSNet), ("HCSRSNet", HCSRSNet)):
        fix_random_seed(args.seed)  # Same 'efficient' seeding as the benchmark.
        model = adapter(**params[name])
        print("Training {} (all {} channels)...".format(name, series.shape[1]), flush=True)
        model.forecast_fit(series.iloc[:tv_end], train_ratio_in_tv=0.75)
        # forecast() restores the best validation checkpoint, applies scaler and
        # deterministic mixed corruption, then returns predictions in raw units.
        forecast = model.forecast(args.horizon, history)
        if forecast.shape != truth.shape or not np.isfinite(forecast).all():
            raise RuntimeError("{} returned invalid predictions.".format(name))
        predictions[name] = forecast[:, selected]
        # Reconstruct the exact history visible to the model, for plotting.
        scaled = model.scaler.transform(history.values)
        with torch.no_grad():
            corrupted, _ = corrupt_context(
                torch.as_tensor(scaled, dtype=torch.float32).unsqueeze(0),
                span_len=24, spike_scale=4.0, eval_type="mixed",
            )
        raw_corrupted = model.scaler.inverse_transform(corrupted[0].numpy())[:, selected]
        if corrupted_history is not None:
            np.testing.assert_allclose(corrupted_history, raw_corrupted)
        corrupted_history = raw_corrupted
        # Preserve each result immediately if the following model runs out of memory.
        np.save(output_dir / (name + "_prediction.npy"), predictions[name])
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    path = output_dir / "predictions.npz"
    np.savez_compressed(
        path, history=history.values[:, selected], corrupted_history=corrupted_history,
        truth=truth.values[:, selected], srsnet=predictions["SRSNet"],
        hcsrsnet=predictions["HCSRSNet"],
        channel_names=np.asarray([str(series.columns[c]) for c in selected]),
        history_times=np.asarray([str(t) for t in history.index]),
        future_times=np.asarray([str(t) for t in truth.index]),
        metadata=np.asarray(json.dumps(metadata)),
    )
    return path


def plot_predictions(prediction_path, output_dir, history_steps):
    import csv
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # No pickle-backed objects are accepted in the prediction cache.
    with np.load(prediction_path, allow_pickle=False) as data:
        history = data["history"]
        corrupted = data["corrupted_history"]
        truth, srs, hcs = data["truth"], data["srsnet"], data["hcsrsnet"]
        names, times = data["channel_names"], data["future_times"]
        metadata = json.loads(str(data["metadata"].item()))
    if (truth.ndim != 2 or truth.shape != srs.shape or truth.shape != hcs.shape
            or history.ndim != 2 or history.shape != corrupted.shape
            or history.shape[1] != truth.shape[1] or len(names) != truth.shape[1]
            or len(times) != len(truth)):
        raise ValueError("Inconsistent arrays in predictions cache.")
    if not all(np.isfinite(a).all() for a in (history, corrupted, truth, srs, hcs)):
        raise ValueError("Prediction cache contains NaN or infinite values.")
    horizon = len(truth)
    shown = min(history_steps, len(history))
    x_history, x_future = np.arange(-shown, 0), np.arange(horizon)
    fig, axes = plt.subplots(len(names), 1, figsize=(12, 3.3 * len(names)),
                             sharex=True, squeeze=False)
    rows = []
    for i, (ax, name) in enumerate(zip(axes[:, 0], names)):
        ax.plot(x_history, history[-shown:, i], color="0.5", lw=1,
                label="Clean history")
        ax.plot(x_history, corrupted[-shown:, i], color="#E69F00", lw=1.2,
                label="Corrupted input")
        ax.plot(x_future, truth[:, i], color="black", lw=1.6, label="Ground truth")
        ax.plot(x_future, srs[:, i], color="#0072B2", lw=1.2, ls="--", label="SRSNet")
        ax.plot(x_future, hcs[:, i], color="#D55E00", lw=1.3, label="Robust HCSRSNet")
        span = metadata["params"]["SRSNet"]["robust_span_len"]
        ax.axvspan(-min(span, shown) - 0.5, -0.5, color="#E69F00", alpha=0.15,
                   label="Corrupted region")
        ax.axvline(-0.5, color="0.3", ls=":", lw=1)
        channel_id = metadata["channels"][i]
        kind = "mean-filled missing block" if channel_id % 2 == 0 else "negative spike"
        s_mae = float(np.mean(np.abs(srs[:, i] - truth[:, i])))
        h_mae = float(np.mean(np.abs(hcs[:, i] - truth[:, i])))
        ax.set_title("{} | {} | window MAE: SRSNet={:.4f}, HCSRSNet={:.4f}".format(
            name, kind, s_mae, h_mae), fontsize=10)
        ax.set_ylabel("Value (raw units)")
        ax.grid(alpha=0.2)
        ax.set_xlim(-shown - 0.5, horizon - 0.5)
        for step in range(horizon):
            rows.append([str(name), str(times[step]), step, truth[step, i],
                         srs[step, i], hcs[step, i]])
    axes[0, 0].legend(loc="best", ncol=3, fontsize=8)
    axes[-1, 0].set_xlabel("Time steps relative to forecast origin (0 = first future step)")
    fig.suptitle("Solar: fixed held-out window, mixed corruption | horizon={}".format(horizon))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    for extension in ("png", "pdf"):
        fig.savefig(output_dir / ("solar_predictions." + extension),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)
    with (output_dir / "predictions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["channel", "timestamp", "future_step", "truth", "SRSNet",
                         "robust_HCSRSNet"])
        writer.writerows(rows)
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main():
    args = parse_args()
    if args.predictions and not args.predictions.is_file():
        raise FileNotFoundError(args.predictions)
    if args.train and not args.data_path.is_file():
        raise FileNotFoundError(args.data_path)
    output = args.output_dir or (
        ROOT / "result/Solar" / ("prediction_curves_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    )
    output.mkdir(parents=True, exist_ok=False)  # Never overwrite previous figures.
    prediction_path = generate_predictions(args, output) if args.train else args.predictions
    plot_predictions(prediction_path, output, args.history_steps)
    print("Saved PNG, PDF, CSV and metadata to {}".format(output.resolve()))
    if args.train:
        print("Redraw without training: python scripts/plot_solar_predictions.py "
              "--predictions '{}'".format(prediction_path.resolve()))


if __name__ == "__main__":
    main()
