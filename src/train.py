"""
CLI training entrypoint for the energy volatility experiment.

Default behavior is intentionally light: summarize the saved result grid.
Use --run-grid to reproduce the full LSTM/GRU experiment from the command line.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import (
    TARGET,
    compute_naive_baseline,
    download_prices,
    prepare_data,
    split_regimes,
)
from src.evaluate import build_results_dataframe, compute_gain_over_baseline, predict
from src.models import DEVICE, EnergyRNN, train_model


DEFAULT_WINDOWS = [30, 60, 90]
DEFAULT_ARCHS = ["LSTM", "GRU"]
DEFAULT_LOSSES = ["MSE", "MAE", "Huber"]
DEFAULT_PERIODS = ["pre", "post"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train or summarize the energy volatility LSTM/GRU experiment."
    )
    parser.add_argument(
        "--run-grid",
        action="store_true",
        help="Run the full training grid. Without this flag, only summarizes saved results.",
    )
    parser.add_argument("--windows", nargs="+", type=int, default=DEFAULT_WINDOWS)
    parser.add_argument("--archs", nargs="+", choices=DEFAULT_ARCHS, default=DEFAULT_ARCHS)
    parser.add_argument("--losses", nargs="+", choices=DEFAULT_LOSSES, default=DEFAULT_LOSSES)
    parser.add_argument("--periods", nargs="+", choices=DEFAULT_PERIODS, default=DEFAULT_PERIODS)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="data/results_grid.csv")
    parser.add_argument("--summary-input", default="data/results_grid.csv")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def summarize_results(path: str | Path) -> pd.DataFrame:
    result_path = Path(path)
    if not result_path.exists():
        raise FileNotFoundError(
            f"Result grid not found: {result_path}. Run with --run-grid to generate it."
        )

    df = pd.read_csv(result_path)
    gain_col = "gain_vs_baseline_pct" if "gain_vs_baseline_pct" in df.columns else "gain_pct"
    baseline_col = "rmse_baseline" if "rmse_baseline" in df.columns else "rmse_base"
    summary = (
        df.groupby("period")
        .agg(
            configs=(gain_col, "size"),
            positive_gain=("beats_baseline", "sum"),
            best_gain=(gain_col, "max"),
            best_model_rmse=("rmse_model", "min"),
            baseline_rmse=(baseline_col, "min"),
        )
        .reset_index()
    )

    print("\nSaved result grid:", result_path)
    print(summary.to_string(index=False))
    print("\nBest configuration:")
    print(
        df.sort_values(gain_col, ascending=False)
        .head(1)
        .to_string(index=False)
    )
    return summary


def run_grid(args: argparse.Namespace) -> pd.DataFrame:
    set_seed(args.seed)
    print(f"Device: {DEVICE}")
    prices = download_prices()
    pre, post = split_regimes(prices)
    regimes = {"pre": pre, "post": post}

    all_results: list[dict] = []

    for period in args.periods:
        df_period = regimes[period]
        print(f"\n=== Period: {period} | rows={len(df_period)} ===")

        for window in args.windows:
            X_tr, y_tr, X_va, y_va, X_te, y_te, scaler = prepare_data(
                df_period, window=window, target_ticker=TARGET
            )
            rmse_base, mae_base, y_true_base, y_pred_base = compute_naive_baseline(
                df_period, window=window, target_ticker=TARGET
            )
            n_features = X_tr.shape[-1]

            for arch in args.archs:
                for loss_name in args.losses:
                    run_name = f"{period}_w{window}_{arch}_{loss_name}".lower()
                    print(f"\nTraining {run_name}")

                    model = EnergyRNN(
                        rnn_type=arch,
                        input_size=n_features,
                    ).to(DEVICE)
                    model, history, best_epoch = train_model(
                        model=model,
                        X_tr=X_tr,
                        y_tr=y_tr,
                        X_va=X_va,
                        y_va=y_va,
                        loss_name=loss_name,
                        epochs=args.epochs,
                        batch_size=args.batch_size,
                        patience=args.patience,
                        name=run_name,
                    )
                    rmse_model, mae_model, y_true, y_pred = predict(
                        model=model,
                        X_te=X_te,
                        y_te=y_te,
                        scaler=scaler,
                        n_features=n_features,
                    )
                    gain = compute_gain_over_baseline(rmse_model, rmse_base)

                    all_results.append({
                        "period": period,
                        "window": window,
                        "arch": arch,
                        "loss": loss_name,
                        "best_epoch": best_epoch,
                        "rmse_model": rmse_model,
                        "mae_model": mae_model,
                        "rmse_baseline": rmse_base,
                        "mae_baseline": mae_base,
                        "gain_vs_baseline_pct": gain,
                        "beats_baseline": gain > 0,
                    })

                    print(
                        f"RMSE model={rmse_model:.4f} | "
                        f"baseline={rmse_base:.4f} | gain={gain:.2f}%"
                    )

    df_results = build_results_dataframe(all_results)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_results.to_csv(output_path, index=False)
    print(f"\nSaved: {output_path}")
    return df_results


def main() -> None:
    args = parse_args()
    if args.run_grid:
        run_grid(args)
    summarize_results(args.output if args.run_grid else args.summary_input)


if __name__ == "__main__":
    main()
