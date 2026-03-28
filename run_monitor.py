from __future__ import annotations

import argparse
from pathlib import Path

from contagion_monitor import ContagionMonitor, MonitorConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the crypto-traditional contagion monitor.")
    parser.add_argument("--start", type=str, default="2020-01-01", help="Inclusive start date YYYY-MM-DD.")
    parser.add_argument("--end", type=str, default=None, help="Exclusive end date YYYY-MM-DD.")
    parser.add_argument("--window", type=int, default=500, help="Rolling DCC window length.")
    parser.add_argument("--refit-every", type=int, default=21, help="Periodic DCC refit frequency.")
    parser.add_argument("--realized-vol-window", type=int, default=21, help="Rolling volatility window.")
    parser.add_argument("--baseline-window", type=int, default=126, help="Baseline window for contagion deltas.")
    parser.add_argument("--alert-percentile", type=float, default=0.95, help="Percentile threshold for delta alerts.")
    parser.add_argument("--fdr-alpha", type=float, default=0.05, help="Benjamini-Hochberg alpha.")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Directory for result files.")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    config = MonitorConfig(
        start=args.start,
        end=args.end,
        dcc_window=args.window,
        refit_every=args.refit_every,
        realized_vol_window=args.realized_vol_window,
        baseline_window=args.baseline_window,
        alert_percentile=args.alert_percentile,
        fdr_alpha=args.fdr_alpha,
        output_dir=args.output_dir,
    )

    monitor = ContagionMonitor(config=config)
    run = monitor.run()
    output_path = monitor.save_run(run, output_dir=args.output_dir)

    print("=" * 70)
    print("Crypto–Traditional Asset Contagion Monitor")
    print("=" * 70)
    print(f"Saved results to: {Path(output_path).resolve()}")
    print(f"Last observation date: {run.score_history.index.max().date()}")
    print(f"Risk state: {run.current_state.get('risk_state')}")
    print(f"Active crypto→trad pairs: {run.current_state.get('active_pairs')}")
    print(f"Aggregate contagion score: {run.current_state.get('aggregate_score'):.4f}")
    print("=" * 70)


if __name__ == "__main__":
    main()
