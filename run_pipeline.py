# =============================================================================
# run_pipeline.py — Unified Pipeline Runner
# =============================================================================
"""
Unified entry point that runs MT and/or ASR evaluation pipelines.

Supports:
    - Running both pipelines sequentially (default)
    - Running only MT or only ASR
    - Checking dataset subscriptions for changes
    - Printing a summary dashboard

Usage:
    python run_pipeline.py                    # Run both pipelines
    python run_pipeline.py --mt-only          # Run MT pipeline only
    python run_pipeline.py --asr-only         # Run ASR pipeline only
    python run_pipeline.py --check-subscriptions  # Check for dataset changes
"""

import argparse
import sys
import yaml

from pipeline.dataset import DatasetRegistry
from pipeline.tracker import RunTracker, SubscriptionManager


def load_config(path: str = "config/pipeline_config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_mt():
    """Run the Machine Translation evaluation pipeline."""
    print("Running MT Evaluation Pipeline...")
    from mt_eval import main as mt_main
    mt_main()


def run_asr():
    """Run the ASR evaluation pipeline."""
    print("Running ASR Evaluation Pipeline...")
    from asr_eval import main as asr_main
    asr_main()


def check_subscriptions():
    """Check if any subscribed datasets have changed."""
    print("Checking Dataset Subscriptions...")

    registry = DatasetRegistry()
    sub_mgr = SubscriptionManager()

    subs = sub_mgr.list_subscriptions()
    if not subs:
        print("  No active subscriptions found.")
        return []

    print(f"  Found {len(subs)} subscription(s):")
    for sub in subs:
        print(f"    - {sub['pipeline']} -> {sub['dataset']}")

    changed = sub_mgr.check_for_updates(registry)
    return changed


def print_dashboard():
    """Print a summary dashboard of all pipeline runs."""
    print("\nPipeline Dashboard")

    tracker = RunTracker()
    runs = tracker.get_history()

    if not runs:
        print("  No pipeline runs recorded yet.")
        return

    print(f"\n  Total Runs: {len(runs)}")
    print(f"  {'Run ID':<10} {'Pipeline':<12} {'Dataset':<18} "
          f"{'Status':<12} {'Started'}")
    print(f"  {'-'*10} {'-'*12} {'-'*18} {'-'*12} {'-'*25}")

    for run in runs[-10:]:  # Show last 10 runs
        print(f"  {run['run_id']:<10} {run['pipeline']:<12} "
              f"{run['dataset']:<18} {run['status']:<12} "
              f"{run['started_at'][:19]}")

    # Show latest metrics
    completed_runs = [r for r in runs if r["status"] == "completed"]
    if completed_runs:
        latest = completed_runs[-1]
        if latest["metrics"]:
            print(f"\n  Latest completed run ({latest['run_id']}) metrics:")
            for k, v in latest["metrics"].items():
                if isinstance(v, float):
                    print(f"    {k}: {v:.4f}")
                else:
                    print(f"    {k}: {v}")

    # Show dataset registry
    registry = DatasetRegistry()
    datasets = registry.list_datasets()
    if datasets:
        print(f"\n  Registered Datasets: {len(datasets)}")
        for ds in datasets:
            print(f"    - {ds['name']} (v{ds['version']}, "
                  f"hash: {ds['content_hash'][:12]}...)")

    # Show subscriptions
    sub_mgr = SubscriptionManager()
    subs = sub_mgr.list_subscriptions()
    if subs:
        print(f"\n  Active Subscriptions: {len(subs)}")
        for sub in subs:
            triggered = sub.get("last_triggered", "never")
            print(f"    - {sub['pipeline']} -> {sub['dataset']} "
                  f"(last triggered: {triggered})")


def main():
    parser = argparse.ArgumentParser(
        description="Karya Evaluation Pipeline Runner"
    )
    parser.add_argument(
        "--mt-only", action="store_true",
        help="Run only the MT evaluation pipeline"
    )
    parser.add_argument(
        "--asr-only", action="store_true",
        help="Run only the ASR evaluation pipeline"
    )
    parser.add_argument(
        "--check-subscriptions", action="store_true",
        help="Check for dataset changes and re-run affected pipelines"
    )
    parser.add_argument(
        "--dashboard", action="store_true",
        help="Print the pipeline dashboard and exit"
    )

    args = parser.parse_args()

    print("Starting Karya Evaluation Pipeline Runner...")

    if args.dashboard:
        print_dashboard()
        return

    if args.check_subscriptions:
        changed = check_subscriptions()
        if changed:
            print(f"\n  {len(changed)} dataset(s) changed. Re-running pipelines...")
            sub_mgr = SubscriptionManager()
            for sub in changed:
                if sub["pipeline"] == "mt_eval":
                    run_mt()
                elif sub["pipeline"] == "asr_eval":
                    run_asr()
                sub_mgr.mark_triggered(sub["id"])
        return

    # Default: run selected or both pipelines
    if args.mt_only:
        run_mt()
    elif args.asr_only:
        run_asr()
    else:
        run_mt()
        run_asr()

    # Print dashboard at the end
    print_dashboard()


if __name__ == "__main__":
    main()
