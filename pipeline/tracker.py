
"""
Tracks pipeline runs and manages dataset subscriptions.

Features:
    - RunTracker: logs each pipeline execution with metrics and parameters
    - SubscriptionManager: subscribe to datasets, detect changes, notify
"""

import json
import os
import uuid
from datetime import datetime, timezone




class RunTracker:
    """
    Tracks pipeline runs with unique IDs, parameters, metrics, and status.

    Each run is recorded as a JSON entry in the runs file for full
    audit history of pipeline executions.
    """

    def __init__(self, runs_path: str = "tracking/runs.json"):
        self.runs_path = runs_path
        os.makedirs(os.path.dirname(runs_path), exist_ok=True)
        self.runs = self._load()

    def _load(self) -> list:
        if os.path.exists(self.runs_path):
            with open(self.runs_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return []

    def _save(self):
        with open(self.runs_path, "w", encoding="utf-8") as f:
            json.dump(self.runs, f, indent=2, default=str)

    def start_run(
        self,
        pipeline_name: str,
        dataset_name: str,
        parameters: dict = None,
    ) -> str:
        """
        Start a new tracked run.

        Args:
            pipeline_name: Name of the pipeline (e.g., 'mt_eval', 'asr_eval').
            dataset_name: Name of the dataset being evaluated.
            parameters: Dictionary of run parameters / config.

        Returns:
            Unique run ID string.
        """
        run_id = str(uuid.uuid4())[:8]
        run = {
            "run_id": run_id,
            "pipeline": pipeline_name,
            "dataset": dataset_name,
            "parameters": parameters or {},
            "metrics": {},
            "status": "started",
            "started_at": datetime.now(timezone.utc).isoformat(),
            "completed_at": None,
        }
        self.runs.append(run)
        self._save()
        print(f"Run started: {run_id} ({pipeline_name} on '{dataset_name}')")
        return run_id

    def log_metric(self, run_id: str, key: str, value):
        """Log a metric for a given run."""
        for run in self.runs:
            if run["run_id"] == run_id:
                run["metrics"][key] = value
                self._save()
                return
        raise ValueError(f"Run '{run_id}' not found")

    def log_metrics(self, run_id: str, metrics: dict):
        """Log multiple metrics at once."""
        for key, value in metrics.items():
            self.log_metric(run_id, key, value)

    def end_run(self, run_id: str, status: str = "completed"):
        """Mark a run as completed or failed."""
        for run in self.runs:
            if run["run_id"] == run_id:
                run["status"] = status
                run["completed_at"] = datetime.now(timezone.utc).isoformat()
                self._save()
                print(f"Run {run_id} {status}")
                return
        raise ValueError(f"Run '{run_id}' not found")

    def get_history(self, dataset_name: str = None) -> list:
        """Get run history, optionally filtered by dataset name."""
        if dataset_name:
            return [r for r in self.runs if r["dataset"] == dataset_name]
        return self.runs

    def print_summary(self, run_id: str):
        """Print a formatted summary of a specific run."""
        for run in self.runs:
            if run["run_id"] == run_id:
                print(f"\n{'='*60}")
                print(f"Run ID:    {run['run_id']}")
                print(f"Pipeline:  {run['pipeline']}")
                print(f"Dataset:   {run['dataset']}")
                print(f"Status:    {run['status']}")
                print(f"Started:   {run['started_at']}")
                print(f"Completed: {run['completed_at']}")
                if run["metrics"]:
                    print(f"Metrics:")
                    for k, v in run["metrics"].items():
                        if isinstance(v, float):
                            print(f"  {k}: {v:.4f}")
                        else:
                            print(f"  {k}: {v}")
                print(f"{'='*60}\n")
                return
        print(f"Run '{run_id}' not found")




class SubscriptionManager:
    """
    Manages dataset subscriptions for automated re-evaluation.

    Users can subscribe a pipeline to a dataset. When the dataset changes
    (detected via content hash), subscribers are notified and can
    optionally auto-trigger re-evaluation.
    """

    def __init__(self, subscriptions_path: str = "tracking/subscriptions.json"):
        self.subscriptions_path = subscriptions_path
        os.makedirs(os.path.dirname(subscriptions_path), exist_ok=True)
        self.subscriptions = self._load()

    def _load(self) -> list:
        if os.path.exists(self.subscriptions_path):
            with open(self.subscriptions_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return []

    def _save(self):
        with open(self.subscriptions_path, "w", encoding="utf-8") as f:
            json.dump(self.subscriptions, f, indent=2, default=str)

    def subscribe(self, dataset_name: str, pipeline_name: str) -> dict:
        """
        Subscribe a pipeline to a dataset.

        Args:
            dataset_name: Logical name of the dataset.
            pipeline_name: Pipeline to run when dataset changes.

        Returns:
            Subscription record.
        """
        # Prevent duplicates
        for sub in self.subscriptions:
            if (sub["dataset"] == dataset_name
                    and sub["pipeline"] == pipeline_name):
                print(f"Subscribed: '{pipeline_name}' -> "
                      f"'{dataset_name}'")
                return sub

        sub = {
            "id": str(uuid.uuid4())[:8],
            "dataset": dataset_name,
            "pipeline": pipeline_name,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "last_triggered": None,
        }
        self.subscriptions.append(sub)
        self._save()
        print(f"Subscribed: '{pipeline_name}' -> '{dataset_name}'")
        return sub

    def check_for_updates(self, dataset_registry) -> list:
        """
        Check if any subscribed datasets have changed.

        Args:
            dataset_registry: DatasetRegistry instance to check hashes.

        Returns:
            List of subscriptions whose datasets have changed.
        """
        changed = []
        for sub in self.subscriptions:
            ds_name = sub["dataset"]
            if dataset_registry.has_changed(ds_name):
                changed.append(sub)
                print(f"  Warning: Dataset '{ds_name}' has changed! "
                      f"Pipeline '{sub['pipeline']}' needs re-run.")
        if not changed:
            print("  All subscribed datasets are up-to-date.")
        return changed

    def mark_triggered(self, subscription_id: str):
        """Mark a subscription as triggered (after re-run)."""
        for sub in self.subscriptions:
            if sub["id"] == subscription_id:
                sub["last_triggered"] = datetime.now(timezone.utc).isoformat()
                self._save()
                return

    def list_subscriptions(self) -> list:
        """Return all active subscriptions."""
        return self.subscriptions
