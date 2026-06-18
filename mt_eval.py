
"""
Entry point for Machine Translation evaluation.

Workflow:
    1. Load & validate MT dataset (data/mt_eval_set.csv)
    2. Register dataset with tracker
    3. Translate with Model A (Helsinki-NLP) and Model B (NLLB)
    4. Clean text for evaluation
    5. Compute BLEU and chrF scores (per-sentence + per-topic + overall)
    6. Export results to outputs/mt_results.csv and outputs/mt_summary.csv
    7. Log run to tracker

Usage:
    python mt_eval.py
"""

import os
import sys
import yaml
import pandas as pd

from pipeline.dataset import load_mt_dataset, DatasetRegistry
from pipeline.tracker import RunTracker, SubscriptionManager
from pipeline.text_cleaner import normalize_text
from pipeline.mt_pipeline import TranslationPipeline
from pipeline.metrics import compute_bleu, compute_chrf, compute_corpus_bleu, compute_corpus_chrf


def load_config(path: str = "config/pipeline_config.yaml") -> dict:
    """Load pipeline configuration from YAML file."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    print("Starting Part 1: Machine Translation Evaluation...")

    # Load configuration
    config = load_config()
    lang = config["language"]
    mt_config = config["mt_models"]
    output_paths = config["outputs"]

    print(f"\nTarget language: {lang['name']} ({lang['code']})")

    # Load & validate dataset
    print("\nLoading Dataset...")
    dataset_path = config["datasets"]["mt_eval"]["path"]
    df = load_mt_dataset(dataset_path)

    # Register dataset with tracker
    print("Registering Dataset...")
    registry = DatasetRegistry()
    registry.register("mt_eval_set", dataset_path, version="1.0")

    tracker = RunTracker()
    run_id = tracker.start_run(
        pipeline_name="mt_eval",
        dataset_name="mt_eval_set",
        parameters={
            "target_language": lang["name"],
            "model_a": mt_config["model_a"]["name"],
            "model_b": mt_config["model_b"]["name"],
            "metrics": config["mt_metrics"],
        },
    )

    # Set up subscription
    sub_mgr = SubscriptionManager()
    sub_mgr.subscribe("mt_eval_set", "mt_eval")

    try:
        # Translate with both models
        print("Running Translation...")
        pipe = TranslationPipeline()
        pipe.load_model(
            "model_a",
            mt_config["model_a"]["name"],
            label=mt_config["model_a"]["label"],
        )
        pipe.load_model(
            "model_b",
            mt_config["model_b"]["name"],
            label=mt_config["model_b"]["label"],
            tgt_lang=lang["nllb_code"],
        )

        results_df = pipe.run(df)

        # Clean text and compute metrics
        print("Computing Metrics...")

        # Clean reference translations for evaluation
        results_df["reference_clean"] = results_df["reference_translation"].apply(
            lambda x: normalize_text(x, mode="bleu")
        )

        for model_key in ["model_a", "model_b"]:
            col = f"{model_key}_translation"
            clean_col = f"{model_key}_clean"

            # Clean model output
            results_df[clean_col] = results_df[col].apply(
                lambda x: normalize_text(x, mode="bleu")
            )

            # Per-sentence scores
            results_df[f"{model_key}_bleu"] = results_df.apply(
                lambda row: compute_bleu(row[clean_col], row["reference_clean"]),
                axis=1,
            )
            results_df[f"{model_key}_chrf"] = results_df.apply(
                lambda row: compute_chrf(row[clean_col], row["reference_clean"]),
                axis=1,
            )

        # Export per-sentence results
        print("Exporting Results...")
        os.makedirs("outputs", exist_ok=True)

        # Select columns for output
        output_cols = [
            "sentence_id", "topic", "english", "reference_translation",
            "model_a_translation", "model_b_translation",
            "model_a_bleu", "model_a_chrf",
            "model_b_bleu", "model_b_chrf",
        ]
        results_out = results_df[output_cols]
        results_out.to_csv(output_paths["mt_results"], index=False,
                           encoding="utf-8-sig")
        print(f"Per-sentence results saved to {output_paths['mt_results']}")

        # Generate summary (per-model × per-topic + overall)
        summary_rows = []

        for model_key, model_info in [
            ("model_a", mt_config["model_a"]),
            ("model_b", mt_config["model_b"]),
        ]:
            clean_col = f"{model_key}_clean"

            # Per-topic averages
            for topic in config["datasets"]["mt_eval"]["topics"]:
                topic_mask = results_df["topic"] == topic
                topic_df = results_df[topic_mask]

                avg_bleu = topic_df[f"{model_key}_bleu"].mean()
                avg_chrf = topic_df[f"{model_key}_chrf"].mean()

                # Corpus-level scores for the topic
                hyps = topic_df[clean_col].tolist()
                refs = topic_df["reference_clean"].tolist()
                corpus_bleu = compute_corpus_bleu(hyps, refs)
                corpus_chrf = compute_corpus_chrf(hyps, refs)

                summary_rows.append({
                    "model": model_info["label"],
                    "topic": topic,
                    "avg_bleu": round(avg_bleu, 2),
                    "avg_chrf": round(avg_chrf, 2),
                    "corpus_bleu": corpus_bleu,
                    "corpus_chrf": corpus_chrf,
                })

            # Overall averages
            avg_bleu = results_df[f"{model_key}_bleu"].mean()
            avg_chrf = results_df[f"{model_key}_chrf"].mean()

            hyps = results_df[clean_col].tolist()
            refs = results_df["reference_clean"].tolist()
            corpus_bleu = compute_corpus_bleu(hyps, refs)
            corpus_chrf = compute_corpus_chrf(hyps, refs)

            summary_rows.append({
                "model": model_info["label"],
                "topic": "Overall",
                "avg_bleu": round(avg_bleu, 2),
                "avg_chrf": round(avg_chrf, 2),
                "corpus_bleu": corpus_bleu,
                "corpus_chrf": corpus_chrf,
            })

        summary_df = pd.DataFrame(summary_rows)
        summary_df.to_csv(output_paths["mt_summary"], index=False,
                          encoding="utf-8-sig")
        print(f"Summary saved to {output_paths['mt_summary']}")

        # Print summary table
        print("\nMT Evaluation Summary:")
        print(summary_df.to_string(index=False))

        # Log metrics to tracker
        overall_metrics = {}
        for _, row in summary_df[summary_df["topic"] == "Overall"].iterrows():
            model_label = row["model"].replace(" ", "_").lower()
            overall_metrics[f"{model_label}_corpus_bleu"] = row["corpus_bleu"]
            overall_metrics[f"{model_label}_corpus_chrf"] = row["corpus_chrf"]

        tracker.log_metrics(run_id, overall_metrics)
        tracker.end_run(run_id)
        tracker.print_summary(run_id)

    except Exception as e:
        tracker.end_run(run_id, status="failed")
        print(f"\n[FAIL] Pipeline failed: {e}")
        raise


if __name__ == "__main__":
    main()
