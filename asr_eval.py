
"""
Entry point for ASR (Speech-to-Text) evaluation.

Workflow:
    1. Load 10 FLEURS audio clips (5 complex + 5 casual)
    2. Register dataset with tracker
    3. Transcribe using Whisper
    4. Clean reference and hypothesis text
    5. Compute WER and CER per clip
    6. For WER > 0.3: compute detailed error breakdown
    7. Export results to outputs/asr_results.csv
    8. Log run to tracker

Usage:
    python asr_eval.py
"""

import os
import yaml
import pandas as pd

from pipeline.dataset import load_fleurs_dataset, DatasetRegistry
from pipeline.tracker import RunTracker, SubscriptionManager
from pipeline.text_cleaner import normalize_text
from pipeline.asr_pipeline import ASRPipeline
from pipeline.metrics import compute_wer, compute_cer, get_error_breakdown


def load_config(path: str = "config/pipeline_config.yaml") -> dict:
    """Load pipeline configuration from YAML file."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    print("Starting Part 2: Speech-to-Text (ASR) Evaluation...")

    # Load configuration
    config = load_config()
    lang = config["language"]
    asr_config = config["asr_model"]
    output_paths = config["outputs"]
    error_threshold = config["asr_error_threshold"]

    print(f"\nTarget language: {lang['name']} ({lang['code']})")
    print(f"ASR model: {asr_config['label']}")

    # Load FLEURS dataset
    print("\nLoading FLEURS Dataset...")
    fleurs_config = config["datasets"]["fleurs"]
    df = load_fleurs_dataset(
        language_code=lang["fleurs_code"],
        split=fleurs_config["split"],
        n_complex=fleurs_config["n_complex"],
        n_casual=fleurs_config["n_casual"],
    )

    # Register dataset & start tracking
    print("\nSetting Up Tracking...")
    tracker = RunTracker()
    run_id = tracker.start_run(
        pipeline_name="asr_eval",
        dataset_name="fleurs_hi_in",
        parameters={
            "language": lang["name"],
            "fleurs_code": lang["fleurs_code"],
            "model": asr_config["name"],
            "n_clips": len(df),
            "error_threshold": error_threshold,
        },
    )

    # Set up subscription
    sub_mgr = SubscriptionManager()
    sub_mgr.subscribe("fleurs_hi_in", "asr_eval")

    try:
        # Transcribe audio clips
        print("\nTranscribing Audio...")
        asr = ASRPipeline(
            model_name=asr_config["name"],
            label=asr_config["label"],
            language=lang["code"],
        )
        asr.load_model()
        results_df = asr.run(df)

        # Clean text and compute metrics
        print("\nComputing Metrics...")

        # Clean both reference and hypothesis for fair comparison
        results_df["reference_clean"] = results_df["reference_transcript"].apply(
            lambda x: normalize_text(x, mode="wer")
        )
        results_df["hypothesis_clean"] = results_df["model_transcript"].apply(
            lambda x: normalize_text(x, mode="wer")
        )

        # Compute WER and CER
        results_df["wer"] = results_df.apply(
            lambda row: compute_wer(row["hypothesis_clean"],
                                    row["reference_clean"]),
            axis=1,
        )
        results_df["cer"] = results_df.apply(
            lambda row: compute_cer(row["hypothesis_clean"],
                                    row["reference_clean"]),
            axis=1,
        )

        # Error breakdown for clips with WER > threshold
        print(f"\nError Breakdown (WER > {error_threshold}):")

        subs_list, dels_list, ins_list = [], [], []

        for _, row in results_df.iterrows():
            if row["wer"] > error_threshold:
                breakdown = get_error_breakdown(
                    row["hypothesis_clean"], row["reference_clean"]
                )
                subs_list.append(breakdown["substitutions"])
                dels_list.append(breakdown["deletions"])
                ins_list.append(breakdown["insertions"])
                print(f"  Clip {row['clip_id']} (WER={row['wer']:.4f}): "
                      f"S={breakdown['substitutions']}, "
                      f"D={breakdown['deletions']}, "
                      f"I={breakdown['insertions']}")
            else:
                subs_list.append(None)
                dels_list.append(None)
                ins_list.append(None)

        results_df["substitutions"] = subs_list
        results_df["deletions"] = dels_list
        results_df["insertions"] = ins_list

        # Export results
        print("\nExporting Results...")
        os.makedirs("outputs", exist_ok=True)

        output_cols = [
            "clip_id", "topic", "reference_transcript", "model_transcript",
            "wer", "cer", "substitutions", "deletions", "insertions",
        ]
        results_out = results_df[output_cols]
        results_out.to_csv(output_paths["asr_results"], index=False,
                           encoding="utf-8-sig")
        print(f"ASR results saved to {output_paths['asr_results']}")

        # Print summary
        print("\nASR Evaluation Summary:")
        avg_wer = results_df["wer"].mean()
        avg_cer = results_df["cer"].mean()
        print(f"  Overall Average WER: {avg_wer:.4f}")
        print(f"  Overall Average CER: {avg_cer:.4f}")

        # Per-topic breakdown
        topic_summary = results_df.groupby("topic").agg(
            avg_wer=("wer", "mean"),
            avg_cer=("cer", "mean"),
            clip_count=("clip_id", "count"),
        ).round(4)
        print(f"\n  Per-Topic Breakdown:")
        print(topic_summary.to_string())

        high_error = (results_df["wer"] > error_threshold).sum()
        print(f"\n  Clips with WER > {error_threshold}: {high_error}/{len(results_df)}")

        # Log metrics to tracker
        tracker.log_metrics(run_id, {
            "avg_wer": avg_wer,
            "avg_cer": avg_cer,
            "high_error_clips": int(high_error),
        })
        tracker.end_run(run_id)
        tracker.print_summary(run_id)

    except Exception as e:
        tracker.end_run(run_id, status="failed")
        print(f"\n[FAIL] Pipeline failed: {e}")
        raise


if __name__ == "__main__":
    main()
