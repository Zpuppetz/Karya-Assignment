
"""
Generates publication-quality visualizations of MT and ASR evaluation results.

Creates:
    - outputs/mt_comparison.png: Side-by-side BLEU/chrF comparison by topic
    - outputs/asr_error_analysis.png: WER/CER breakdown + error type analysis

Usage:
    python visualize_results.py
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving files


def plot_mt_results():
    """Generate MT evaluation comparison chart."""
    summary = pd.read_csv("outputs/mt_summary.csv")

    # Filter out "Overall" for per-topic chart
    topics_df = summary[summary["topic"] != "Overall"]
    overall_df = summary[summary["topic"] == "Overall"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Machine Translation Evaluation: English to Hindi",
                 fontsize=14, fontweight="bold", y=1.02)

    # --- BLEU Chart ---
    ax1 = axes[0]
    topics = topics_df["topic"].unique()
    x = range(len(topics))
    width = 0.35

    helsinki_bleu = topics_df[topics_df["model"].str.contains("Helsinki")]["corpus_bleu"].values
    nllb_bleu = topics_df[topics_df["model"].str.contains("NLLB")]["corpus_bleu"].values

    bars1 = ax1.bar([i - width/2 for i in x], helsinki_bleu, width,
                     label="Helsinki-NLP", color="#e74c3c", alpha=0.85)
    bars2 = ax1.bar([i + width/2 for i in x], nllb_bleu, width,
                     label="NLLB-200", color="#3498db", alpha=0.85)

    ax1.set_xlabel("Topic")
    ax1.set_ylabel("Corpus BLEU Score")
    ax1.set_title("BLEU Score by Topic")
    ax1.set_xticks(x)
    ax1.set_xticklabels(topics, fontsize=9)
    ax1.legend()
    ax1.set_ylim(0, 100)
    ax1.grid(axis="y", alpha=0.3)

    # Add value labels
    for bar in bars1:
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                 f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=8)
    for bar in bars2:
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                 f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=8)

    # --- chrF Chart ---
    ax2 = axes[1]
    helsinki_chrf = topics_df[topics_df["model"].str.contains("Helsinki")]["corpus_chrf"].values
    nllb_chrf = topics_df[topics_df["model"].str.contains("NLLB")]["corpus_chrf"].values

    bars3 = ax2.bar([i - width/2 for i in x], helsinki_chrf, width,
                     label="Helsinki-NLP", color="#e74c3c", alpha=0.85)
    bars4 = ax2.bar([i + width/2 for i in x], nllb_chrf, width,
                     label="NLLB-200", color="#3498db", alpha=0.85)

    ax2.set_xlabel("Topic")
    ax2.set_ylabel("Corpus chrF Score")
    ax2.set_title("chrF Score by Topic")
    ax2.set_xticks(x)
    ax2.set_xticklabels(topics, fontsize=9)
    ax2.legend()
    ax2.set_ylim(0, 100)
    ax2.grid(axis="y", alpha=0.3)

    for bar in bars3:
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                 f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=8)
    for bar in bars4:
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                 f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=8)

    # Add overall scores as text annotation
    for model_label, df_row in overall_df.iterrows():
        pass  # Overall is shown in summary table

    plt.tight_layout()
    plt.savefig("outputs/mt_comparison.png", dpi=150, bbox_inches="tight")
    print("Saved outputs/mt_comparison.png")
    plt.close()


def plot_asr_results():
    """Generate ASR evaluation charts."""
    results = pd.read_csv("outputs/asr_results.csv")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("ASR Evaluation: Hindi Speech-to-Text (Whisper Small)",
                 fontsize=14, fontweight="bold", y=1.02)

    # --- WER/CER per clip ---
    ax1 = axes[0]
    clip_ids = [str(cid) for cid in results["clip_id"]]
    colors = ["#e74c3c" if t == "Complex" else "#3498db" for t in results["topic"]]

    bars = ax1.bar(range(len(clip_ids)), results["wer"], color=colors, alpha=0.85)
    ax1.axhline(y=0.3, color="#e67e22", linestyle="--", linewidth=1.5,
                label="WER = 0.3 threshold")
    ax1.axhline(y=results["wer"].mean(), color="#2ecc71", linestyle="-.",
                linewidth=1.5, label=f"Mean WER = {results['wer'].mean():.3f}")

    ax1.set_xlabel("Clip ID")
    ax1.set_ylabel("Word Error Rate (WER)")
    ax1.set_title("WER per Audio Clip")
    ax1.set_xticks(range(len(clip_ids)))
    ax1.set_xticklabels(clip_ids, fontsize=8, rotation=45)
    ax1.legend(fontsize=8)
    ax1.set_ylim(0, 1.0)
    ax1.grid(axis="y", alpha=0.3)

    # Add topic legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#e74c3c", alpha=0.85, label="Complex"),
        Patch(facecolor="#3498db", alpha=0.85, label="Casual"),
    ]
    ax1.legend(handles=legend_elements + ax1.get_legend_handles_labels()[0][-2:],
               fontsize=8, loc="upper left")

    # --- Error breakdown for high-WER clips ---
    ax2 = axes[1]
    high_wer = results[results["wer"] > 0.3].copy()

    if not high_wer.empty and "substitutions" in high_wer.columns:
        high_wer = high_wer.dropna(subset=["substitutions"])
        clip_labels = [str(cid) for cid in high_wer["clip_id"]]
        x = range(len(clip_labels))

        subs = high_wer["substitutions"].values
        dels = high_wer["deletions"].values
        ins = high_wer["insertions"].values

        ax2.bar(x, subs, label="Substitutions", color="#e74c3c", alpha=0.85)
        ax2.bar(x, dels, bottom=subs, label="Deletions", color="#f39c12", alpha=0.85)
        ax2.bar(x, ins, bottom=subs + dels, label="Insertions",
                color="#9b59b6", alpha=0.85)

        ax2.set_xlabel("Clip ID")
        ax2.set_ylabel("Error Count")
        ax2.set_title("Error Breakdown (WER > 0.3)")
        ax2.set_xticks(x)
        ax2.set_xticklabels(clip_labels, fontsize=8, rotation=45)
        ax2.legend(fontsize=9)
        ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig("outputs/asr_error_analysis.png", dpi=150, bbox_inches="tight")
    print("Saved outputs/asr_error_analysis.png")
    plt.close()


def main():
    print("Generating Result Visualizations...")

    if not os.path.exists("outputs/mt_summary.csv"):
        print("Warning: MT results not found. Run mt_eval.py first.")
        return

    if not os.path.exists("outputs/asr_results.csv"):
        print("Warning: ASR results not found. Run asr_eval.py first.")
        return

    plot_mt_results()
    plot_asr_results()

    print("\nDone! Charts saved to outputs/ directory.")


if __name__ == "__main__":
    main()
