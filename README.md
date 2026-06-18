# Karya Evaluation Pipeline

Automated evaluation pipeline for Machine Translation (English → Hindi) and Speech-to-Text (ASR) models, with dataset tracking and subscription support.

## Quick Start

```bash
pip install -r requirements.txt
python mt_eval.py
python asr_eval.py
```

## Project Structure

```
├── config/pipeline_config.yaml   # Pipeline configuration
├── data/mt_eval_set.csv          # MT evaluation dataset (15 sentences)
├── pipeline/                     # Modular pipeline components
│   ├── dataset.py                # Dataset loading & registry
│   ├── tracker.py                # Run tracking & subscriptions
│   ├── text_cleaner.py           # Text normalization
│   ├── metrics.py                # BLEU, chrF, WER, CER
│   ├── mt_pipeline.py            # Translation pipeline
│   └── asr_pipeline.py           # ASR pipeline
├── mt_eval.py                    # Part 1: MT evaluation
├── asr_eval.py                   # Part 2: ASR evaluation
├── run_pipeline.py               # Unified runner with CLI options
├── visualize_results.py          # Generate result charts
├── outputs/                      # Generated result CSVs + charts
└── tracking/                     # Run history & dataset registry
```

## Pipeline Features

- **Modular design**: Each stage (load → translate/transcribe → clean → evaluate → export) is independent and composable.
- **Dataset tracking**: Datasets are registered with content hashes for version tracking.
- **Subscription support**: Subscribe pipelines to datasets — changes are auto-detected on re-run.
- **Configurable**: All models, languages, and paths are driven by `config/pipeline_config.yaml`.
- **Visualizations**: Generate publication-quality comparison charts with `python visualize_results.py`.

## Unified Runner

```bash
python run_pipeline.py                      # Run both pipelines
python run_pipeline.py --mt-only            # MT only
python run_pipeline.py --asr-only           # ASR only
python run_pipeline.py --check-subscriptions # Re-run if data changed
python run_pipeline.py --dashboard          # View run history
```

## Visualizations

After running both pipelines, generate charts:
```bash
python visualize_results.py
```
This creates:
- `outputs/mt_comparison.png` — BLEU & chrF scores by topic and model
- `outputs/asr_error_analysis.png` — WER per clip + error breakdown (S/D/I)

## Models Used

| Pipeline | Model | Source |
|----------|-------|--------|
| MT (Model A) | Helsinki-NLP/opus-mt-en-hi | HuggingFace |
| MT (Model B) | facebook/nllb-200-distilled-600M | HuggingFace |
| ASR | openai/whisper-small | HuggingFace |

## Metrics

- **MT**: BLEU and chrF (via sacrebleu)
- **ASR**: WER and CER (via jiwer), with S/D/I breakdown for WER > 0.3

## Results Summary

### Machine Translation
| Model | Corpus BLEU | Corpus chrF |
|-------|-------------|-------------|
| Helsinki-NLP (Opus-MT) | 20.95 | 48.31 |
| Facebook NLLB-200 | **51.33** | **74.13** |

### Speech-to-Text
| Metric | Complex | Casual | Overall |
|--------|---------|--------|---------|
| Avg WER | 0.4617 | 0.4977 | 0.4797 |
| Avg CER | 0.1768 | 0.2049 | 0.1908 |
