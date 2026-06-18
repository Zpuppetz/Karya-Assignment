# Write-Up

## 1. Data Insight: Topic-Level Performance Differences

### Machine Translation

When breaking down results by topic instead of looking at a single overall average, significant performance gaps emerged:

- **Healthcare** (BLEU: Helsinki=31.69, NLLB=39.14): Both models performed moderately, but Helsinki-NLP actually performed better here relative to its other topics. Domain-specific medical terms ("vaccination drive", "medication") are reasonably covered.
- **Agriculture** (BLEU: Helsinki=9.83, NLLB=50.71): The biggest gap between models. Helsinki-NLP scored extremely poorly (9.83 BLEU) on agriculture sentences, while NLLB handled them well. Compound Hindi terms like "drip irrigation systems" (ड्रिप सिंचाई प्रणालियों) were paraphrased very differently by Helsinki-NLP.
- **General/News** (BLEU: Helsinki=22.03, NLLB=51.44): Both models perform best here since news-like parallel corpora are abundant in training data.
- **NLLB vs Helsinki-NLP**: NLLB (Corpus BLEU: 51.33) dramatically outperformed Helsinki-NLP (Corpus BLEU: 20.95) — nearly 2.5x better overall. This is expected given NLLB's 600M parameter count and massively multilingual training.
- **chrF vs BLEU**: chrF scores are consistently higher than BLEU across all topics (e.g., NLLB Overall: 74.13 chrF vs 51.33 BLEU). This is expected for morphologically rich languages like Hindi — chrF captures partial word matches that BLEU misses.

### ASR (Speech-to-Text)

- **Overall**: Average WER of 0.4797 and CER of 0.1908 — showing that nearly half the words were incorrect but character-level accuracy was much better.
- **Complex vs Casual**: Complex topics had slightly lower WER (0.4617) than Casual (0.4977), which was unexpected. This may be because the complex topic clips happened to have clearer audio or slower speech.
- **WER vs CER gap**: The large gap between WER (0.48) and CER (0.19) tells us that many "errors" at the word level are minor character-level differences — a missing matra, a different transliteration of a vowel, or an extra space. The model understands the content but makes small surface-level mistakes.
- All 10 clips had WER > 0.3, triggering detailed error breakdowns. Substitutions were the dominant error type, with very few deletions, indicating the model attempts transcription of every word but often gets the exact form wrong.

**Key takeaway**: A single overall average masks significant topic-level variance. Breaking results down by topic reveals where models genuinely struggle (Helsinki-NLP on Agriculture) vs. where they perform well — critical information for deciding where human post-editing or domain-specific fine-tuning would have the most impact.

## 2. Data Quirks: Text Formatting Issues

Specific formatting issues found during this evaluation that can unfairly inflate error metrics if not cleaned:

- **Devanagari vs. ASCII numerals**: Hindi text may use Devanagari digits (०, १, २) while models output ASCII digits (0, 1, 2). Without normalizing, "२" ≠ "2" causes false mismatches. Our `normalize_numbers()` function handles this.
- **Punctuation mismatches**: Reference translations include "।" (Devanagari danda) while models may output "." (period) or no punctuation at all. For WER computation, all punctuation is stripped.
- **Nukta inconsistency**: The nukta diacritic (ज़ vs. ज) is inconsistently applied across different Hindi sources. Some models produce ज़रूरत while references have जरूरत — both are acceptable in common usage. Our cleaner removes nukta marks.
- **Unicode normalization**: The same Devanagari character can be represented in multiple ways (composed vs. decomposed forms). NFC normalization is applied before any comparison.
- **Extra whitespace and newlines**: Model outputs sometimes include trailing spaces, double spaces, or newline characters that inflate word counts for WER.
- **Casing (for English source)**: English source sentences may differ in casing (e.g., "The" vs. "the"), which affects BLEU if not lowercased.
- **Transliteration differences**: Words like "metro" may appear in Devanagari transliteration (मेट्रो) in one source but in Latin script in another.

## 3. Pipeline Design: Scaling to 10 Languages Monthly

To run this exact pipeline monthly across 10 languages for a client:

- **Config-driven architecture**: Our `pipeline_config.yaml` is the single source of truth. To add a new language, duplicate the config with the appropriate language codes (Helsinki-NLP model, NLLB code, FLEURS code, Whisper language). No code changes required.
- **Dataset subscriptions**: The `SubscriptionManager` detects when the evaluation dataset changes (via content hashing) and auto-triggers the affected pipeline. Monthly dataset updates automatically kick off re-evaluation via `python run_pipeline.py --check-subscriptions`.
- **Run tracking**: Every pipeline run is logged with a unique ID, parameters, metrics, and timestamp in `tracking/runs.json`. This provides a full audit trail across months and languages — easy to compare performance trends or detect regressions.
- **Modular pipeline**: Each stage (load → translate/transcribe → clean → evaluate → export) is an independent module. If a client needs a different ASR model or metric, only one module changes.
- **Automation-ready**: The `run_pipeline.py` CLI with `--mt-only`, `--asr-only`, and `--check-subscriptions` flags can be wrapped in a cron job, GitHub Actions workflow, or Airflow DAG. A simple loop over language configs executes all 10 languages.
- **Containerization**: Adding a `Dockerfile` with `pip install -r requirements.txt` ensures reproducible environments across machines. GPU support via NVIDIA base images would dramatically speed up Whisper inference (from ~80 min to ~2 min for 10 clips).
- **Results aggregation**: Per-run metrics in `tracking/runs.json` make it straightforward to build a cross-language dashboard or generate monthly client reports automatically.
