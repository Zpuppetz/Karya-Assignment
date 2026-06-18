
"""
Unified metrics module for both MT and ASR evaluation.

MT metrics (via sacrebleu):
    - BLEU: measures n-gram precision of translations
    - chrF: character-level F-score (more robust for morphologically rich languages)

ASR metrics (via jiwer):
    - WER: Word Error Rate
    - CER: Character Error Rate
    - Detailed error breakdown: substitutions, deletions, insertions
"""

import sacrebleu
from jiwer import wer, cer, process_words




def compute_bleu(hypothesis: str, reference: str) -> float:
    """
    Compute sentence-level BLEU score.

    Args:
        hypothesis: Model-generated translation.
        reference: Human reference translation.

    Returns:
        BLEU score (0-100 scale).
    """
    result = sacrebleu.sentence_bleu(hypothesis, [reference])
    return round(result.score, 2)


def compute_chrf(hypothesis: str, reference: str) -> float:
    """
    Compute sentence-level chrF score.

    Args:
        hypothesis: Model-generated translation.
        reference: Human reference translation.

    Returns:
        chrF score (0-100 scale).
    """
    result = sacrebleu.sentence_chrf(hypothesis, [reference])
    return round(result.score, 2)


def compute_corpus_bleu(hypotheses: list, references: list) -> float:
    """
    Compute corpus-level BLEU score across multiple sentences.

    Args:
        hypotheses: List of model-generated translations.
        references: List of human reference translations.

    Returns:
        Corpus BLEU score (0-100 scale).
    """
    result = sacrebleu.corpus_bleu(hypotheses, [references])
    return round(result.score, 2)


def compute_corpus_chrf(hypotheses: list, references: list) -> float:
    """
    Compute corpus-level chrF score across multiple sentences.

    Args:
        hypotheses: List of model-generated translations.
        references: List of human reference translations.

    Returns:
        Corpus chrF score (0-100 scale).
    """
    result = sacrebleu.corpus_chrf(hypotheses, [references])
    return round(result.score, 2)




def compute_wer(hypothesis: str, reference: str) -> float:
    """
    Compute Word Error Rate between hypothesis and reference.

    Args:
        hypothesis: Model transcription.
        reference: Ground truth transcript.

    Returns:
        WER as a float (0.0 = perfect, 1.0 = 100% error).
    """
    if not reference.strip():
        return 0.0 if not hypothesis.strip() else 1.0
    return round(wer(reference, hypothesis), 4)


def compute_cer(hypothesis: str, reference: str) -> float:
    """
    Compute Character Error Rate between hypothesis and reference.

    Args:
        hypothesis: Model transcription.
        reference: Ground truth transcript.

    Returns:
        CER as a float (0.0 = perfect, 1.0 = 100% error).
    """
    if not reference.strip():
        return 0.0 if not hypothesis.strip() else 1.0
    return round(cer(reference, hypothesis), 4)


def get_error_breakdown(hypothesis: str, reference: str) -> dict:
    """
    Get detailed word-level error breakdown for ASR results.

    Computes the number of:
        - Substitutions: words the model got wrong
        - Deletions: words the model missed
        - Insertions: words the model added that don't exist in reference

    Args:
        hypothesis: Model transcription.
        reference: Ground truth transcript.

    Returns:
        Dict with keys: substitutions, deletions, insertions, hits.
    """
    if not reference.strip():
        word_count = len(hypothesis.strip().split()) if hypothesis.strip() else 0
        return {
            "substitutions": 0,
            "deletions": 0,
            "insertions": word_count,
            "hits": 0,
        }

    output = process_words(reference, hypothesis)
    return {
        "substitutions": output.substitutions,
        "deletions": output.deletions,
        "insertions": output.insertions,
        "hits": output.hits,
    }
