
"""
Provides text normalization functions for fair metric evaluation.

Handles common data quirks:
    - Extra whitespace and newlines
    - Unicode normalization (NFC)
    - Punctuation stripping
    - Case normalization
    - Number formatting
    - Hindi-specific diacritics (Devanagari)
"""

import re
import unicodedata


def normalize_unicode(text: str) -> str:
    """Apply NFC Unicode normalization to ensure consistent character representation."""
    return unicodedata.normalize("NFC", text)


def strip_extra_whitespace(text: str) -> str:
    """Collapse multiple spaces/tabs/newlines into single spaces and strip edges."""
    return re.sub(r"\s+", " ", text).strip()


def remove_punctuation(text: str, keep_apostrophes: bool = False) -> str:
    """
    Remove punctuation characters from text.

    Args:
        text: Input text.
        keep_apostrophes: If True, preserve apostrophes (useful for English contractions).

    Returns:
        Text with punctuation removed.
    """
    if keep_apostrophes:
        # Remove all punctuation except apostrophes
        return re.sub(r"[^\w\s']", "", text)
    # Remove all punctuation (Unicode-aware)
    return re.sub(r"[^\w\s]", "", text)


def normalize_numbers(text: str) -> str:
    """
    Normalize Devanagari numerals (०-९) to ASCII digits (0-9).
    This prevents scoring penalties from numeral script mismatches.
    """
    devanagari_digits = "०१२३४५६७८९"
    for i, dev_digit in enumerate(devanagari_digits):
        text = text.replace(dev_digit, str(i))
    return text


def remove_diacritics_hindi(text: str) -> str:
    """
    Optionally remove nukta and other rare diacritical marks in Hindi
    that can cause false mismatches. Preserves core matras (vowel signs).
    """
    # Remove nukta (U+093C) which is sometimes inconsistently applied
    text = text.replace("\u093C", "")
    return text


def clean_for_bleu(text: str) -> str:
    """
    Prepare text for BLEU/chrF evaluation.

    Applies a conservative cleaning pipeline:
        1. Unicode normalize
        2. Normalize Devanagari numerals
        3. Strip extra whitespace
        4. Lowercase (for case-insensitive BLEU)

    Note: Punctuation is NOT removed for BLEU/chrF — sacrebleu handles
    tokenization internally and expects natural punctuation.
    """
    text = normalize_unicode(text)
    text = normalize_numbers(text)
    text = strip_extra_whitespace(text)
    text = text.lower()
    return text


def clean_for_wer(text: str) -> str:
    """
    Prepare text for WER/CER evaluation.

    Applies aggressive cleaning:
        1. Unicode normalize
        2. Normalize Devanagari numerals
        3. Remove punctuation
        4. Remove Hindi nukta
        5. Lowercase
        6. Strip extra whitespace

    WER is word-level, so punctuation must be removed to avoid
    inflating error rates with cosmetic differences.
    """
    text = normalize_unicode(text)
    text = normalize_numbers(text)
    text = remove_punctuation(text)
    text = remove_diacritics_hindi(text)
    text = text.lower()
    text = strip_extra_whitespace(text)
    return text


def normalize_text(text: str, mode: str = "general") -> str:
    """
    Master text normalization function.

    Args:
        text: Input text string.
        mode: One of 'general', 'bleu', 'wer'.
            - 'general': Light cleaning (unicode + whitespace).
            - 'bleu': Cleaning suited for BLEU/chrF metrics.
            - 'wer': Aggressive cleaning suited for WER/CER metrics.

    Returns:
        Cleaned text string.
    """
    if not isinstance(text, str):
        return ""

    if mode == "bleu":
        return clean_for_bleu(text)
    elif mode == "wer":
        return clean_for_wer(text)
    else:
        # General / light cleaning
        text = normalize_unicode(text)
        text = strip_extra_whitespace(text)
        return text
