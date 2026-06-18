
"""
Handles loading and validation of datasets for MT and ASR evaluation.

Features:
    - Load and validate the MT evaluation CSV
    - Load FLEURS audio clips via HuggingFace datasets
    - DatasetRegistry for tracking dataset versions via content hashing
"""

import hashlib
import json
import os
from datetime import datetime, timezone

import pandas as pd




REQUIRED_MT_COLUMNS = ["sentence_id", "topic", "english", "reference_translation"]
VALID_TOPICS = ["Healthcare", "Agriculture", "General/News"]


def load_mt_dataset(path: str) -> pd.DataFrame:
    """
    Load and validate the Machine Translation evaluation dataset.

    Validates:
        - File exists and is readable
        - Required columns are present
        - No missing values
        - Exactly 15 rows, 5 per topic
        - Topics match expected values

    Args:
        path: Path to the MT eval CSV file.

    Returns:
        Validated pandas DataFrame.

    Raises:
        FileNotFoundError: If the CSV file doesn't exist.
        ValueError: If validation fails.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"MT dataset not found at: {path}")

    df = pd.read_csv(path)

    # Check required columns
    missing_cols = [c for c in REQUIRED_MT_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    # Check for missing values
    null_counts = df[REQUIRED_MT_COLUMNS].isnull().sum()
    if null_counts.any():
        bad_cols = null_counts[null_counts > 0].to_dict()
        raise ValueError(f"Missing values found: {bad_cols}")

    # Check row count
    if len(df) != 15:
        raise ValueError(f"Expected 15 sentences, found {len(df)}")

    # Check topics
    invalid_topics = set(df["topic"].unique()) - set(VALID_TOPICS)
    if invalid_topics:
        raise ValueError(f"Invalid topics found: {invalid_topics}")

    # Check 5 sentences per topic
    topic_counts = df["topic"].value_counts().to_dict()
    for topic in VALID_TOPICS:
        count = topic_counts.get(topic, 0)
        if count != 5:
            raise ValueError(
                f"Expected 5 sentences for '{topic}', found {count}"
            )

    print(f"MT dataset loaded and validated: {len(df)} sentences, "
          f"{df['topic'].nunique()} topics")
    return df




def load_fleurs_dataset(
    language_code: str = "hi_in",
    split: str = "test",
    n_complex: int = 5,
    n_casual: int = 5,
) -> pd.DataFrame:
    """
    Load audio clips from the Google FLEURS dataset via HuggingFace.

    Selects clips from two categories:
        - Complex: topic IDs associated with technical/textbook content
        - Casual: topic IDs associated with everyday conversation

    Uses manual audio decoding with soundfile to avoid torchcodec/FFmpeg
    dependency on Windows.

    Args:
        language_code: FLEURS language identifier (e.g., 'hi_in' for Hindi).
        split: Dataset split to use ('test', 'train', 'validation').
        n_complex: Number of complex-topic clips to select.
        n_casual: Number of casual/everyday clips to select.

    Returns:
        DataFrame with columns: clip_id, topic, audio, sampling_rate,
        reference_transcript.
    """
    import io
    import numpy as np
    import soundfile as sf
    from datasets import load_dataset, Audio

    print(f"Loading FLEURS dataset ({language_code}, split={split})...")

    # Load WITHOUT audio decoding to avoid torchcodec dependency
    ds = load_dataset("google/fleurs", language_code, split=split)
    ds = ds.cast_column("audio", Audio(decode=False))

    # FLEURS topic categories — we classify by numeric topic ID
    # In FLEURS, each sample has a 'topic_id' (int) field
    # Lower topic_ids tend to be academic/technical, higher ones everyday
    complex_samples = []
    casual_samples = []

    for i in range(len(ds)):
        sample = ds[i]
        # Use 'topic_id' if available, else fall back to index-based split
        topic_id = sample.get("topic_id", None)

        if topic_id is not None:
            # FLEURS topic IDs: lower = more formal/academic, higher = casual
            if topic_id <= 5:
                complex_samples.append((i, sample, "Complex"))
            else:
                casual_samples.append((i, sample, "Casual"))
        else:
            # Fallback: first half complex, second half casual
            if i < len(ds) // 2:
                complex_samples.append((i, sample, "Complex"))
            else:
                casual_samples.append((i, sample, "Casual"))

    # If we don't have enough in either category, rebalance
    if len(complex_samples) < n_complex or len(casual_samples) < n_casual:
        print("  Warning: Not enough clips per category, using index-based split.")
        all_indices = list(range(len(ds)))
        mid = len(all_indices) // 2
        complex_samples = [(i, ds[i], "Complex") for i in all_indices[:mid]]
        casual_samples = [(i, ds[i], "Casual") for i in all_indices[mid:]]

    # Select the required number of clips
    selected_complex = complex_samples[:n_complex]
    selected_casual = casual_samples[:n_casual]
    selected = selected_complex + selected_casual

    records = []
    target_sr = 16000  # Whisper expects 16kHz

    for idx, sample, topic in selected:
        # Manually decode audio bytes using soundfile
        audio_data = sample["audio"]
        audio_bytes = audio_data.get("bytes", None)
        audio_path = audio_data.get("path", None)

        if audio_bytes is not None:
            # Decode from bytes
            audio_array, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
        elif audio_path is not None:
            # Decode from file path
            audio_array, sr = sf.read(audio_path, dtype="float32")
        else:
            print(f"  Warning: Skipping clip {idx}: no audio data")
            continue

        # Convert stereo to mono if needed
        if len(audio_array.shape) > 1:
            audio_array = np.mean(audio_array, axis=1)

        # Resample to 16kHz if needed (simple linear interpolation)
        if sr != target_sr:
            duration = len(audio_array) / sr
            target_len = int(duration * target_sr)
            audio_array = np.interp(
                np.linspace(0, len(audio_array) - 1, target_len),
                np.arange(len(audio_array)),
                audio_array,
            ).astype(np.float32)
            sr = target_sr

        records.append({
            "clip_id": sample.get("id", idx),
            "topic": topic,
            "audio": audio_array,
            "sampling_rate": sr,
            "reference_transcript": sample.get("transcription", ""),
        })

    df = pd.DataFrame(records)
    print(f"FLEURS dataset loaded: {len(df)} clips "
          f"({n_complex} complex, {n_casual} casual)")
    return df




class DatasetRegistry:
    """
    Registry for tracking datasets by name, path, and content hash.

    Maintains a JSON file recording each dataset's metadata so we can
    detect changes across pipeline runs.
    """

    def __init__(self, registry_path: str = "tracking/datasets.json"):
        self.registry_path = registry_path
        self._ensure_dir()
        self.registry = self._load()

    def _ensure_dir(self):
        os.makedirs(os.path.dirname(self.registry_path), exist_ok=True)

    def _load(self) -> dict:
        if os.path.exists(self.registry_path):
            with open(self.registry_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def _save(self):
        with open(self.registry_path, "w", encoding="utf-8") as f:
            json.dump(self.registry, f, indent=2, default=str)

    @staticmethod
    def compute_hash(path: str) -> str:
        """Compute SHA-256 hash of a file's contents."""
        sha = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha.update(chunk)
        return sha.hexdigest()

    def register(self, name: str, path: str, version: str = "1.0") -> dict:
        """
        Register or update a dataset in the registry.

        Args:
            name: Logical dataset name (e.g., 'mt_eval_set').
            path: File path to the dataset.
            version: Version label.

        Returns:
            Dataset metadata dict.
        """
        content_hash = self.compute_hash(path)
        entry = {
            "name": name,
            "path": os.path.abspath(path),
            "version": version,
            "content_hash": content_hash,
            "row_count": len(pd.read_csv(path)) if path.endswith(".csv") else None,
            "registered_at": datetime.now(timezone.utc).isoformat(),
        }
        self.registry[name] = entry
        self._save()
        print(f"Dataset registered: '{name}' (hash: {content_hash[:12]}...)")
        return entry

    def has_changed(self, name: str) -> bool:
        """Check if a registered dataset's content has changed since last registration."""
        if name not in self.registry:
            return True
        entry = self.registry[name]
        current_hash = self.compute_hash(entry["path"])
        return current_hash != entry["content_hash"]

    def list_datasets(self) -> list:
        """Return list of all registered datasets."""
        return list(self.registry.values())
