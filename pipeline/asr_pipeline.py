
"""
Transcribes audio clips using OpenAI Whisper and computes ASR metrics.

Uses the HuggingFace transformers pipeline for Whisper inference,
supporting both GPU and CPU execution.
"""

import torch
import pandas as pd
from transformers import pipeline as hf_pipeline
from tqdm import tqdm


class ASRPipeline:
    """
    Automatic Speech Recognition pipeline using Whisper.

    Usage:
        asr = ASRPipeline(model_name="openai/whisper-small")
        asr.load_model()
        results_df = asr.run(dataset_df)
    """

    def __init__(self, model_name: str = "openai/whisper-small",
                 label: str = "OpenAI Whisper Small",
                 language: str = "hi"):
        self.model_name = model_name
        self.label = label
        self.language = language
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.pipe = None

    def load_model(self):
        """Load the Whisper model via HuggingFace pipeline."""
        print(f"Loading {self.label} (device: {self.device})...")
        self.pipe = hf_pipeline(
            "automatic-speech-recognition",
            model=self.model_name,
            device=self.device,
            torch_dtype=self.torch_dtype,
        )
        print(f"{self.label} loaded")

    def transcribe(self, audio_array, sampling_rate: int) -> str:
        """
        Transcribe a single audio clip.

        Args:
            audio_array: Numpy array of audio samples.
            sampling_rate: Audio sampling rate in Hz.

        Returns:
            Transcribed text string.
        """
        if self.pipe is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        # Whisper expects a dict with 'array' and 'sampling_rate'
        audio_input = {
            "array": audio_array,
            "sampling_rate": sampling_rate,
        }
        result = self.pipe(
            audio_input,
            generate_kwargs={"language": self.language},
        )
        return result["text"].strip()

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transcribe all audio clips in the dataset.

        Args:
            df: DataFrame with 'audio' (numpy array) and
                'sampling_rate' columns.

        Returns:
            DataFrame with added 'model_transcript' column.
        """
        print(f"\nTranscribing {len(df)} clips with {self.label}...")
        transcripts = []

        for _, row in tqdm(df.iterrows(), total=len(df),
                           desc="Transcribing"):
            transcript = self.transcribe(row["audio"], row["sampling_rate"])
            transcripts.append(transcript)

        result_df = df.copy()
        result_df["model_transcript"] = transcripts
        return result_df
