
"""
Translates English sentences into Hindi using two HuggingFace models:
    - Model A: Helsinki-NLP/opus-mt-en-hi
    - Model B: facebook/nllb-200-distilled-600M

Provides a clean TranslationPipeline class that loads models, translates
batches, and returns results as a DataFrame.
"""

import torch
import pandas as pd
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    pipeline as hf_pipeline,
)
from tqdm import tqdm


class TranslationPipeline:
    """
    Modular translation pipeline supporting multiple models.

    Usage:
        pipe = TranslationPipeline()
        pipe.load_model("model_a", "Helsinki-NLP/opus-mt-en-hi")
        pipe.load_model("model_b", "facebook/nllb-200-distilled-600M",
                        tgt_lang="hin_Deva")
        results_df = pipe.run(dataset_df)
    """

    def __init__(self):
        self.models = {}
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Device: {self.device}")

    def load_model(
        self,
        model_key: str,
        model_name: str,
        label: str = None,
        tgt_lang: str = None,
    ):
        """
        Load a translation model from HuggingFace.

        Args:
            model_key: Internal key for this model (e.g., 'model_a').
            model_name: HuggingFace model identifier.
            label: Human-readable label for reports.
            tgt_lang: Target language code (required for NLLB models).
        """
        print(f"Loading {label or model_name}...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        model = model.to(self.device)

        self.models[model_key] = {
            "name": model_name,
            "label": label or model_name,
            "tokenizer": tokenizer,
            "model": model,
            "tgt_lang": tgt_lang,
        }
        print(f"{label or model_name} loaded")

    def translate(self, sentences: list, model_key: str) -> list:
        """
        Translate a list of sentences using the specified model.

        Args:
            sentences: List of English source sentences.
            model_key: Key of the loaded model to use.

        Returns:
            List of translated strings.
        """
        model_info = self.models[model_key]
        tokenizer = model_info["tokenizer"]
        model = model_info["model"]
        tgt_lang = model_info["tgt_lang"]

        translations = []
        for sentence in tqdm(sentences, desc=f"Translating ({model_info['label']})"):
            # For NLLB models, set the target language via forced_bos_token_id
            if tgt_lang and hasattr(tokenizer, "convert_tokens_to_ids"):
                tokenizer.src_lang = "eng_Latn"
                inputs = tokenizer(sentence, return_tensors="pt",
                                   padding=True, truncation=True,
                                   max_length=512).to(self.device)
                forced_bos = tokenizer.convert_tokens_to_ids(tgt_lang)
                outputs = model.generate(
                    **inputs,
                    forced_bos_token_id=forced_bos,
                    max_new_tokens=256,
                )
            else:
                # Standard model (e.g., Helsinki-NLP)
                inputs = tokenizer(sentence, return_tensors="pt",
                                   padding=True, truncation=True,
                                   max_length=512).to(self.device)
                outputs = model.generate(**inputs, max_new_tokens=256)

            translated = tokenizer.decode(outputs[0], skip_special_tokens=True)
            translations.append(translated)

        return translations

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Run all loaded models on the dataset and return results.

        Args:
            df: DataFrame with 'english' column containing source sentences.

        Returns:
            DataFrame with added columns for each model's translations.
        """
        sentences = df["english"].tolist()
        result_df = df.copy()

        for model_key, model_info in self.models.items():
            print(f"\nTranslating with {model_info['label']}...")
            translations = self.translate(sentences, model_key)
            result_df[f"{model_key}_translation"] = translations

        return result_df
