"""Sanity-check that the clinical-BERT stack is installed and can reach the
Hugging Face Hub before running the (long) Colab pipeline.

Downloads and loads the BioBERT tokenizer as a smoke test — a fast way to
catch a broken `transformers` install or missing network/Hub access early,
rather than after the fine-tuning loop has already started.

Usage:
    python src/check_environment.py
"""

from transformers import AutoTokenizer

MODEL_NAME = "dmis-lab/biobert-base-cased-v1.1"


def main():
    print(f"Loading tokenizer for {MODEL_NAME}...")
    AutoTokenizer.from_pretrained(MODEL_NAME)
    print("Environment OK — transformers can reach the Hugging Face Hub.")


if __name__ == "__main__":
    main()
