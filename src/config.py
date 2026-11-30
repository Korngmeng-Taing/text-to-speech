"""Central configuration constants for the Khmer TTS project."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Pretrained baseline model (Model A) and optional local offline copy
BASE_MODEL_ID = "facebook/mms-tts-khm"
DEFAULT_BASELINE_MODEL_DIR = PROJECT_ROOT / "models" / "mms-tts-khm-baseline"

# Default local directory for the fine-tuned model (Model B)
DEFAULT_FINETUNED_MODEL_DIR = PROJECT_ROOT / "models" / "mms-tts-khm-finetuned"

# Dataset on Hugging Face (Ungated CC BY-SA 4.0 DDD Cambodia Khmer Speech subset, shards 000-159)
DATASET_ID = "KrorngAI/DDD-Cambodia-khmer-speech-dataset-parquet-000-159-en-translate"

# Required audio sample rate for MMS-TTS (VITS)
TARGET_SAMPLE_RATE = 16000

# Default Khmer ASR model for Character Error Rate (CER) evaluation
DEFAULT_ASR_MODEL_ID = "facebook/mms-1b-all"
DEFAULT_ASR_LANG = "khm"

# Sample Khmer sentences for testing and Streamlit quick-fill presets
SAMPLE_KHMER_SENTENCES = [
    "សួស្តីអ្នកទាំងអស់គ្នា។",
    "សូមស្វាគមន៍មកកាន់ប្រព័ន្ធបម្លែងអត្ថបទជាសំឡេងភាសាខ្មែរ។",
    "ថ្ងៃនេះអាកាសធាតុល្អណាស់ ហើយខ្ញុំចង់ទៅសិក្សានៅសាកលវិទ្យាល័យ។",
    "ប្រទេសកម្ពុជាមានវប្បធម៌ និងប្រពៃណីដ៏សម្បូរបែប។",
]
