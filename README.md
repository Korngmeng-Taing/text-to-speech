# Khmer Text-to-Speech Using Pretrained MMS-TTS & Fine-Tuning

**Group 5, FIE** — Taing Korngmeng, Sroeun Bunnarith, Sor Raksmey

A complete end-to-end Khmer Text-to-Speech (TTS) project built around Meta's **`facebook/mms-tts-khm`** (VITS architecture), single-speaker fine-tuning on the **DDD Cambodia Khmer Speech Dataset**, objective/subjective evaluation (**CER**, **Inference Time / RTF**, **Blind MOS**), and a **Dockerized Streamlit web application**.

---

## Project Structure

```text
.
├── app.py                              # Streamlit web UI (Model A, Model B, Side-by-Side)
├── Dockerfile                          # Production container image for the Streamlit app
├── docker-compose.yml                  # Mounts ./models and caches Hugging Face weights
├── requirements.txt                    # Lean inference + Streamlit dependencies
├── requirements-dev.txt                # Preprocessing, evaluation, and testing dependencies
├── IMPLEMENTATION_PLAN.md              # Phase-by-phase plan and team task breakdown
├── colab/
│   ├── finetune_mms_tts_khm.ipynb      # Google Colab GPU fine-tuning notebook
│   └── finetune_khm_config.json        # VITS/MMS fine-tuning hyperparameters
├── src/
│   ├── config.py                       # Model IDs, sample rate (16 kHz), sample sentences
│   ├── text_utils.py                   # Khmer NFC normalization, zero-width space & vocab checks
│   ├── tts_engine.py                   # VitsModel inference wrapper & WAV serialization
│   ├── preprocess_dataset.py           # DDD dataset streaming, speaker filtering & cleaning
│   └── evaluate.py                     # Model A vs Model B CER, latency, and blind MOS tools
└── tests/
    ├── test_text_utils.py
    └── test_tts_and_eval.py
```

---

## Quickstart

### 1. Local Environment Setup
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
pytest -v
```

### 2. Inspect & Prepare Single-Speaker Dataset (DDD Cambodia)
By default, this project uses the **ungated** CC BY-SA 4.0 DDD Cambodia subset [`KrorngAI/DDD-Cambodia-khmer-speech-dataset-parquet-000-159-en-translate`](https://huggingface.co/datasets/KrorngAI/DDD-Cambodia-khmer-speech-dataset-parquet-000-159-en-translate) (60,000 rows; no approval or Hugging Face login required — remember to attribute Digital Divide Data Cambodia in reports).

*(If you switch `--dataset-id` to the gated `Digital-Divide-Data/khmer-speech-dataset`, accept its terms on Hugging Face and run `hf auth login` first.)*

Stream speaker IDs without downloading the full 727-hour corpus:
```bash
python -m src.preprocess_dataset --inspect-speakers --scan-limit 10000
```

*(You can also preprocess local audio clips via `--local-metadata path/to/metadata.csv`.)*

Extract, convert to 16 kHz mono WAV, clean transcripts, and split (80/10/10) for your chosen speaker:
```bash
python -m src.preprocess_dataset --speaker-id <SPEAKER_ID> --max-samples 200 --output-dir data/processed
```
This produces `data/processed/train.csv`, `validation.csv`, `test.csv`, `hf_dataset/`, and `hf_parquet/` (ready to upload to Google Colab).

### 3. Fine-Tune on Google Colab GPU
Open [colab/finetune_mms_tts_khm.ipynb](colab/finetune_mms_tts_khm.ipynb) in Google Colab with a GPU runtime (T4/L4).  
The notebook:
1. Installs `ylacombe/finetune-hf-vits` and compiles `monotonic_align`.
2. Converts `facebook/mms-tts-khm` with discriminator weights via `convert_original_discriminator_checkpoint.py --language_code khm`.
3. Fine-tunes on your single-speaker dataset and exports `mms-tts-khm-finetuned.zip`.

Extract the downloaded fine-tuned checkpoint into:
```text
models/mms-tts-khm-finetuned/
```

### 4. Evaluate & Compare (Model A vs Model B)
Run inference latency + Khmer ASR Character Error Rate (CER) + blind MOS sheet generation on the held-out test split:
```bash
python -m src.evaluate \
  --model-a facebook/mms-tts-khm \
  --model-b models/mms-tts-khm-finetuned \
  --test-csv data/processed/test.csv \
  --output-dir eval_outputs
```
After Khmer speakers fill in ratings (1–5) in `eval_outputs/mos_listening_sheet.csv`, compute final MOS scores:
```bash
python -m src.evaluate \
  --score-mos eval_outputs/mos_listening_sheet.csv \
  --answer-key eval_outputs/mos_answer_key.json
```

### 5. Run the Streamlit Web App

**Locally:**
```bash
streamlit run app.py
```

**With Docker:**
```bash
docker compose up --build
```
Then open `http://localhost:8501`. The `./models` folder is volume-mounted into `/app/models`, so adding or updating `models/mms-tts-khm-finetuned` does not require rebuilding the image.
