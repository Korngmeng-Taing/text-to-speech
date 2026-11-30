# End-to-End Methodology: Khmer Text-to-Speech (MMS-TTS / VITS)

This document describes the complete end-to-end engineering and machine learning methodology used in the **Khmer Text-to-Speech (`facebook/mms-tts-khm`)** project—covering data preparation, Khmer linguistic normalization, VITS GAN fine-tuning, inference chunking, serving, quantitative/human evaluation, and verification.

---

## 1. Project Objective & Experimental Design

The goal of this system is to synthesize natural, intelligible **16 kHz Khmer speech** from arbitrary Khmer text while comparing two models under identical normalization and evaluation protocols:

1. **Model A (Baseline):** Meta’s pretrained [`facebook/mms-tts-khm`](https://huggingface.co/facebook/mms-tts-khm) checkpoint (~46.7M parameters, inference-only).
2. **Model B (Fine-Tuned):** Model A initialized with VITS discriminator weights and fine-tuned on clean, single-speaker utterances from the **DDD Cambodia Khmer Speech Dataset** to adapt timbre, phrasing, and pronunciation to a consistent Cambodian speaker.

```mermaid
flowchart TD
    A["Raw Hugging Face Corpus<br/>(60,000 Khmer Speech Rows)"] --> B["Single-Speaker Selection<br/>& Audio Quality Gates"]
    B --> C["Khmer Unicode &<br/>Number Normalization"]
    C --> D["80 / 10 / 10 Split<br/>(Parquet + Held-Out test.csv)"]
    D --> E["Discriminator Restoration<br/>(facebook/mms-tts-khm + D_100000.pth)"]
    E --> F["VITS GAN Fine-Tuning<br/>(Colab Tesla T4, FP16)"]
    F --> G["Model B Checkpoint<br/>(models/mms-tts-khm-finetuned)"]

    H["User Khmer Text"] --> I["clean_khmer_text()<br/>+ normalize_khmer_numbers()"]
    I --> J["split_khmer_sentences()<br/>(។ / max_chars=220)"]
    J --> K["KhmerTTSEngine<br/>(Model A / Model B)"]
    G --> K
    K --> L["16-bit PCM WAV + Metrics"]
    L --> M["Streamlit + Docker UI<br/>(Compare & Blind MOS Tabs)"]
    L --> N["Evaluation Pipeline<br/>(RTF + MMS-1B ASR CER + Blind MOS)"]
```

---

## 2. Model Architecture (MMS-TTS / VITS)

`facebook/mms-tts-khm` is built on **VITS** (*Variational Inference with adversarial learning for end-to-end Text-to-Speech*), an end-to-end single-stage acoustic model and neural vocoder operating at `sampling_rate = 16000` Hz with `vocab_size = 74`.

Key architectural blocks verified from the model configuration (`VitsConfig`):

| Component | Configuration Details | Role in Synthesis / Training |
| --- | --- | --- |
| **Text Encoder (Prior)** | `hidden_size = 192`, `ffn_dim = 768`, `num_hidden_layers = 6`, `num_attention_heads = 2` | Encodes normalized Khmer character IDs into linguistic hidden states |
| **Normalizing Flow** | `prior_encoder_num_flows = 4`, `flow_size = 192` | Transforms prior distribution into complex acoustic latent space |
| **Monotonic Alignment Search (MAS)** | Cython `monotonic_align` | Aligns text tokens with spectrogram frames without external forced aligners |
| **Stochastic Duration Predictor** | `duration_predictor_num_flows = 4`, `filter_channels = 256`, `dropout = 0.5` | Predicts expressive character durations (`noise_scale_duration`) |
| **Posterior Encoder (Train Only)** | `posterior_encoder_num_wavenet_layers = 16`, `spectrogram_bins = 513` | Maps linear spectrograms of ground-truth audio to latent `z` |
| **HiFi-GAN Decoder / Generator** | `upsample_rates = [8, 8, 2, 2]`, `upsample_initial_channel = 512`, `segment_size = 8192` | Upsamples latent `z` (`256x` total = `hop_length`) directly into 16 kHz audio |
| **GAN Discriminators (Train Only)** | `discriminator_periods = [2, 3, 5, 7, 11]` + multi-scale (`discriminator_stride = 3`) | Distinguishes real vs. generated waveforms across periodic & frequency scales |

### Why Full VITS Fine-Tuning Instead of LoRA?
- LoRA targets large Transformer attention projection matrices (`q_proj`, `v_proj`) common in LLMs or autoregressive TTS.
- VITS combines convolutional WaveNet blocks, normalizing flows, duration predictors, and adversarial HiFi-GAN generator/discriminator pairs where weights are relatively compact (~46.7M generator parameters). Updating the generator and restored discriminators end-to-end allows consistent adaptation of pitch, speaker identity, and rhythm.

---

## 3. Dataset Preparation & Quality Filtering (`src/preprocess_dataset.py`)

### 3.1 Source Dataset
- **Repository:** `KrorngAI/DDD-Cambodia-khmer-speech-dataset-parquet-000-159-en-translate` (ungated CC BY-SA 4.0 subset of the DDD Cambodia Khmer Speech Dataset, 60,000 rows across 34 parquet shards).
- **Single-Speaker Constraint:** `facebook/mms-tts-khm` is configured as single-speaker (`num_speakers = 1`, `speaker_embedding_size = 0`). Mixing multiple speakers without speaker embeddings blurs voice identity, so the preprocessing pipeline profiles `speaker_id` counts and filters down to a single dominant speaker (`f-adt1-0002` in the initial 200-sample run; `f-adt2-0002` in the expanded 1,000-sample run).

### 3.2 Audio Standardization & Validation Gates
Each streamed audio entry goes through `_decode_audio_bytes()`, `resample_audio()`, and `is_valid_sample()`:
1. **Mono Downmix & Resampling:** Multi-channel audio is averaged to mono (`np.mean(axis=-1)`) and resampled to **16,000 Hz** (`librosa.resample` with `scipy.signal.resample_poly` fallback).
2. **Numerical Integrity Check:** Empty arrays or non-finite values (`NaN`, `Inf`) are rejected as `corrupted_or_empty_audio`.
3. **Duration Gate (`1.0 s <= duration <= 15.0 s`):** Extremely short clips lack prosodic context (`too_short`); overly long clips risk T4 GPU out-of-memory spikes (`too_long`).
4. **Silence / Signal-Energy Gate (`compute_rms_db >= -45.0 dBFS`):** Computes `20 * log10(sqrt(mean(waveform^2)))` and drops silent or corrupt recordings (`too_quiet_or_silent`).
5. **Transcript Gate:** Cleaned Khmer transcript must contain `>= 2` characters (`empty_transcript`) and at most `max_oov_chars = 2` out-of-vocabulary tokens (`too_many_oov_chars`).

### 3.3 Deterministic Splitting
Valid samples are permuted with `np.random.default_rng(seed=42)` and split **80% train / 10% validation / 10% test**:
- **Run 1 (Baseline Fine-Tune):** 200 clips (`160` train / `20` val / `20` test, speaker `f-adt1-0002`).
- **Run 2 (Expanded Normalized Fine-Tune):** 1,000 clips (`800` train / `100` val / `100` test, speaker `f-adt2-0002`).

Outputs are exported as local WAVs + Hugging Face Parquet (`train.parquet`, `validation.parquet`, `test.parquet`) and a held-out `test.csv` for evaluation.

---

## 4. Khmer Text Normalization & Chunking (`src/text_utils.py`)

### 4.1 MMS-TTS Khmer Vocabulary Constraints
`facebook/mms-tts-khm` recognizes an exact **74-character alphabet** (`MMS_KHM_VOCAB_CHARS`):
- **Control / special characters (5):** `" "`, `"-"`, `"1"`, `"_"`, `"q"`
- **Khmer consonants & independent vowels (41):** `ក`–`អ`, `ឥ`–`ឱ`
- **Khmer dependent vowels & diacritics (28):** `ា`–`ៅ`, `ំ`–`្`

Notice that **Khmer digits (`០–៩`)**, **Arabic digits (`0, 2–9`)**, and **punctuation (`។`, `៕`, `៖`, `,`, `?`, `"`)** are absent from the vocabulary. Feeding them directly maps them to `<unk>`, causing skipped syllables or noise.

### 4.2 Normalization Pipeline (`clean_khmer_text`)
`clean_khmer_text(text, strip_punctuation=..., normalize_numbers=True)` runs six sequential transformations:

1. **Unicode NFC Normalization:** `unicodedata.normalize("NFC", text)` unifies decomposed/reordered Khmer vowel+coeng codepoint sequences.
2. **Zero-Width Space Replacement:** Replaces `\u200b` (ZWSP, widely used in Khmer digital text for word boundary segmentation without visible spacing) with `" "` so word spacing matches MMS tokenization.
3. **Invisible Formatting Removal:** Strips BOM (`\ufeff`), `\u200c`, `\u200d`, and soft hyphen (`\u00ad`).
4. **Number-to-Words Expansion (`normalize_khmer_numbers`):**
   - **Numeric Ranges:** `១០០-២០០` → `មួយរយ ដល់ ពីររយ`
   - **Percentages:** `៧៥.៥%` → `ចិតសិបប្រាំ ចុច ប្រាំ ភាគរយ`
   - **Decimals:** `3.14` → `បី ចុច មួយ បួន` (fractional digits spoken individually after `ចុច`)
   - **Leading-Zero Codes:** `007` → `សូន្យ សូន្យ ប្រាំពីរ`
   - **Integers (Khmer `០–៩` & Arabic `0–9`):** Recursively expanded into standard Khmer place words (`_KHMER_ONES`, `_KHMER_TENS`, `រយ`, `ពាន់`, `ម៉ឺន`, `សែន`, `លាន`, `ពាន់លាន`). Example: `៤៥` → `សែសិបប្រាំ`, `២០២៦` → `ពីរពាន់ម្ភៃប្រាំមួយ`.
5. **Punctuation Stripping (when `strip_punctuation=True`):** Replaces Khmer and Latin punctuation (`[។៕៖ៗ៘៙៚,.!?;:"'“”‘’()\[\]{}«»]+`) with spaces.
6. **Whitespace Collapse:** Collapses consecutive spaces and trims leading/trailing whitespace.

`find_oov_characters(text)` verifies vocabulary coverage against `MMS_KHM_VOCAB_CHARS` so users see warnings in the UI before synthesis if any foreign or unmapped glyphs remain.

### 4.3 Sentence-by-Sentence Chunking (`split_khmer_sentences`)
VITS attention and duration prediction degrade when fed multi-sentence paragraphs at once. `split_khmer_sentences(..., max_chars=220)`:
1. Normalizes numbers and invisible spaces first while preserving sentence delimiters (`។`, `៕`, `!`, `?`, `\n`).
2. Splits text at sentence delimiters, then strips punctuation per chunk.
3. For unusually long clauses without `។` exceeding `max_chars=220`, wraps greedily along ASCII word spaces without cutting words.

---

## 5. VITS Fine-Tuning Methodology (`colab/`)

### 5.1 Discriminator Restoration
Meta’s public `facebook/mms-tts-khm` checkpoint omits discriminator parameters. Before training, `convert_original_discriminator_checkpoint.py` downloads Meta’s Khmer discriminator weights (`full_models/khm/D_100000.pth`, 561 MB) and merges them with the generator checkpoint into `./mms-tts-khm-train`.

### 5.2 Training Hyperparameters & Loss Formulation
Fine-tuning is executed via `accelerate launch run_vits_finetuning.py finetune_khm_config.json` in **FP16** on a Google Colab **Tesla T4 (15 GB VRAM)** GPU.

The generator and discriminator optimize a weighted composite VITS objective:

$$\mathcal{L}_{\text{total}} = w_{\text{mel}}\mathcal{L}_{\text{mel}} + w_{\text{kl}}\mathcal{L}_{\text{kl}} + w_{\text{dur}}\mathcal{L}_{\text{dur}} + w_{\text{gen}}\mathcal{L}_{\text{gen}} + w_{\text{fmaps}}\mathcal{L}_{\text{fmaps}} + w_{\text{disc}}\mathcal{L}_{\text{disc}}$$

Exact loss weights and training schedule in `colab/finetune_khm_config.json`:

| Parameter | Run 1 (Initial 160-Clip) | Run 2 (Expanded 800-Clip Normalized) | Purpose |
| --- | --- | --- | --- |
| Train / Val / Test Clips | 160 / 20 / 20 (`f-adt1-0002`) | 800 / 100 / 100 (`f-adt2-0002`) | Prevent overfitting & broaden phoneme coverage |
| Number Normalization in Train | No | Yes | Align numeric training transcripts with spoken words |
| `num_train_epochs` | 150 (3,000 steps) | 60 (6,000 steps) | Match total steps to larger batch-per-epoch count |
| `per_device_train_batch_size` | 8 | 8 | Fits comfortably in T4 15 GB FP16 |
| `learning_rate` (Adam $\beta_1=0.8, \beta_2=0.99$) | `2e-5` | `1.5e-5` | Lower LR preserves baseline alignment & clarity |
| `eval_steps` / `save_steps` | 50 / 100 | 200 / 500 (`save_total_limit: 2`) | Validation tracking without exhausting Colab disk |
| `weight_mel` (80-bin, `n_fft=1024`, `hop=256`) | `35` | `35` | Spectral reconstruction fidelity |
| `weight_disc` / `weight_gen` / `weight_fmaps` | `3` / `1` / `1` | `3` / `1` / `1` | Adversarial waveform naturalness |
| `weight_kl` / `weight_duration` | `1.5` / `1` | `1.5` / `1` | Prior-posterior alignment & rhythm |

---

## 6. Inference Engine & Containerized UI (`src/tts_engine.py`, `app.py`, `Dockerfile`)

### 6.1 `KhmerTTSEngine` Synthesis Flow
1. Splits or cleans input text (`chunk_sentences=True` by default) and checks for empty inputs / OOV characters.
2. Applies `set_seed(seed)` for deterministic duration/flow sampling.
3. Temporarily overrides VITS inference hyperparameters (`speaking_rate`, `noise_scale`, `noise_scale_duration`) inside a `try/finally` block so shared cached models always revert to defaults afterward.
4. Runs `torch.no_grad()` inference chunk-by-chunk (`_synthesize_chunk`), tracks CUDA-synchronized wall-clock latency (`time.perf_counter()`), and inserts silence gaps (`pause_sec = 0.25` → `4,000` zero samples at `16,000` Hz) between sentence chunks.
5. Serializes float32 waveforms via `waveform_to_int16` (NaN/Inf sanitization, peak normalization if `peak > 1.0`, clipping to `[-1, 1]`, scaling by `32767.0`) into **16-bit mono PCM WAV**.

### 6.2 Streamlit App & Docker Deployment
- **`app.py` Tabs:**
  - **🔊 Synthesize & Compare:** Supports Model A only, Model B only, or side-by-side comparison, plus sidebar sliders (`Speaking Rate`, `noise_scale`, `Duration Variance`, `Strip punctuation`, `Split long text by sentence (។)`, `Random Seed`) and a live **Text Normalization Preview**.
  - **🎧 Blind MOS Evaluation:** Loads `eval_outputs/mos_listening_sheet.csv`, resolves Windows/POSIX relative audio paths cleanly, lets evaluators play clips and record 1–5 ratings directly to disk, and unblinds aggregate results via `aggregate_mos_scores`.
- **Docker (`Dockerfile` + `docker-compose.yml`):**
  - Base `python:3.11-slim` with `libsndfile1` and `curl`.
  - Installs **CPU-only PyTorch** (`https://download.pytorch.org/whl/cpu`) before `requirements.txt` to avoid multi-GB CUDA wheels in CPU serving.
  - Mounts `./models:/app/models`, `./eval_outputs:/app/eval_outputs`, and persistent `hf_cache:/app/.cache/huggingface`, with a `/_stcore/health` Docker `HEALTHCHECK` on port `8501`.

---

## 7. Evaluation Methodology (`src/evaluate.py`)

Evaluation compares Model A and Model B across three complementary dimensions on held-out `test.csv` utterances:

### 7.1 Latency & Real-Time Factor (RTF)
For every utterance:
$$\text{RTF} = \frac{\text{inference\_time\_sec}}{\text{audio\_duration\_sec}}$$
An $\text{RTF} < 1.0$ indicates faster-than-real-time CPU/GPU synthesis.

### 7.2 Automated Intelligibility (Round-Trip ASR → CER)
To measure pronunciation intelligibility objectively without overfitting to spectral distance:
1. Synthesized 16 kHz waveforms are passed through Meta’s Khmer ASR model (`facebook/mms-1b-all` using `Wav2Vec2ForCTC` with the `khm` language adapter via `KhmerASRTranscriber`).
2. Both ground-truth reference and ASR hypothesis are normalized (`clean_khmer_text(..., strip_punctuation=True).replace(" ", "")`) so invisible spaces and word-boundary whitespace variations do not inflate character error counts.
3. **Character Error Rate (CER)** is computed via `jiwer.cer` (with a dynamic-programming Levenshtein distance fallback: $\frac{S + D + I}{N_{\text{ref}}}$).

**Observed Baseline Results (Before Expanded Retrain, 20 Test Sentences of `f-adt1-0002`):**
- `model_a_baseline` (`facebook/mms-tts-khm`): Avg CER **`0.2616`** (improved from `0.2717` once Khmer number normalization was added), Avg Inference Time `4.9584 s`, Avg RTF `0.5155`.
- `model_b_finetuned` (Run 1, 160 clips): Avg CER **`0.3672`**, Avg Inference Time `3.5157 s`, Avg RTF `0.4836`. *(This motivated the expanded 800-train normalized Colab run currently in progress.)*

### 7.3 Human Perceptual Evaluation (Blind MOS)
Because automated ASR CER only measures intelligibility (and not speaker naturalness or voice pleasantness), `create_blind_mos_sheet()` builds a **blind listening protocol**:
1. Pools all synthesized clips from Model A and Model B and shuffles them (`seed=42`) into anonymized IDs (`CLIP_001`–`CLIP_040`) stored in `mos_listening_sheet.csv`.
2. Saves the hidden identity mapping separately in `mos_answer_key.json`.
3. Human listeners rate each clip from **1 (Poor) to 5 (Excellent)** on three dimensions:
   - **Naturalness** (human-like prosody and smoothness)
   - **Pronunciation** (correct Khmer vowels, consonants, coeng clusters, and numbers)
   - **Clarity** (absence of robotic artifacts, buzz, or distortion)
4. `aggregate_mos_scores()` joins ratings back to `mos_answer_key.json` to compute per-metric and overall `mean`, `std`, and rated `count` per model.

---

## 8. Software Verification & Reproducibility

### 8.1 Offline Unit Test Suite (`tests/`)
All 11 unit tests (`python -m pytest -v`) run offline without requiring GPU hardware or Hugging Face downloads:
- **`tests/test_text_utils.py`:** Unicode/ZWSP normalization, punctuation preservation vs. stripping, OOV detection, Khmer & Arabic numbers/ranges/percentages/leading-zero codes, sentence splitting, and long-clause wrapping.
- **`tests/test_tts_and_eval.py`:** Float32-to-int16 WAV serialization, model directory validation, resampling and RMS dBFS validation, CER & Blind MOS aggregation math, local dataset preprocessing/Parquet export, and multi-chunk pause insertion in `KhmerTTSEngine` using mock model/tokenizer fixtures.

### 8.2 Reproducing the Pipeline
```powershell
# 1. Run unit tests
python -m pytest -v

# 2. Evaluate Model A vs Model B (Speed, RTF, ASR CER, Blind MOS sheet)
python -m src.evaluate --model-a facebook/mms-tts-khm --model-b models/mms-tts-khm-finetuned --test-csv data/processed/test.csv --output-dir eval_outputs

# 3. Aggregate Blind MOS scores (after scoring in Streamlit UI or CSV)
python -m src.evaluate --score-mos eval_outputs/mos_listening_sheet.csv --answer-key eval_outputs/mos_answer_key.json

# 4. Run Streamlit Web UI in Docker
docker compose up -d --build
```
