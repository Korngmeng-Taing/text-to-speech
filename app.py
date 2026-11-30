"""Streamlit web application for Khmer Text-to-Speech (Model A vs Model B)."""

from __future__ import annotations

import csv
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import (
    BASE_MODEL_ID,
    DEFAULT_BASELINE_MODEL_DIR,
    DEFAULT_FINETUNED_MODEL_DIR,
    SAMPLE_KHMER_SENTENCES,
)
from src.evaluate import aggregate_mos_scores
from src.text_utils import clean_khmer_text, find_oov_characters
from src.tts_engine import KhmerTTSEngine, is_valid_model_dir, waveform_to_wav_bytes

st.set_page_config(
    page_title="Khmer Text-to-Speech (MMS-TTS / VITS)",
    page_icon="🎙️",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading Khmer TTS model...")
def load_engine(model_source: str) -> KhmerTTSEngine:
    """Cache loaded TTS models across Streamlit reruns."""
    return KhmerTTSEngine(model_source)


def _render_result_card(title: str, model_source: str, text: str, params: dict, file_prefix: str) -> None:
    """Synthesize speech for one model and display player, metrics, and download."""
    st.subheader(title)
    st.caption(f"Source: `{model_source}`")

    with st.spinner(f"Generating speech with {title}..."):
        engine = load_engine(model_source)
        result = engine.synthesize(
            text=text,
            speaking_rate=params["speaking_rate"],
            noise_scale=params["noise_scale"],
            noise_scale_duration=params["noise_scale_duration"],
            seed=params["seed"],
            strip_punctuation=params["strip_punctuation"],
            chunk_sentences=params["chunk_sentences"],
        )

    wav_bytes = waveform_to_wav_bytes(result.waveform, result.sampling_rate)
    st.audio(wav_bytes, format="audio/wav")

    col1, col2, col3 = st.columns(3)
    col1.metric("Inference Time", f"{result.inference_time_sec:.3f} s")
    col2.metric("Audio Duration", f"{result.duration_sec:.2f} s")
    col3.metric("Real-Time Factor", f"{result.rtf:.3f}x")

    st.download_button(
        label=f"Download {file_prefix}.wav",
        data=wav_bytes,
        file_name=f"{file_prefix}.wav",
        mime="audio/wav",
        use_container_width=True,
    )


_MOS_FIELDNAMES = [
    "blind_id",
    "audio_path",
    "reference_text",
    "naturalness_1_to_5",
    "pronunciation_1_to_5",
    "clarity_1_to_5",
    "notes",
]


def _load_mos_rows(sheet_path: Path) -> list[dict[str, str]]:
    """Load blind MOS listening rows from CSV."""
    with sheet_path.open("r", encoding="utf-8-sig", newline="") as f:
        return [dict(row) for row in csv.DictReader(f)]


def _save_mos_rows(sheet_path: Path, rows: list[dict[str, str]]) -> None:
    """Persist blind MOS ratings back to CSV."""
    with sheet_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_MOS_FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in _MOS_FIELDNAMES})


def _resolve_mos_audio_path(raw_audio_path: str, eval_dir: Path) -> Path:
    """Resolve cross-platform (Windows/POSIX) audio paths relative to eval_dir."""
    normalized = raw_audio_path.replace("\\", "/").strip()
    candidate = Path(normalized)
    if candidate.is_file():
        return candidate
    rel_to_parent = eval_dir.parent / normalized
    if rel_to_parent.is_file():
        return rel_to_parent
    return eval_dir / normalized


def _is_row_rated(row: dict[str, str]) -> bool:
    return all(
        (row.get(col) or "").strip() != ""
        for col in ("naturalness_1_to_5", "pronunciation_1_to_5", "clarity_1_to_5")
    )


def _render_mos_tab() -> None:
    """Interactive blind MOS listening & scoring workflow for eval_outputs."""
    eval_dir = Path(os.environ.get("EVAL_OUTPUTS_DIR", "eval_outputs"))
    sheet_path = eval_dir / "mos_listening_sheet.csv"
    key_path = eval_dir / "mos_answer_key.json"

    st.subheader("Blind Mean Opinion Score (MOS) Listening Test")
    st.caption(
        "Rate anonymized audio clips from 1 (Poor) to 5 (Excellent) without knowing which model generated them."
    )

    if not sheet_path.is_file():
        st.info(
            f"`{sheet_path}` was not found. Run `python -m src.evaluate --test-csv data/processed/test.csv` "
            "to generate the blind listening sheet first."
        )
        return

    rows = _load_mos_rows(sheet_path)
    if not rows:
        st.warning("The MOS listening sheet is empty.")
        return

    rated_count = sum(1 for r in rows if _is_row_rated(r))
    st.progress(rated_count / len(rows), text=f"Progress: {rated_count} / {len(rows)} clips rated")

    if "mos_idx" not in st.session_state:
        first_unrated = next((i for i, r in enumerate(rows) if not _is_row_rated(r)), 0)
        st.session_state["mos_idx"] = first_unrated

    labels = [
        f"{r['blind_id']} — {'Rated' if _is_row_rated(r) else 'Unrated'}"
        for r in rows
    ]
    current_idx = min(int(st.session_state["mos_idx"]), len(rows) - 1)
    selected_idx = st.selectbox(
        "Select Clip",
        options=list(range(len(rows))),
        index=current_idx,
        format_func=lambda i: labels[i],
    )
    st.session_state["mos_idx"] = selected_idx
    row = rows[selected_idx]

    st.markdown(f"**Clip ID:** `{row['blind_id']}`")
    st.markdown(f"**Reference Khmer Text:** {row.get('reference_text', '')}")

    audio_file = _resolve_mos_audio_path(row.get("audio_path", ""), eval_dir)
    if audio_file.is_file():
        st.audio(audio_file.read_bytes(), format="audio/wav")
    else:
        st.warning(f"Audio file not found: `{audio_file}`")

    def _parse_score(val: str) -> int:
        try:
            return max(1, min(5, int(float(val))))
        except (TypeError, ValueError):
            return 3

    c1, c2, c3 = st.columns(3)
    nat = c1.slider("Naturalness (1–5)", 1, 5, _parse_score(row.get("naturalness_1_to_5", "")), key=f"nat_{row['blind_id']}")
    pron = c2.slider("Pronunciation (1–5)", 1, 5, _parse_score(row.get("pronunciation_1_to_5", "")), key=f"pron_{row['blind_id']}")
    clar = c3.slider("Clarity (1–5)", 1, 5, _parse_score(row.get("clarity_1_to_5", "")), key=f"clar_{row['blind_id']}")
    notes = st.text_input("Notes (optional)", value=row.get("notes", ""), key=f"notes_{row['blind_id']}")

    b1, b2, b3 = st.columns([1, 2, 1])
    if b1.button("⬅️ Previous", use_container_width=True, disabled=selected_idx == 0):
        st.session_state["mos_idx"] = selected_idx - 1
        st.rerun()

    if b2.button("💾 Save Rating & Next", type="primary", use_container_width=True):
        rows[selected_idx]["naturalness_1_to_5"] = str(nat)
        rows[selected_idx]["pronunciation_1_to_5"] = str(pron)
        rows[selected_idx]["clarity_1_to_5"] = str(clar)
        rows[selected_idx]["notes"] = notes
        _save_mos_rows(sheet_path, rows)
        next_unrated = next(
            (i for i in range(selected_idx + 1, len(rows)) if not _is_row_rated(rows[i])),
            min(selected_idx + 1, len(rows) - 1),
        )
        st.session_state["mos_idx"] = next_unrated
        st.success(f"Saved {row['blind_id']}.")
        st.rerun()

    if b3.button("Next ➡️", use_container_width=True, disabled=selected_idx >= len(rows) - 1):
        st.session_state["mos_idx"] = selected_idx + 1
        st.rerun()

    st.divider()
    with st.expander("Reveal Unblinded MOS Results", expanded=rated_count == len(rows)):
        if not key_path.is_file():
            st.warning(f"Answer key `{key_path}` not found.")
        elif rated_count == 0:
            st.info("Rate at least one clip above to compute MOS averages.")
        else:
            summary = aggregate_mos_scores(sheet_path, key_path)
            table_rows = []
            for model_label, metrics in summary.items():
                overall = metrics.get("overall", {})
                table_rows.append(
                    {
                        "Model": model_label,
                        "Clips Rated": overall.get("count", 0),
                        "Naturalness": metrics["naturalness"]["mean"],
                        "Pronunciation": metrics["pronunciation"]["mean"],
                        "Clarity": metrics["clarity"]["mean"],
                        "Overall MOS": overall.get("mean"),
                    }
                )
            st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)


def main() -> None:
    st.title("🎙️ Khmer Text-to-Speech (MMS-TTS / VITS)")
    st.markdown(
        "Convert written Khmer text into spoken audio using **Model A** (pretrained "
        "`facebook/mms-tts-khm`) or **Model B** (fine-tuned on DDD Cambodia single-speaker data)."
    )

    tab_synth, tab_mos = st.tabs(["🔊 Synthesize & Compare", "🎧 Blind MOS Evaluation"])
    with tab_mos:
        _render_mos_tab()
    with tab_synth:
        _render_synthesis_tab()


def _render_synthesis_tab() -> None:

    env_baseline = os.environ.get("BASELINE_MODEL_PATH", str(DEFAULT_BASELINE_MODEL_DIR))
    model_a_source = env_baseline if is_valid_model_dir(env_baseline) else BASE_MODEL_ID
    default_finetuned = os.environ.get("FINETUNED_MODEL_PATH", str(DEFAULT_FINETUNED_MODEL_DIR))

    with st.sidebar:
        st.header("Model Configuration")
        mode = st.radio(
            "Select Mode",
            options=[
                "Model A: Original Pretrained",
                "Model B: Fine-Tuned",
                "Compare Model A vs Model B",
            ],
            index=0,
        )

        model_b_source = st.text_input(
            "Fine-tuned Model Path or HF Repo ID",
            value=default_finetuned,
            help="Local folder (e.g. models/mms-tts-khm-finetuned) or Hugging Face repo ID.",
        )

        model_b_available = is_valid_model_dir(model_b_source) or ("/" in model_b_source and not Path(model_b_source).exists())
        if Path(model_b_source).exists() and not is_valid_model_dir(model_b_source):
            st.warning(f"`{model_b_source}` exists but is missing `config.json` or model weights.")
            model_b_available = False
        elif not Path(model_b_source).exists() and "/" not in model_b_source:
            st.info(
                "Fine-tuned model not found locally yet. Run Colab fine-tuning and place the saved "
                f"checkpoint in `{DEFAULT_FINETUNED_MODEL_DIR}`."
            )
            model_b_available = False

        st.divider()
        st.header("Synthesis Settings")
        speaking_rate = st.slider("Speaking Rate", min_value=0.7, max_value=1.4, value=1.0, step=0.05)
        noise_scale = st.slider("Voice Expressiveness (noise_scale)", min_value=0.1, max_value=1.0, value=0.667, step=0.05)
        noise_scale_duration = st.slider("Duration Variance", min_value=0.1, max_value=1.0, value=0.8, step=0.05)
        strip_punctuation = st.checkbox("Strip punctuation for MMS vocab", value=True)
        chunk_sentences = st.checkbox("Split long text by sentence (។)", value=True)
        seed = st.number_input("Random Seed", min_value=0, max_value=99999, value=42, step=1)

    if "khmer_input" not in st.session_state:
        st.session_state["khmer_input"] = SAMPLE_KHMER_SENTENCES[0]

    st.markdown("**Sample Khmer Sentences:**")
    sample_cols = st.columns(len(SAMPLE_KHMER_SENTENCES))
    for i, sentence in enumerate(SAMPLE_KHMER_SENTENCES):
        if sample_cols[i].button(f"Sample {i + 1}", use_container_width=True, help=sentence):
            st.session_state["khmer_input"] = sentence

    input_text = st.text_area(
        "Enter Khmer Text",
        key="khmer_input",
        height=120,
        placeholder="សូមបញ្ចូលអត្ថបទភាសាខ្មែរនៅទីនេះ...",
    )

    cleaned_preview = clean_khmer_text(input_text, strip_punctuation=strip_punctuation)
    oov = find_oov_characters(cleaned_preview)
    with st.expander("Text Normalization Preview", expanded=False):
        st.write("**Normalized input:**", cleaned_preview or "(empty)")
        if oov:
            st.warning(f"Characters outside `facebook/mms-tts-khm` vocab (mapped to `<unk>`): {oov}")
        else:
            st.success("All characters match the MMS-TTS Khmer vocabulary.")

    generate_clicked = st.button("🔊 Generate Speech", type="primary", use_container_width=True)

    if generate_clicked:
        if not cleaned_preview:
            st.error("Please enter valid Khmer text before generating speech.")
            return

        params = {
            "speaking_rate": speaking_rate,
            "noise_scale": noise_scale,
            "noise_scale_duration": noise_scale_duration,
            "strip_punctuation": strip_punctuation,
            "chunk_sentences": chunk_sentences,
            "seed": int(seed),
        }

        if mode == "Model A: Original Pretrained":
            _render_result_card("Model A — Original Pretrained", model_a_source, input_text, params, "khmer_tts_model_a")
        elif mode == "Model B: Fine-Tuned":
            if not model_b_available:
                st.error(
                    f"Model B is not available at `{model_b_source}`. "
                    "Train the model in Colab first or switch to Model A."
                )
                return
            _render_result_card("Model B — Fine-Tuned", model_b_source, input_text, params, "khmer_tts_model_b")
        else:
            left, right = st.columns(2)
            with left:
                _render_result_card("Model A — Original Pretrained", model_a_source, input_text, params, "khmer_tts_model_a")
            with right:
                if not model_b_available:
                    st.subheader("Model B — Fine-Tuned")
                    st.warning(
                        f"Fine-tuned checkpoint not found at `{model_b_source}`. "
                        "Place your trained model files there to compare side-by-side."
                    )
                else:
                    _render_result_card("Model B — Fine-Tuned", model_b_source, input_text, params, "khmer_tts_model_b")


if __name__ == "__main__":
    main()
