"""Inference wrapper for pretrained and fine-tuned MMS-TTS Khmer (VITS) models."""

from __future__ import annotations

import io
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.io.wavfile
import torch
from transformers import AutoTokenizer, VitsModel, set_seed

from src.config import TARGET_SAMPLE_RATE
from src.text_utils import clean_khmer_text, find_oov_characters, split_khmer_sentences


@dataclass
class SynthesisResult:
    """Container for synthesized audio and performance metadata."""

    waveform: np.ndarray
    sampling_rate: int
    duration_sec: float
    inference_time_sec: float
    rtf: float
    cleaned_text: str
    oov_chars: list[str]
    model_source: str


def is_valid_model_dir(model_path: str | Path) -> bool:
    """Return True if `model_path` looks like a saved Hugging Face VITS directory."""
    path = Path(model_path)
    if not path.is_dir():
        return False
    has_config = (path / "config.json").is_file()
    has_weights = (path / "model.safetensors").is_file() or (path / "pytorch_model.bin").is_file()
    return has_config and has_weights


def waveform_to_int16(waveform: np.ndarray) -> np.ndarray:
    """Convert a float32 waveform in [-1, 1] to clipped int16 PCM."""
    arr = np.asarray(waveform, dtype=np.float32).squeeze()
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    peak = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
    if peak > 1.0:
        arr = arr / peak
    arr = np.clip(arr, -1.0, 1.0)
    return (arr * 32767.0).astype(np.int16)


def waveform_to_wav_bytes(waveform: np.ndarray, sampling_rate: int = TARGET_SAMPLE_RATE) -> bytes:
    """Serialize a waveform array into in-memory 16-bit mono WAV bytes."""
    pcm16 = waveform_to_int16(waveform)
    buffer = io.BytesIO()
    scipy.io.wavfile.write(buffer, rate=int(sampling_rate), data=pcm16)
    return buffer.getvalue()


def save_wav(waveform: np.ndarray, sampling_rate: int, output_path: str | Path) -> Path:
    """Write a waveform array to a 16-bit mono WAV file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = waveform_to_int16(waveform)
    scipy.io.wavfile.write(str(path), rate=int(sampling_rate), data=pcm16)
    return path


class KhmerTTSEngine:
    """Loads and runs inference on an MMS-TTS Khmer VITS checkpoint."""

    def __init__(self, model_name_or_path: str | Path, device: str | None = None) -> None:
        self.model_source = str(model_name_or_path)
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        local_only = is_valid_model_dir(self.model_source)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_source, local_files_only=local_only)
        self.model = VitsModel.from_pretrained(self.model_source, local_files_only=local_only).to(self.device)
        self.model.eval()

    @property
    def sampling_rate(self) -> int:
        return int(getattr(self.model.config, "sampling_rate", TARGET_SAMPLE_RATE))

    def _synthesize_chunk(self, cleaned_chunk: str) -> tuple[np.ndarray, float]:
        """Run one normalized text chunk through VITS and return (waveform, inference_sec)."""
        inputs = self.tokenizer(cleaned_chunk, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        start_t = time.perf_counter()

        with torch.no_grad():
            waveform_tensor = self.model(**inputs).waveform

        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start_t

        waveform = np.atleast_1d(waveform_tensor.squeeze().detach().cpu().numpy()).astype(np.float32)
        return waveform, elapsed

    def synthesize(
        self,
        text: str,
        speaking_rate: float = 1.0,
        noise_scale: float = 0.667,
        noise_scale_duration: float = 0.8,
        seed: int | None = 42,
        strip_punctuation: bool = True,
        chunk_sentences: bool = True,
        pause_sec: float = 0.25,
    ) -> SynthesisResult:
        """Convert Khmer text into a speech waveform and record latency metrics."""
        if chunk_sentences:
            chunks = split_khmer_sentences(text, strip_punctuation=strip_punctuation)
            cleaned = " ".join(chunks)
        else:
            cleaned = clean_khmer_text(text, strip_punctuation=strip_punctuation)
            chunks = [cleaned] if cleaned else []

        if not chunks:
            raise ValueError("Input text is empty after normalization.")

        oov_chars = find_oov_characters(cleaned)

        if seed is not None:
            set_seed(seed)

        # Preserve original VITS generation parameters and restore after inference
        prev_speaking_rate = getattr(self.model.config, "speaking_rate", 1.0)
        prev_noise_scale = getattr(self.model.config, "noise_scale", 0.667)
        prev_noise_dur = getattr(self.model.config, "noise_scale_duration", 0.8)

        self.model.config.speaking_rate = float(speaking_rate)
        self.model.config.noise_scale = float(noise_scale)
        self.model.config.noise_scale_duration = float(noise_scale_duration)

        sr = self.sampling_rate
        pause_samples = int(round(pause_sec * sr)) if (pause_sec > 0 and sr > 0) else 0
        silence = np.zeros(pause_samples, dtype=np.float32) if pause_samples > 0 else None

        try:
            parts: list[np.ndarray] = []
            elapsed = 0.0
            for idx, chunk in enumerate(chunks):
                chunk_wav, chunk_sec = self._synthesize_chunk(chunk)
                elapsed += chunk_sec
                if idx > 0 and silence is not None:
                    parts.append(silence)
                parts.append(chunk_wav)
        finally:
            self.model.config.speaking_rate = prev_speaking_rate
            self.model.config.noise_scale = prev_noise_scale
            self.model.config.noise_scale_duration = prev_noise_dur

        waveform = parts[0] if len(parts) == 1 else np.concatenate(parts)
        duration_sec = float(len(waveform)) / float(sr) if sr > 0 else 0.0
        rtf = (elapsed / duration_sec) if duration_sec > 0 else 0.0

        return SynthesisResult(
            waveform=waveform,
            sampling_rate=sr,
            duration_sec=duration_sec,
            inference_time_sec=elapsed,
            rtf=rtf,
            cleaned_text=cleaned,
            oov_chars=oov_chars,
            model_source=self.model_source,
        )
