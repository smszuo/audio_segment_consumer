"""
Speech-to-text transcription backends.

Provides a Protocol-based abstraction so that OpenAI (remote) and
whisper.cpp (local) backends are interchangeable.

Used by both the batch ``/ws/transcribe`` endpoint and the chunked
streaming ``/ws/stream`` endpoint.
"""
from __future__ import annotations

import io
import logging
import threading
import wave
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class Segment:
    start: float
    end: float
    text: str


@dataclass
class TranscriptionResult:
    text: str
    segments: list[Segment]
    language: str
    language_probability: float


@runtime_checkable
class TranscriberProtocol(Protocol):
    """Structural interface that every transcription backend must satisfy."""

    def transcribe(
        self,
        pcm_bytes: bytes,
        sample_rate: int = 48000,
        channels: int = 1,
        sample_width: int = 2,
    ) -> TranscriptionResult: ...


# ── OpenAI remote backend ────────────────────────────────────────────


class OpenAITranscriber:
    """Transcribes audio via the OpenAI Whisper REST API (batch mode)."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str = "whisper-1",
    ):
        from openai import OpenAI

        kwargs: dict = {}
        if api_key is not None:
            kwargs["api_key"] = api_key
        if base_url is not None:
            kwargs["base_url"] = base_url

        self._client = OpenAI(**kwargs)
        self._model = model
        logger.info(
            "OpenAI Whisper backend ready (model=%s, base_url=%s)",
            model,
            base_url or "default",
        )

    def transcribe(
        self,
        pcm_bytes: bytes,
        sample_rate: int = 48000,
        channels: int = 1,
        sample_width: int = 2,
    ) -> TranscriptionResult:
        wav_buffer = self._pcm_to_wav(pcm_bytes, sample_rate, channels, sample_width)
        wav_buffer.name = "audio.wav"

        response = self._client.audio.transcriptions.create(
            model=self._model,
            file=wav_buffer,
            language="en",
            response_format="verbose_json",
            timestamp_granularities=["segment"],
        )

        segments = []
        text_parts = []
        for seg in response.segments or []:
            segments.append(Segment(start=seg.start, end=seg.end, text=seg.text.strip()))
            text_parts.append(seg.text.strip())

        return TranscriptionResult(
            text=response.text.strip() if response.text else " ".join(text_parts),
            segments=segments,
            language=getattr(response, "language", "en"),
            language_probability=1.0,
        )

    @staticmethod
    def _pcm_to_wav(
        pcm_bytes: bytes,
        sample_rate: int,
        channels: int,
        sample_width: int,
    ) -> io.BytesIO:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(sample_width)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm_bytes)
        buf.seek(0)
        return buf


# ── whisper.cpp local backend ─────────────────────────────────────────

WHISPER_CPP_SAMPLE_RATE = 16_000


class LocalTranscriber:
    """Transcribes audio locally via whisper.cpp (pywhispercpp bindings)."""

    def __init__(self, model: str = "base.en", n_threads: int = 4):
        from pywhispercpp.model import Model

        self._model = Model(model, n_threads=n_threads, language="en")
        self._lock = threading.Lock()
        logger.info(
            "whisper.cpp backend ready (model=%s, n_threads=%d)",
            model,
            n_threads,
        )

    def transcribe(
        self,
        pcm_bytes: bytes,
        sample_rate: int = 48000,
        channels: int = 1,
        sample_width: int = 2,
    ) -> TranscriptionResult:
        samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0

        if sample_rate != WHISPER_CPP_SAMPLE_RATE:
            num_target = int(len(samples) * WHISPER_CPP_SAMPLE_RATE / sample_rate)
            samples = np.interp(
                np.linspace(0, len(samples), num_target, endpoint=False),
                np.arange(len(samples)),
                samples,
            )

        with self._lock:
            segments_raw = self._model.transcribe(samples)

        segments = [
            Segment(
                start=seg.t0 / 100.0,
                end=seg.t1 / 100.0,
                text=seg.text.strip(),
            )
            for seg in segments_raw
        ]
        text = " ".join(s.text for s in segments)

        return TranscriptionResult(
            text=text,
            segments=segments,
            language="en",
            language_probability=1.0,
        )
