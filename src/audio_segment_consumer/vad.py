"""
Voice activity detection for audio streams.
"""
from enum import Enum

import numpy as np


class AudioState(Enum):
    SILENCE = 0
    SPEECH = 1


class VoiceActivityDetector:
    def __init__(
        self,
        pause_threshold: float = 1.0,
        silence_threshold: float = 500,
        min_speech_duration: float = 0.3,
        max_segment_duration: float = 60.0,
    ):
        self.pause_threshold = pause_threshold
        self._original_pause_threshold = pause_threshold
        self.silence_threshold = silence_threshold
        self.min_speech_duration = min_speech_duration
        self.max_segment_duration = max_segment_duration

        self.state = AudioState.SILENCE
        self.current_frames: list[bytes] = []
        self.silence_duration = 0.0
        self.speech_duration = 0.0
        self.current_segment_duration = 0.0

    def set_pause_threshold(self, seconds: float) -> None:
        if seconds <= 0:
            raise ValueError("Pause threshold must be positive")
        self.pause_threshold = seconds

    def set_silence_threshold(self, threshold: float) -> None:
        if threshold <= 0:
            raise ValueError("Silence threshold must be positive")
        self.silence_threshold = threshold

    def is_silence(self, audio_chunk: bytes) -> bool:
        audio_data = np.frombuffer(audio_chunk, dtype=np.int16)
        if len(audio_data) == 0:
            return True
        mean_square = np.mean(audio_data.astype(np.float64) ** 2)
        energy = np.sqrt(mean_square) if mean_square > 0 else 0
        return energy < self.silence_threshold

    def calculate_chunk_duration(self, stream_info: dict) -> float:
        return stream_info["chunk_size"] / stream_info["sample_rate"]

    def process_chunk(
        self, audio_chunk: bytes, chunk_duration: float
    ) -> list[bytes] | None:
        is_silent = self.is_silence(audio_chunk)

        if self.state == AudioState.SILENCE:
            return self._handle_silence_state(is_silent, audio_chunk)
        return self._handle_speech_state(is_silent, audio_chunk, chunk_duration)

    def _handle_silence_state(
        self, is_silent: bool, audio_chunk: bytes
    ) -> None:
        if not is_silent:
            self.state = AudioState.SPEECH
            self.silence_duration = 0.0
            self.speech_duration = 0.0
            self.current_frames.append(audio_chunk)
        return None

    def _handle_speech_state(
        self, is_silent: bool, audio_chunk: bytes, chunk_duration: float
    ) -> list[bytes] | None:
        self.current_frames.append(audio_chunk)
        self.current_segment_duration += chunk_duration

        if self.current_segment_duration >= self.max_segment_duration:
            segment = self.current_frames.copy()
            self._reset()
            return segment

        self._adjust_sensitivity()

        if is_silent:
            return self._handle_silence_in_speech(chunk_duration)

        self.speech_duration += chunk_duration
        self.silence_duration = 0.0
        return None

    def _handle_silence_in_speech(self, chunk_duration: float) -> list[bytes] | None:
        self.silence_duration += chunk_duration

        if self.silence_duration >= self.pause_threshold:
            if self.speech_duration >= self.min_speech_duration:
                segment = self.current_frames.copy()
                self._reset()
                return segment
            self._reset()

        return None

    def _adjust_sensitivity(self) -> None:
        ratio = self.current_segment_duration / self.max_segment_duration
        if ratio >= 0.90:
            self.pause_threshold = self._original_pause_threshold * 0.3
        elif ratio >= 0.80:
            self.pause_threshold = self._original_pause_threshold * 0.5
        elif ratio >= 0.70:
            self.pause_threshold = self._original_pause_threshold * 0.7
        else:
            self.pause_threshold = self._original_pause_threshold

    def _reset(self) -> None:
        self.current_frames = []
        self.state = AudioState.SILENCE
        self.silence_duration = 0.0
        self.speech_duration = 0.0
        self.current_segment_duration = 0.0
        self.pause_threshold = self._original_pause_threshold

    def flush(self) -> list[bytes] | None:
        if self.current_frames and self.speech_duration >= self.min_speech_duration:
            segment = self.current_frames.copy()
            self._reset()
            return segment
        return None
