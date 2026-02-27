"""
Audio recorder supporting WASAPI loopback, microphone, or both simultaneously.

Uses the callback-based stream pattern so the main thread stays responsive to Ctrl+C.
"""
import threading
from collections.abc import Callable
from typing import Literal

import numpy as np
import pyaudiowpatch as pyaudio

AudioSource = Literal["loopback", "microphone", "both"]

_FORMAT = pyaudio.paInt16
_SAMPLE_WIDTH = 2


def _find_loopback_device(pa: pyaudio.PyAudio) -> dict:
    wasapi_info = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
    default_speakers = pa.get_device_info_by_index(
        wasapi_info["defaultOutputDevice"]
    )
    if default_speakers["isLoopbackDevice"]:
        return default_speakers

    for loopback in pa.get_loopback_device_info_generator():
        if default_speakers["name"] in loopback["name"]:
            return loopback

    raise RuntimeError("WASAPI loopback device not found")


def _find_microphone_device(pa: pyaudio.PyAudio) -> dict:
    default_input = pa.get_default_input_device_info()
    if default_input["maxInputChannels"] < 1:
        raise RuntimeError("No microphone device found")
    return default_input


class AudioRecorder:
    """Records from a single audio source (loopback OR microphone)."""

    def __init__(self, source: AudioSource = "loopback", chunk_size: int = 1024):
        if source == "both":
            raise ValueError("Use DualAudioRecorder for simultaneous capture")
        self.source = source
        self.chunk_size = chunk_size
        self._pa: pyaudio.PyAudio | None = None
        self._stream: pyaudio.Stream | None = None
        self._sample_rate: int = 0
        self._channels: int = 0

    @property
    def stream_info(self) -> dict:
        return {
            "sample_rate": self._sample_rate,
            "channels": self._channels,
            "sample_width": _SAMPLE_WIDTH,
        }

    def start(self, on_chunk: Callable[[bytes], None]) -> None:
        self._pa = pyaudio.PyAudio()
        device = (
            _find_loopback_device(self._pa)
            if self.source == "loopback"
            else _find_microphone_device(self._pa)
        )
        self._sample_rate = int(device["defaultSampleRate"])
        self._channels = device["maxInputChannels"]

        def _callback(in_data: bytes, frame_count: int, time_info: dict, status: int):
            on_chunk(in_data)
            return (None, pyaudio.paContinue)

        self._stream = self._pa.open(
            format=_FORMAT,
            channels=self._channels,
            rate=self._sample_rate,
            frames_per_buffer=self.chunk_size,
            input=True,
            input_device_index=device["index"],
            stream_callback=_callback,
        )

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop_stream()
            self._stream.close()
            self._stream = None
        if self._pa is not None:
            self._pa.terminate()
            self._pa = None


class DualAudioRecorder:
    """Records from both WASAPI loopback and microphone simultaneously.

    The two streams are mixed (summed and clipped) into a single mono PCM
    stream that is delivered via *on_chunk*. The loopback device's sample rate
    is used as the output rate; the microphone signal is resampled to match
    if its native rate differs.
    """

    def __init__(self, chunk_size: int = 1024):
        self.chunk_size = chunk_size
        self._pa: pyaudio.PyAudio | None = None
        self._loopback_stream: pyaudio.Stream | None = None
        self._mic_stream: pyaudio.Stream | None = None
        self._output_rate: int = 0
        self._output_channels: int = 1
        self._mic_rate: int = 0
        self._mic_channels: int = 0
        self._loopback_channels: int = 0

        self._lock = threading.Lock()
        self._loopback_pending: np.ndarray | None = None
        self._mic_pending: np.ndarray | None = None

    @property
    def stream_info(self) -> dict:
        return {
            "sample_rate": self._output_rate,
            "channels": self._output_channels,
            "sample_width": _SAMPLE_WIDTH,
        }

    def start(self, on_chunk: Callable[[bytes], None]) -> None:
        self._pa = pyaudio.PyAudio()
        lb_dev = _find_loopback_device(self._pa)
        mic_dev = _find_microphone_device(self._pa)

        self._output_rate = int(lb_dev["defaultSampleRate"])
        self._loopback_channels = lb_dev["maxInputChannels"]
        self._mic_rate = int(mic_dev["defaultSampleRate"])
        self._mic_channels = mic_dev["maxInputChannels"]

        def _lb_callback(in_data: bytes, frame_count: int, time_info: dict, status: int):
            samples = np.frombuffer(in_data, dtype=np.int16)
            mono = self._to_mono(samples, self._loopback_channels)
            with self._lock:
                self._loopback_pending = mono
                self._flush(on_chunk)
            return (None, pyaudio.paContinue)

        def _mic_callback(in_data: bytes, frame_count: int, time_info: dict, status: int):
            samples = np.frombuffer(in_data, dtype=np.int16)
            mono = self._to_mono(samples, self._mic_channels)
            if self._mic_rate != self._output_rate:
                mono = self._resample(mono, self._mic_rate, self._output_rate)
            with self._lock:
                self._mic_pending = mono
                self._flush(on_chunk)
            return (None, pyaudio.paContinue)

        self._loopback_stream = self._pa.open(
            format=_FORMAT,
            channels=self._loopback_channels,
            rate=self._output_rate,
            frames_per_buffer=self.chunk_size,
            input=True,
            input_device_index=lb_dev["index"],
            stream_callback=_lb_callback,
        )
        self._mic_stream = self._pa.open(
            format=_FORMAT,
            channels=self._mic_channels,
            rate=self._mic_rate,
            frames_per_buffer=self.chunk_size,
            input=True,
            input_device_index=mic_dev["index"],
            stream_callback=_mic_callback,
        )

    def stop(self) -> None:
        for stream in (self._loopback_stream, self._mic_stream):
            if stream is not None:
                stream.stop_stream()
                stream.close()
        self._loopback_stream = None
        self._mic_stream = None
        if self._pa is not None:
            self._pa.terminate()
            self._pa = None

    def _flush(self, on_chunk: Callable[[bytes], None]) -> None:
        """Called under lock by whichever callback fires second (or alone).

        If both pending buffers are available they are mixed. Otherwise the
        single available buffer is delivered as-is so that mic-only or
        loopback-only audio is never silently dropped.
        """
        lb = self._loopback_pending
        mic = self._mic_pending

        if lb is not None and mic is not None:
            self._loopback_pending = None
            self._mic_pending = None
            length = min(len(lb), len(mic))
            mixed = lb[:length].astype(np.int32) + mic[:length].astype(np.int32)
            result = np.clip(mixed, -32768, 32767).astype(np.int16)
            on_chunk(result.tobytes())
            return

        # Only one source has data — the other callback hasn't fired yet.
        # Wait one round: if the *same* source fires again before the other
        # arrives, deliver what we have so we don't accumulate stale buffers.
        if lb is not None and mic is None:
            if hasattr(self, "_lb_waiting"):
                self._loopback_pending = None
                del self._lb_waiting
                on_chunk(lb.tobytes())
            else:
                self._lb_waiting = True
            return

        if mic is not None and lb is None:
            if hasattr(self, "_mic_waiting"):
                self._mic_pending = None
                del self._mic_waiting
                on_chunk(mic.tobytes())
            else:
                self._mic_waiting = True
            return

    @staticmethod
    def _to_mono(samples: np.ndarray, channels: int) -> np.ndarray:
        if channels <= 1:
            return samples
        reshaped = samples.reshape(-1, channels)
        return reshaped.mean(axis=1).astype(np.int16)

    @staticmethod
    def _resample(samples: np.ndarray, from_rate: int, to_rate: int) -> np.ndarray:
        if from_rate == to_rate:
            return samples
        ratio = to_rate / from_rate
        new_len = int(len(samples) * ratio)
        indices = np.linspace(0, len(samples) - 1, new_len)
        return np.interp(indices, np.arange(len(samples)), samples.astype(np.float64)).astype(np.int16)
