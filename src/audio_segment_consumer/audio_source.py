"""
Audio stream source abstraction and WASAPI loopback implementation.
"""
import sys
from abc import ABC, abstractmethod

import pyaudiowpatch as pyaudio


class AudioStreamSource(ABC):
    @abstractmethod
    def get_audio_chunk(self) -> bytes:
        pass

    @abstractmethod
    def get_stream_info(self) -> dict:
        pass

    @abstractmethod
    def initialize_stream(self) -> dict:
        pass

    @abstractmethod
    def close_stream(self) -> None:
        pass


class SystemAudioSource(AudioStreamSource):
    def __init__(self, chunk_size: int = 1024):
        self.chunk_size = chunk_size
        self.format = pyaudio.paInt16
        self.audio: pyaudio.PyAudio | None = None
        self.stream: pyaudio.Stream | None = None
        self.channels: int | None = None
        self.sample_rate: int | None = None

    def _find_loopback_device(self) -> dict:
        self.audio = pyaudio.PyAudio()
        wasapi_info = self.audio.get_host_api_info_by_type(pyaudio.paWASAPI)
        default_speakers = self.audio.get_device_info_by_index(
            wasapi_info["defaultOutputDevice"]
        )

        if default_speakers["isLoopbackDevice"]:
            return default_speakers

        for loopback in self.audio.get_loopback_device_info_generator():
            if default_speakers["name"] in loopback["name"]:
                return loopback

        raise RuntimeError("WASAPI loopback device not found")

    def _open_stream(self, device_info: dict) -> None:
        self.channels = device_info["maxInputChannels"]
        self.sample_rate = int(device_info["defaultSampleRate"])
        self.stream = self.audio.open(
            format=self.format,
            channels=self.channels,
            rate=self.sample_rate,
            frames_per_buffer=self.chunk_size,
            input=True,
            input_device_index=device_info["index"],
        )

    def initialize_stream(self) -> dict:
        device_info = self._find_loopback_device()
        self._open_stream(device_info)
        return device_info

    def get_audio_chunk(self) -> bytes:
        if not self.stream:
            raise RuntimeError("Stream not initialized")
        try:
            return self.stream.read(self.chunk_size, exception_on_overflow=False)
        except KeyboardInterrupt:
            raise
        except Exception as e:
            print(f"Error reading audio chunk: {e}", file=sys.stderr)
            raise

    def get_stream_info(self) -> dict:
        return {
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "format": self.format,
            "chunk_size": self.chunk_size,
        }

    def close_stream(self) -> None:
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
        if self.audio:
            self.audio.terminate()
        self.stream = None
        self.audio = None
