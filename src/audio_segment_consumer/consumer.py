"""
Audio segment consumer abstraction and file-based implementation.
"""
import wave
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path

import pyaudiowpatch as pyaudio


class AudioSegmentConsumer(ABC):
    @abstractmethod
    def on_segment_ready(self, frames: list[bytes], stream_info: dict, segment_num: int) -> None:
        pass

    @abstractmethod
    def on_recording_start(self, device_info: dict, stream_info: dict) -> None:
        pass

    @abstractmethod
    def on_recording_end(self) -> None:
        pass


class FileAudioConsumer(AudioSegmentConsumer):
    def __init__(self, output_dir: str = "recordings"):
        self.output_dir = Path(output_dir)

    def on_recording_start(self, device_info: dict, stream_info: dict) -> None:
        self.output_dir.mkdir(exist_ok=True)
        print(f"Output directory: {self.output_dir.absolute()}")
        print(f"Recording from: {device_info['name']}")
        print(f"Sample rate: {stream_info['sample_rate']} Hz")
        print(f"Channels: {stream_info['channels']}")

    def on_segment_ready(self, frames: list[bytes], stream_info: dict, segment_num: int) -> None:
        if not frames:
            return
        filename = self._generate_filename(segment_num)
        self._save_wav(frames, filename, stream_info)
        self._print_segment_info(frames, filename, stream_info)

    def on_recording_end(self) -> None:
        print("Recording completed")

    def _generate_filename(self, segment_num: int) -> Path:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return self.output_dir / f"segment_{timestamp}_{segment_num:04d}.wav"

    def _save_wav(self, frames: list[bytes], filename: Path, stream_info: dict) -> None:
        sample_width = self._get_sample_width(stream_info["format"])
        with wave.open(str(filename), "wb") as wf:
            wf.setnchannels(stream_info["channels"])
            wf.setsampwidth(sample_width)
            wf.setframerate(stream_info["sample_rate"])
            wf.writeframes(b"".join(frames))

    @staticmethod
    def _get_sample_width(fmt: int) -> int:
        audio = pyaudio.PyAudio()
        try:
            return audio.get_sample_size(fmt)
        finally:
            audio.terminate()

    def _print_segment_info(self, frames: list[bytes], filename: Path, stream_info: dict) -> None:
        duration = len(frames) * stream_info["chunk_size"] / stream_info["sample_rate"]
        file_size = filename.stat().st_size / (1024 * 1024)
        print(f"Saved: {filename.name} ({duration:.1f}s, {file_size:.2f} MB)")
