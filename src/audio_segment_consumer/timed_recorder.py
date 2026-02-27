"""
Timed recorder: capture system audio for a fixed duration and save to a single WAV file.

Uses the callback-based stream pattern recommended by pyaudiowpatch.
The main thread sleeps in short intervals so Ctrl+C is always responsive.
"""
import time
import wave
from datetime import datetime
from pathlib import Path

import pyaudiowpatch as pyaudio

from .audio_source import SystemAudioSource


class TimedRecorder:
    def __init__(
        self,
        audio_source: SystemAudioSource,
        output_dir: str = "recordings",
    ):
        self.audio_source = audio_source
        self.output_dir = Path(output_dir)

    def record(self, duration: float, filename: str | None = None) -> Path:
        """Record system audio for *duration* seconds and save to a WAV file.

        Press Ctrl+C to stop early; whatever has been captured is still saved.
        Note: WASAPI loopback only captures audio when the system is actually
        playing sound. Silent periods produce no data.
        """
        self.output_dir.mkdir(exist_ok=True)
        filepath = self._resolve_filepath(filename)

        device_info = self.audio_source._find_loopback_device()
        pa = self.audio_source.audio
        channels = device_info["maxInputChannels"]
        sample_rate = int(device_info["defaultSampleRate"])
        chunk_size = self.audio_source.chunk_size

        print(f"Recording from: {device_info['name']}")
        print(f"Sample rate: {sample_rate} Hz, Channels: {channels}")
        print(f"Duration: {duration}s  (Ctrl+C to stop early)")

        wf = wave.open(str(filepath), "wb")
        wf.setnchannels(channels)
        wf.setsampwidth(pyaudio.get_sample_size(pyaudio.paInt16))
        wf.setframerate(sample_rate)

        def _callback(in_data, frame_count, time_info, status):
            wf.writeframes(in_data)
            return (in_data, pyaudio.paContinue)

        stream = pa.open(
            format=pyaudio.paInt16,
            channels=channels,
            rate=sample_rate,
            frames_per_buffer=chunk_size,
            input=True,
            input_device_index=device_info["index"],
            stream_callback=_callback,
        )

        try:
            start = time.monotonic()
            while time.monotonic() - start < duration:
                elapsed = time.monotonic() - start
                print(
                    f"\r  Recording... {int(elapsed)}/{int(duration)}s",
                    end="", flush=True,
                )
                time.sleep(0.25)
        except KeyboardInterrupt:
            print("\nRecording stopped by user")
        finally:
            stream.stop_stream()
            stream.close()
            pa.terminate()
            self.audio_source.audio = None
            wf.close()

        file_size_mb = filepath.stat().st_size / (1024 * 1024)
        print(f"\nSaved: {filepath} ({file_size_mb:.2f} MB)")
        return filepath

    def _resolve_filepath(self, filename: str | None) -> Path:
        if filename:
            return self.output_dir / filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return self.output_dir / f"recording_{timestamp}.wav"
