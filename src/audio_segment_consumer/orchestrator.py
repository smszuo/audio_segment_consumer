"""
Orchestrator: wires audio source, VAD, and consumers together.
"""
import queue
import sys
import threading

from .audio_source import AudioStreamSource
from .consumer import AudioSegmentConsumer
from .vad import VoiceActivityDetector


class CallCenterVoice:
    def __init__(
        self,
        audio_source: AudioStreamSource,
        vad: VoiceActivityDetector,
        consumers: AudioSegmentConsumer | list[AudioSegmentConsumer],
    ):
        self.audio_source = audio_source
        self.vad = vad
        self.consumers = consumers if isinstance(consumers, list) else [consumers]
        self.segment_num = 1
        self.segment_queue: queue.Queue = queue.Queue()
        self.consumer_threads: list[threading.Thread] = []
        self.stop_flag = False

    def start_recording(self) -> None:
        try:
            device_info = self.audio_source.initialize_stream()
            stream_info = self.audio_source.get_stream_info()

            for consumer in self.consumers:
                try:
                    consumer.on_recording_start(device_info, stream_info)
                except Exception as e:
                    print(f"[{consumer.__class__.__name__}] Start error: {e}", file=sys.stderr)

            self._print_vad_info()
            self._start_consumer_threads(stream_info)
            self._process_loop(stream_info)
        except KeyboardInterrupt:
            print("\nRecording stopped by user")
            self.stop_flag = True
        finally:
            self._finalize()

    def _start_consumer_threads(self, stream_info: dict) -> None:
        for idx, consumer in enumerate(self.consumers):
            thread = threading.Thread(
                target=self._consumer_worker,
                args=(consumer, stream_info),
                daemon=True,
                name=f"Consumer-{idx}-{consumer.__class__.__name__}",
            )
            thread.start()
            self.consumer_threads.append(thread)

    def _consumer_worker(self, consumer: AudioSegmentConsumer, stream_info: dict) -> None:
        name = consumer.__class__.__name__
        while True:
            item = self.segment_queue.get()
            if item is None:
                self.segment_queue.task_done()
                break
            segment_data, segment_num = item
            try:
                consumer.on_segment_ready(segment_data, stream_info, segment_num)
            except Exception as e:
                print(f"[{name}] Error processing segment {segment_num}: {e}", file=sys.stderr)
            finally:
                self.segment_queue.task_done()

    def _print_vad_info(self) -> None:
        print(f"Pause threshold: {self.vad.pause_threshold}s")
        print(f"Silence threshold: {self.vad.silence_threshold}")
        print("Press Ctrl+C to stop recording\n")

    def _process_loop(self, stream_info: dict) -> None:
        chunk_duration = self.vad.calculate_chunk_duration(stream_info)
        while not self.stop_flag:
            try:
                audio_chunk = self.audio_source.get_audio_chunk()
                segment = self.vad.process_chunk(audio_chunk, chunk_duration)
                if segment:
                    self.segment_queue.put((segment, self.segment_num))
                    self.segment_num += 1
            except OSError:
                if self.stop_flag:
                    break
                raise

    def _finalize(self) -> None:
        remaining = self.vad.flush()
        if remaining:
            self.segment_queue.put((remaining, self.segment_num))

        self.segment_queue.join()
        for _ in self.consumers:
            self.segment_queue.put(None)
        for thread in self.consumer_threads:
            thread.join(timeout=30)
            if thread.is_alive():
                print(f"Warning: {thread.name} timeout", file=sys.stderr)

        for consumer in self.consumers:
            try:
                consumer.on_recording_end()
            except Exception as e:
                print(f"[{consumer.__class__.__name__}] End error: {e}", file=sys.stderr)

        self.audio_source.close_stream()
