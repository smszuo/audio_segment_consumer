"""
CLI entry point for the transcription client.

Usage:
    uv run -m transcription_client batch   --source loopback -d 10
    uv run -m transcription_client stream  --source microphone
"""
import argparse
import sys
import time

from .recorder import AudioRecorder, AudioSource, DualAudioRecorder
from .ws_sender import TranscriptionClient


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Record audio and stream to transcription server."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ── batch (original behaviour) ───────────────────────────────────
    batch = sub.add_parser("batch", help="Record for a fixed duration, get transcription at end")
    _add_common_args(batch)
    batch.add_argument(
        "-d", "--duration", type=float, default=30.0,
        help="Recording duration in seconds (default: 30)",
    )

    # ── stream (new) ─────────────────────────────────────────────────
    stream = sub.add_parser("stream", help="Record continuously, server prints transcription in real-time")
    _add_common_args(stream)

    return parser


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--source", type=str, default="loopback",
        choices=["loopback", "microphone", "both"],
        help="Audio source (default: loopback)",
    )
    parser.add_argument(
        "--server", type=str, default="ws://127.0.0.1:8000",
        help="Transcription server base URL (default: ws://127.0.0.1:8000)",
    )
    parser.add_argument(
        "--no-compress", action="store_true", default=False,
        help="Disable Opus compression (send raw PCM)",
    )


def _create_recorder(source: AudioSource, chunk_size: int = 1024) -> AudioRecorder | DualAudioRecorder:
    if source == "both":
        return DualAudioRecorder(chunk_size=chunk_size)
    return AudioRecorder(source=source, chunk_size=chunk_size)


# ── batch mode ───────────────────────────────────────────────────────

def _run_batch(args: argparse.Namespace) -> int:
    source: AudioSource = args.source
    duration: float = args.duration
    ws_url = args.server.rstrip("/") + "/ws/transcribe"

    compress = not args.no_compress
    recorder = _create_recorder(source)
    client = TranscriptionClient(server_url=ws_url, compress=compress)
    chunk_count = 0

    def on_chunk(data: bytes) -> None:
        nonlocal chunk_count
        try:
            client.send_chunk(data)
            chunk_count += 1
        except Exception:
            pass

    try:
        recorder.start(on_chunk)
        info = recorder.stream_info
        print(f"Source: {source}")
        print(f"Sample rate: {info['sample_rate']} Hz, Channels: {info['channels']}")
        print(f"Compression: {'Opus' if compress else 'off'}")
        print(f"Duration: {duration}s  (Ctrl+C to stop early)")

        client.connect(info)
        print(f"Connected to {ws_url}")

        start = time.monotonic()
        while time.monotonic() - start < duration:
            elapsed = time.monotonic() - start
            print(
                f"\r  Recording... {int(elapsed)}/{int(duration)}s  "
                f"(chunks sent: {chunk_count})",
                end="", flush=True,
            )
            time.sleep(0.25)

    except KeyboardInterrupt:
        print("\nRecording stopped by user")
    except Exception as e:
        print(f"\nError: {e}", file=sys.stderr)
        recorder.stop()
        client.close()
        return 1
    finally:
        recorder.stop()

    print("\n\nTranscribing...")
    try:
        result = client.finish()
    except Exception as e:
        print(f"Error receiving transcription: {e}", file=sys.stderr)
        client.close()
        return 1

    _print_result(result)
    return 0


# ── stream mode ──────────────────────────────────────────────────────

def _run_stream(args: argparse.Namespace) -> int:
    source: AudioSource = args.source
    ws_url = args.server.rstrip("/") + "/ws/stream"
    compress = not args.no_compress

    recorder = _create_recorder(source)
    client = TranscriptionClient(server_url=ws_url, compress=compress)
    chunk_count = 0

    def on_chunk(data: bytes) -> None:
        nonlocal chunk_count
        try:
            client.send_chunk(data)
            chunk_count += 1
        except Exception:
            pass

    try:
        recorder.start(on_chunk)
        info = recorder.stream_info
        print(f"Source: {source}")
        print(f"Sample rate: {info['sample_rate']} Hz, Channels: {info['channels']}")
        print(f"Compression: {'Opus' if compress else 'off'}")

        client.connect(info)
        print(f"Connected to {ws_url}")
        print("Streaming... press Ctrl+C to stop\n")

        while True:
            time.sleep(0.5)

    except KeyboardInterrupt:
        print("\nStopping...")
    except Exception as e:
        print(f"\nError: {e}", file=sys.stderr)
        recorder.stop()
        client.close()
        return 1
    finally:
        recorder.stop()

    try:
        client.finish()
    except Exception:
        client.close()

    print("Done.")
    return 0


# ── result display (batch only) ─────────────────────────────────────

def _print_result(result: dict) -> None:
    print("\n" + "=" * 60)
    print("TRANSCRIPTION RESULT")
    print("=" * 60)

    text = result.get("text", "")
    if text:
        print(f"\n{text}\n")
    else:
        print("\n(no speech detected)\n")

    lang = result.get("language", "")
    prob = result.get("language_probability", 0.0)
    if lang:
        print(f"Language: {lang} (confidence: {prob:.0%})")

    segments = result.get("segments", [])
    if segments:
        print(f"\nSegments ({len(segments)}):")
        for seg in segments:
            start = seg.get("start", 0.0)
            end = seg.get("end", 0.0)
            seg_text = seg.get("text", "")
            print(f"  [{start:6.1f}s - {end:6.1f}s] {seg_text}")

    print("=" * 60)


# ── entry point ──────────────────────────────────────────────────────

def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()

    if args.command == "batch":
        return _run_batch(args)
    elif args.command == "stream":
        return _run_stream(args)

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
