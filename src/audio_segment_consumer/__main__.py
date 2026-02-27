"""
CLI entry point for audio_segment_consumer.

Usage:
    uv run -m audio_segment_consumer timed  --duration 30
    uv run -m audio_segment_consumer vad    --pause-threshold 1.0
"""
import argparse
import sys

from .audio_source import SystemAudioSource


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Record system audio via WASAPI loopback."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ── timed ────────────────────────────────────────────────────────
    timed = sub.add_parser("timed", help="Record for a fixed duration")
    timed.add_argument(
        "-d", "--duration",
        type=float, default=30.0,
        help="Recording duration in seconds (default: 30)",
    )
    timed.add_argument(
        "-o", "--output-dir",
        type=str, default="recordings",
        help="Output directory (default: recordings)",
    )
    timed.add_argument(
        "-f", "--filename",
        type=str, default=None,
        help="Output filename (default: auto-generated with timestamp)",
    )

    # ── vad ──────────────────────────────────────────────────────────
    vad = sub.add_parser("vad", help="Record with voice-activity-based segmentation")
    vad.add_argument(
        "-o", "--output-dir",
        type=str, default="recordings",
        help="Output directory (default: recordings)",
    )
    vad.add_argument(
        "--pause-threshold",
        type=float, default=1.0,
        help="Pause duration to split audio (default: 1.0)",
    )
    vad.add_argument(
        "--silence-threshold",
        type=int, default=500,
        help="Silence detection threshold (default: 500)",
    )
    vad.add_argument(
        "--max-segment-duration",
        type=float, default=60.0,
        help="Max segment duration in seconds (default: 60.0)",
    )

    return parser


def _run_timed(args: argparse.Namespace) -> int:
    from .timed_recorder import TimedRecorder

    source = SystemAudioSource()
    recorder = TimedRecorder(source, output_dir=args.output_dir)
    try:
        recorder.record(duration=args.duration, filename=args.filename)
        return 0
    except KeyboardInterrupt:
        return 0
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


def _run_vad(args: argparse.Namespace) -> int:
    from .consumer import FileAudioConsumer
    from .orchestrator import CallCenterVoice
    from .vad import VoiceActivityDetector

    source = SystemAudioSource()
    consumer = FileAudioConsumer(output_dir=args.output_dir)
    vad = VoiceActivityDetector(
        pause_threshold=args.pause_threshold,
        silence_threshold=args.silence_threshold,
        max_segment_duration=args.max_segment_duration,
    )
    orchestrator = CallCenterVoice(source, vad, consumer)
    try:
        orchestrator.start_recording()
        return 0
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()

    if args.command == "timed":
        return _run_timed(args)
    elif args.command == "vad":
        return _run_vad(args)

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
