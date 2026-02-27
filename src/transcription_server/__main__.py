"""
CLI entry point for the transcription server.

Usage:
    uv run -m transcription_server serve --backend openai
    uv run -m transcription_server serve --backend local --whisper-model base.en
"""
import argparse
import logging
import os
import sys

import uvicorn


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audio transcription WebSocket server")
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="Start the transcription server")
    serve.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    serve.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    serve.add_argument("--log-level", type=str, default="info", help="Log level (default: info)")
    serve.add_argument("--backend", type=str, choices=["openai", "local"], default="openai",
                       help="Transcription backend: 'openai' (remote API) or 'local' (whisper.cpp) (default: openai)")

    openai_group = serve.add_argument_group("OpenAI backend options")
    openai_group.add_argument("--openai-api-key", type=str, default=None,
                              help="OpenAI API key (default: env OPENAI_API_KEY)")
    openai_group.add_argument("--openai-base-url", type=str, default=None,
                              help="OpenAI base URL (default: env OPENAI_BASE_URL)")
    openai_group.add_argument("--openai-model", type=str, default="whisper-1",
                              help="OpenAI Whisper model (default: whisper-1)")

    local_group = serve.add_argument_group("Local whisper.cpp backend options")
    local_group.add_argument("--whisper-model", type=str, default="base.en",
                             help="whisper.cpp model name or path to .bin file (default: base.en)")
    local_group.add_argument("--whisper-threads", type=int, default=4,
                             help="Number of threads for whisper.cpp inference (default: 4)")

    return parser


def _run_serve(args: argparse.Namespace) -> None:
    from .app import create_app
    from .transcriber import LocalTranscriber, OpenAITranscriber

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO))

    if args.backend == "openai":
        api_key = args.openai_api_key or os.environ.get("OPENAI_API_KEY")
        base_url = args.openai_base_url or os.environ.get("OPENAI_BASE_URL")
        if not api_key:
            print("Error: --openai-api-key or OPENAI_API_KEY env var is required for openai backend",
                  file=sys.stderr)
            sys.exit(1)
        transcriber = OpenAITranscriber(
            api_key=api_key,
            base_url=base_url,
            model=args.openai_model,
        )
    else:
        transcriber = LocalTranscriber(
            model=args.whisper_model,
            n_threads=args.whisper_threads,
        )

    app = create_app(transcriber=transcriber)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if args.command == "serve":
        _run_serve(args)


if __name__ == "__main__":
    main()
