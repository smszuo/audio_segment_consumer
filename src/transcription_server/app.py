"""
FastAPI application with WebSocket endpoints for audio transcription.

Endpoints:
    /ws/transcribe  -- batch: accumulate all audio, transcribe once at the end
    /ws/stream      -- chunked streaming: buffer ~1 s of audio, transcribe via
                       the Whisper REST API, print result, repeat
    /ws/viewer      -- browser viewer: receives live transcription text
    GET /           -- HTML page that connects to /ws/viewer
"""
import asyncio
import json
import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import asdict

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

from opus_codec import OpusDecoder

from .transcriber import TranscriberProtocol

logger = logging.getLogger(__name__)

SILENCE_RMS_THRESHOLD = 200
STREAM_CHUNK_SECONDS = 5.0

_viewers: set[WebSocket] = set()


async def _broadcast(text: str, seq: int) -> None:
    """Send transcription text to all connected viewer WebSockets."""
    payload = json.dumps({"seq": seq, "text": text})
    stale: list[WebSocket] = []
    for ws in _viewers:
        try:
            await ws.send_text(payload)
        except Exception:
            stale.append(ws)
    for ws in stale:
        _viewers.discard(ws)


def create_app(
    transcriber: TranscriberProtocol,
) -> FastAPI:
    _transcriber = transcriber

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        app.state.transcriber = _transcriber
        yield

    app = FastAPI(title="Transcription Server", lifespan=lifespan)
    _register_routes(app)
    return app


# ── audio helpers ─────────────────────────────────────────────────────

def _make_decoder(config: dict) -> OpusDecoder | None:
    if config.get("format") != "opus":
        return None
    return OpusDecoder(
        sample_rate=config.get("sample_rate", 48000),
        channels=config.get("channels", 1),
    )


def _decode_audio(raw: bytes, decoder: OpusDecoder | None) -> bytes:
    if decoder is None:
        return raw
    return decoder.decode(raw)


def _is_silence(pcm_bytes: bytes, threshold: float = SILENCE_RMS_THRESHOLD) -> bool:
    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float64)
    if len(samples) == 0:
        return True
    return np.sqrt(np.mean(samples ** 2)) < threshold


def _to_mono(pcm_bytes: bytes, channels: int) -> bytes:
    if channels <= 1:
        return pcm_bytes
    samples = np.frombuffer(pcm_bytes, dtype=np.int16)
    return samples.reshape(-1, channels).mean(axis=1).astype(np.int16).tobytes()


# ── routes ────────────────────────────────────────────────────────────

def _register_routes(app: FastAPI) -> None:

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok"}

    # ── live transcript viewer page ───────────────────────────────────
    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return _VIEWER_HTML

    # ── viewer WebSocket ──────────────────────────────────────────────
    @app.websocket("/ws/viewer")
    async def ws_viewer(ws: WebSocket) -> None:
        await ws.accept()
        _viewers.add(ws)
        logger.info("Viewer connected (%d total)", len(_viewers))
        try:
            while True:
                await ws.receive_text()
        except (WebSocketDisconnect, asyncio.CancelledError):
            pass
        finally:
            _viewers.discard(ws)
            logger.info("Viewer disconnected (%d remaining)", len(_viewers))

    # ── batch endpoint ────────────────────────────────────────────────
    @app.websocket("/ws/transcribe")
    async def ws_transcribe(ws: WebSocket) -> None:
        await ws.accept()
        transcriber: TranscriberProtocol = ws.app.state.transcriber

        config = await _receive_config(ws)
        if config is None:
            return

        sample_rate = config.get("sample_rate", 48000)
        channels = config.get("channels", 2)
        sample_width = config.get("sample_width", 2)
        decoder = _make_decoder(config)

        if decoder is not None:
            logger.info("Client using Opus compression")

        audio_buffer = bytearray()

        try:
            while True:
                message = await ws.receive()
                if message["type"] == "websocket.disconnect":
                    break
                if "text" in message:
                    if message["text"].strip().lower() == "stop":
                        break
                    continue
                if "bytes" in message:
                    pcm = _decode_audio(message["bytes"], decoder)
                    audio_buffer.extend(pcm)
        except WebSocketDisconnect:
            pass
        finally:
            if decoder is not None:
                decoder.destroy()

        if not audio_buffer or _is_silence(bytes(audio_buffer)):
            await _safe_send(ws, {"text": "", "segments": [], "language": "", "language_probability": 0.0})
            return

        logger.info("Transcribing %d bytes of audio ...", len(audio_buffer))
        result = transcriber.transcribe(
            pcm_bytes=bytes(audio_buffer),
            sample_rate=sample_rate,
            channels=channels,
            sample_width=sample_width,
        )
        await _safe_send(ws, asdict(result))

    # ── chunked streaming endpoint ────────────────────────────────────
    @app.websocket("/ws/stream")
    async def ws_stream(ws: WebSocket) -> None:
        await ws.accept()
        transcriber: TranscriberProtocol = ws.app.state.transcriber

        config = await _receive_config(ws)
        if config is None:
            return

        sample_rate = config.get("sample_rate", 48000)
        channels = config.get("channels", 2)
        decoder = _make_decoder(config)

        if decoder is not None:
            logger.info("Client using Opus compression")

        chunk_byte_limit = int(sample_rate * STREAM_CHUNK_SECONDS) * 2

        segment_counter = 0
        audio_buffer = bytearray()
        pending_tasks: set[asyncio.Task] = set()

        async def _transcribe_and_broadcast(
            chunk: bytes, seq: int,
        ) -> None:
            try:
                result = await asyncio.to_thread(
                    transcriber.transcribe,
                    pcm_bytes=chunk,
                    sample_rate=sample_rate,
                    channels=1,
                    sample_width=2,
                )
                text = result.text.strip()
                if text:
                    await _broadcast(text, seq)
            except Exception:
                logger.debug("Transcription failed for chunk %d", seq)

        try:
            while True:
                message = await ws.receive()

                if message["type"] == "websocket.disconnect":
                    break

                if "text" in message:
                    if message["text"].strip().lower() == "stop":
                        break
                    continue

                if "bytes" not in message:
                    continue

                pcm = _decode_audio(message["bytes"], decoder)
                mono = _to_mono(pcm, channels)
                audio_buffer.extend(mono)

                if len(audio_buffer) < chunk_byte_limit:
                    continue

                chunk = bytes(audio_buffer)
                audio_buffer.clear()

                if _is_silence(chunk):
                    continue

                segment_counter += 1
                task = asyncio.create_task(
                    _transcribe_and_broadcast(chunk, segment_counter),
                )
                pending_tasks.add(task)
                task.add_done_callback(pending_tasks.discard)

        except (WebSocketDisconnect, asyncio.CancelledError):
            pass
        except Exception:
            logger.exception("Error in /ws/stream")
        finally:
            if decoder is not None:
                decoder.destroy()

            if audio_buffer and not _is_silence(bytes(audio_buffer)):
                segment_counter += 1
                task = asyncio.create_task(
                    _transcribe_and_broadcast(bytes(audio_buffer), segment_counter),
                )
                pending_tasks.add(task)
                task.add_done_callback(pending_tasks.discard)

            if pending_tasks:
                await asyncio.gather(*pending_tasks, return_exceptions=True)

            await _safe_send(ws, {"status": "done"})


async def _receive_config(ws: WebSocket) -> dict | None:
    try:
        raw = await ws.receive_text()
        return json.loads(raw)
    except (WebSocketDisconnect, json.JSONDecodeError) as exc:
        logger.warning("Bad config message: %s", exc)
        await _safe_send(ws, {"error": "First message must be JSON config: {sample_rate, channels}"})
        return None


async def _safe_send(ws: WebSocket, data: dict) -> None:
    try:
        await ws.send_json(data)
    except Exception:
        pass


# ── inline HTML for the viewer page ──────────────────────────────────

_VIEWER_HTML = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Live Transcription</title>
<style>
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    background: #0f1117;
    color: #e4e4e7;
    height: 100vh;
    display: flex;
    flex-direction: column;
  }
  header {
    padding: 1rem 1.5rem;
    border-bottom: 1px solid #27272a;
    display: flex;
    align-items: center;
    gap: 0.75rem;
    flex-shrink: 0;
  }
  header h1 {
    font-size: 1.125rem;
    font-weight: 600;
    letter-spacing: -0.01em;
  }
  .status {
    margin-left: auto;
    display: flex;
    align-items: center;
    gap: 0.5rem;
    font-size: 0.8125rem;
    color: #a1a1aa;
  }
  .dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #ef4444;
    transition: background 0.3s;
  }
  .dot.connected { background: #22c55e; }
  #transcript {
    flex: 1;
    overflow-y: auto;
    padding: 1.5rem 2rem;
    font-size: 1.1rem;
    line-height: 1.8;
    word-wrap: break-word;
  }
  .sep {
    color: #3f3f46;
    margin: 0 0.25em;
    user-select: none;
  }
  .empty-state {
    color: #52525b;
    text-align: center;
    margin-top: 4rem;
    font-size: 0.9375rem;
  }
  #transcript::-webkit-scrollbar { width: 6px; }
  #transcript::-webkit-scrollbar-track { background: transparent; }
  #transcript::-webkit-scrollbar-thumb { background: #3f3f46; border-radius: 3px; }
</style>
</head>
<body>
<header>
  <h1>Live Transcription</h1>
  <div class="status">
    <div class="dot" id="dot"></div>
    <span id="statusText">Connecting...</span>
  </div>
</header>
<div id="transcript">
  <span class="empty-state" id="emptyState">Waiting for transcription...</span>
</div>
<script>
(function() {
  var transcript = document.getElementById("transcript");
  var emptyState = document.getElementById("emptyState");
  var dot = document.getElementById("dot");
  var statusText = document.getElementById("statusText");
  var count = 0;

  function connect() {
    var proto = location.protocol === "https:" ? "wss:" : "ws:";
    var ws = new WebSocket(proto + "//" + location.host + "/ws/viewer");

    ws.onopen = function() {
      dot.classList.add("connected");
      statusText.textContent = "Connected";
    };

    ws.onclose = function() {
      dot.classList.remove("connected");
      statusText.textContent = "Disconnected - reconnecting...";
      setTimeout(connect, 2000);
    };

    ws.onmessage = function(evt) {
      var msg = JSON.parse(evt.data);
      if (emptyState) { emptyState.remove(); emptyState = null; }
      if (count > 0) {
        var sep = document.createElement("span");
        sep.className = "sep";
        sep.textContent = "|";
        transcript.appendChild(sep);
      }
      var span = document.createElement("span");
      span.appendChild(document.createTextNode(msg.text));
      transcript.appendChild(span);
      transcript.scrollTop = transcript.scrollHeight;
      count++;
    };
  }

  connect();
})();
</script>
</body>
</html>
"""
