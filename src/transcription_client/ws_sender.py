"""
WebSocket client that streams audio chunks to the transcription server.

When *compress=True* (the default), raw PCM is converted to mono,
Opus-encoded, and then sent. The initial config message includes
``"format": "opus"`` so the server knows to decode.
"""
import json

import numpy as np
import websockets.sync.client as ws_sync

from opus_codec import OpusEncoder


class TranscriptionClient:
    def __init__(
        self,
        server_url: str = "ws://127.0.0.1:8000/ws/transcribe",
        compress: bool = True,
    ):
        self._url = server_url
        self._ws: ws_sync.ClientConnection | None = None
        self._compress = compress
        self._encoder: OpusEncoder | None = None
        self._src_channels: int = 1

    def connect(self, stream_info: dict) -> None:
        """Open WebSocket and send the initial config message."""
        self._ws = ws_sync.connect(self._url)
        self._src_channels = stream_info.get("channels", 1)

        config = dict(stream_info)
        if self._compress:
            self._encoder = OpusEncoder(
                sample_rate=config["sample_rate"],
                channels=1,
            )
            config["format"] = "opus"
            config["channels"] = 1

        self._ws.send(json.dumps(config))

    def send_chunk(self, data: bytes) -> None:
        """Send a (possibly compressed) audio chunk."""
        if self._ws is None:
            return

        if self._encoder is not None:
            mono_data = self._to_mono(data, self._src_channels)
            encoded = self._encoder.encode(mono_data)
            if encoded:
                self._ws.send(encoded)
        else:
            self._ws.send(data)

    def finish(self) -> dict:
        """Send stop signal, receive transcription result, and close."""
        if self._ws is None:
            return {"text": "", "segments": []}

        if self._encoder is not None:
            tail = self._encoder.flush()
            if tail:
                self._ws.send(tail)
            self._encoder.destroy()
            self._encoder = None

        self._ws.send("stop")
        raw = self._ws.recv()
        self._ws.close()
        self._ws = None

        if isinstance(raw, str):
            return json.loads(raw)
        return json.loads(raw.decode())

    def close(self) -> None:
        if self._encoder is not None:
            self._encoder.destroy()
            self._encoder = None
        if self._ws is not None:
            try:
                self._ws.close()
            except Exception:
                pass
            self._ws = None

    @staticmethod
    def _to_mono(pcm: bytes, channels: int) -> bytes:
        if channels <= 1:
            return pcm
        samples = np.frombuffer(pcm, dtype=np.int16)
        mono = samples.reshape(-1, channels).mean(axis=1).astype(np.int16)
        return mono.tobytes()
