"""
Opus encoder / decoder built on the ctypes bindings shipped with PyOgg.

Opus requires fixed frame durations (2.5, 5, 10, 20, 40, 60 ms) and only
supports sample rates of 8000, 12000, 16000, 24000, 48000 Hz.
We default to 20 ms frames which is the sweet spot for latency vs. quality.

Wire format
-----------
Each WebSocket binary message contains one or more *length-prefixed* Opus
packets:

    [4-byte little-endian uint32: packet length N][N bytes of Opus data] ...

The decoder reads them back in order and concatenates the resulting PCM.
"""
import ctypes
import struct

import numpy as np
from pyogg import opus

OPUS_FRAME_MS = 20
_MAX_PACKET_BYTES = 4000


def opus_frame_size(sample_rate: int) -> int:
    """Number of samples per channel in one Opus frame."""
    return sample_rate * OPUS_FRAME_MS // 1000


class OpusEncoder:
    """Encodes mono int16 PCM into Opus packets."""

    def __init__(self, sample_rate: int = 48000, channels: int = 1, bitrate: int = 32000):
        if channels != 1:
            raise ValueError("OpusEncoder only supports mono (channels=1)")

        self._sample_rate = sample_rate
        self._channels = channels
        self._frame_size = opus_frame_size(sample_rate)

        err = ctypes.c_int()
        self._enc = opus.opus_encoder_create(
            sample_rate, channels, opus.OPUS_APPLICATION_VOIP, ctypes.byref(err),
        )
        if err.value != opus.OPUS_OK:
            raise RuntimeError(f"opus_encoder_create failed: {err.value}")

        # Set target bitrate
        opus.opus_encoder_ctl(
            self._enc, opus.OPUS_SET_BITRATE_REQUEST, ctypes.c_int32(bitrate),
        )

        self._residual = np.empty(0, dtype=np.int16)

    def encode(self, pcm: bytes) -> bytes:
        """Encode raw PCM bytes, returning length-prefixed Opus packets.

        Input PCM that doesn't fill a complete frame is buffered internally.
        """
        samples = np.frombuffer(pcm, dtype=np.int16)
        if len(self._residual) > 0:
            samples = np.concatenate([self._residual, samples])

        out_parts: list[bytes] = []
        offset = 0

        while offset + self._frame_size <= len(samples):
            frame = samples[offset : offset + self._frame_size]
            offset += self._frame_size

            pcm_ptr = frame.ctypes.data_as(ctypes.POINTER(opus.opus_int16))
            out_buf = (ctypes.c_ubyte * _MAX_PACKET_BYTES)()
            pkt_len = opus.opus_encode(
                self._enc, pcm_ptr, self._frame_size, out_buf, _MAX_PACKET_BYTES,
            )
            if pkt_len < 0:
                raise RuntimeError(f"opus_encode error: {pkt_len}")

            out_parts.append(struct.pack("<I", pkt_len))
            out_parts.append(bytes(out_buf[:pkt_len]))

        self._residual = samples[offset:].copy()
        return b"".join(out_parts)

    def flush(self) -> bytes:
        """Encode any remaining buffered samples by zero-padding to a full frame."""
        if len(self._residual) == 0:
            return b""
        padded = np.zeros(self._frame_size, dtype=np.int16)
        padded[: len(self._residual)] = self._residual
        self._residual = np.empty(0, dtype=np.int16)

        pcm_ptr = padded.ctypes.data_as(ctypes.POINTER(opus.opus_int16))
        out_buf = (ctypes.c_ubyte * _MAX_PACKET_BYTES)()
        pkt_len = opus.opus_encode(
            self._enc, pcm_ptr, self._frame_size, out_buf, _MAX_PACKET_BYTES,
        )
        if pkt_len < 0:
            raise RuntimeError(f"opus_encode error: {pkt_len}")

        return struct.pack("<I", pkt_len) + bytes(out_buf[:pkt_len])

    def destroy(self) -> None:
        if self._enc is not None:
            opus.opus_encoder_destroy(self._enc)
            self._enc = None


class OpusDecoder:
    """Decodes length-prefixed Opus packets back to mono int16 PCM bytes."""

    def __init__(self, sample_rate: int = 48000, channels: int = 1):
        if channels != 1:
            raise ValueError("OpusDecoder only supports mono (channels=1)")

        self._sample_rate = sample_rate
        self._channels = channels
        self._frame_size = opus_frame_size(sample_rate)

        err = ctypes.c_int()
        self._dec = opus.opus_decoder_create(
            sample_rate, channels, ctypes.byref(err),
        )
        if err.value != opus.OPUS_OK:
            raise RuntimeError(f"opus_decoder_create failed: {err.value}")

        self._residual = b""

    def decode(self, data: bytes) -> bytes:
        """Decode length-prefixed Opus packets, returning raw PCM int16 bytes."""
        buf = self._residual + data
        self._residual = b""
        offset = 0
        pcm_parts: list[bytes] = []

        while offset + 4 <= len(buf):
            pkt_len = struct.unpack_from("<I", buf, offset)[0]
            if offset + 4 + pkt_len > len(buf):
                break
            offset += 4
            pkt_data = buf[offset : offset + pkt_len]
            offset += pkt_len

            pkt_buf = (ctypes.c_ubyte * pkt_len)(*pkt_data)
            out = (opus.opus_int16 * self._frame_size)()
            decoded_samples = opus.opus_decode(
                self._dec, pkt_buf, pkt_len, out, self._frame_size, 0,
            )
            if decoded_samples < 0:
                raise RuntimeError(f"opus_decode error: {decoded_samples}")

            pcm_parts.append(
                np.ctypeslib.as_array(out)[:decoded_samples].tobytes()
            )

        if offset < len(buf):
            self._residual = buf[offset:]

        return b"".join(pcm_parts)

    def destroy(self) -> None:
        if self._dec is not None:
            opus.opus_decoder_destroy(self._dec)
            self._dec = None
