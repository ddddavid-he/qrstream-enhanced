"""Optional file-information codes ("QSM").

Some senders (the QRStream Android and iOS apps) mix one extra QR code into
the stream: in the first frame and then once every 30 frames. It carries the
original file name, the file size and the MD5/SHA-256 of the file.
The data blocks are unchanged.

Decoders that don't know this code already ignore it. ``unpack()`` rejects it
because its first byte is ``'Q'`` (0x51), not a block version. With this
module, ``qrstream decode`` reports the sender's file name and checks the
reconstructed file against the sender's checksums. Streams without the code
decode exactly as before.

Layout (big-endian), base45-encoded like V3/V4 blocks:

    off len  field
      0   3  magic "QSM"
      3   1  format version (1)
      4   8  payload size   } equal to the data blocks' header fields
     12   4  symbol count   } (filesize, block_count, blocksize), which
     16   2  symbol size    } binds the information to one stream
     18   8  file size (after decompression)
     26  16  MD5 of the file
     42  32  SHA-256 of the file
     74   2  name length L (UTF-8 bytes, may be 0)
     76   L  file name
    ...   4  CRC-32 of everything before it
"""

from __future__ import annotations

import hashlib
import struct
import threading
import zlib
from dataclasses import dataclass

from .protocol import base45_decode, base45_encode

MAGIC = b"QSM"
VERSION = 1
PERIOD = 30
_FIXED = struct.Struct(">3sBQIHQ16s32sH")  # 76 bytes
_CRC = 4
# base45 of b"QS": every file-information text starts with it, no block does.
PREFIX = base45_encode(b"QS").decode("ascii")


@dataclass(frozen=True)
class FileInfo:
    payload_size: int
    symbol_count: int
    symbol_size: int
    file_size: int
    md5: bytes
    sha256: bytes
    name: str

    def pack(self) -> bytes:
        nm = self.name.encode("utf-8")
        body = _FIXED.pack(MAGIC, VERSION, self.payload_size, self.symbol_count,
                           self.symbol_size, self.file_size, self.md5,
                           self.sha256, len(nm)) + nm
        return body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    def text(self) -> str:
        return base45_encode(self.pack()).decode("ascii")

    def matches(self, header) -> bool:
        """True when this code describes the stream with this block header."""
        return (header.filesize == self.payload_size
                and header.block_count == self.symbol_count
                and header.blocksize == self.symbol_size)


def unpack(raw: bytes) -> FileInfo | None:
    if len(raw) < _FIXED.size + _CRC:
        return None
    body, crc = raw[:-_CRC], struct.unpack(">I", raw[-_CRC:])[0]
    if zlib.crc32(body) & 0xFFFFFFFF != crc:
        return None
    (magic, version, payload, k, t, size, md5, sha,
     nlen) = _FIXED.unpack(body[:_FIXED.size])
    if magic != MAGIC or version != VERSION or _FIXED.size + nlen != len(body):
        return None
    name = body[_FIXED.size:].decode("utf-8", errors="replace")
    return FileInfo(payload, k, t, size, md5, sha, name)


def parse(text: str) -> FileInfo | None:
    """The file information in a QR text, or None if it isn't such a code."""
    if not text.startswith(PREFIX):
        return None
    try:
        raw = base45_decode(text.rstrip("\r\n\x00"))
    except (ValueError, KeyError):
        return None
    return unpack(raw)


class Collector:
    """Thread-safe store of the distinct file-information codes seen in a scan."""

    _MAX = 16

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._items: list[FileInfo] = []

    def observe(self, text: str) -> bool:
        info = parse(text)
        if info is None:
            return False
        with self._lock:
            if info not in self._items and len(self._items) < self._MAX:
                self._items.append(info)
        return True

    def reset(self) -> None:
        with self._lock:
            self._items.clear()

    def items(self) -> list[FileInfo]:
        with self._lock:
            return list(self._items)

    def for_header(self, header) -> FileInfo | None:
        for info in self.items():
            if info.matches(header):
                return info
        return None


# Filled by the decoder's detection workers during ``extract_qr_from_video``.
collector = Collector()


def file_digests(path: str) -> tuple[bytes, bytes, int]:
    """(MD5, SHA-256, size) of a file."""
    md5, sha = hashlib.md5(), hashlib.sha256()
    size = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            md5.update(chunk)
            sha.update(chunk)
            size += len(chunk)
    return md5.digest(), sha.digest(), size


def verify(info: FileInfo, path: str) -> bool:
    """Does the file at ``path`` match the sender's size and checksums?"""
    md5, sha, size = file_digests(path)
    return size == info.file_size and md5 == info.md5 and sha == info.sha256
