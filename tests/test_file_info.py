"""Optional file-information codes (qrstream.file_info)."""

import hashlib

import pytest

from qrstream import file_info
from qrstream.cli import _report_file_info
from qrstream.decoder import _try_decode_qr_payload
from qrstream.protocol import base45_encode, pack_v4, unpack

MD5 = bytes(range(16))
SHA = bytes(range(100, 132))

# Produced by the QRStream Android app's Meta.java for INFO below.
ANDROID_TEXT = (
    "TCA3X90000001005RS000530XJ0000000300HU1100KB0*M0DY0W016C1PN1:Y16VCP.C:8"
    "DIKD$VDB/DU9E4LENWE./EGAFZLF9XFS:F2BGLMGR00$KA:IL1%E4XO734846-$6OSS:QIR"
    ".C..DJUDH9EL/C4$TJ0"
)
INFO = file_info.FileInfo(123456, 140, 888, 200000, MD5, SHA,
                          "Résumé 2026 – final.pdf")


@pytest.fixture(autouse=True)
def _clean_collector():
    file_info.collector.reset()
    yield
    file_info.collector.reset()


def test_round_trip_and_cross_implementation():
    assert file_info.parse(ANDROID_TEXT) == INFO
    assert INFO.text() == ANDROID_TEXT
    assert INFO.text().startswith(file_info.PREFIX)
    assert file_info.parse(INFO.text() + "\n") == INFO
    empty = file_info.FileInfo(1, 1, 64, 0, bytes(16), bytes(32), "")
    assert file_info.parse(empty.text()) == empty


def test_damage_and_foreign_text_rejected():
    raw = bytearray(INFO.pack())
    raw[30] ^= 1
    assert file_info.parse(base45_encode(bytes(raw)).decode()) is None
    assert file_info.parse("HELLO") is None
    assert file_info.parse(file_info.PREFIX + "::") is None


def test_not_a_block_for_existing_decoders():
    raw = INFO.pack()
    with pytest.raises(ValueError):
        unpack(raw)
    # The detection path ignores it as a block but records the information.
    assert _try_decode_qr_payload(ANDROID_TEXT) is None
    assert file_info.collector.items() == [INFO]
    # Data blocks are not mistaken for it.
    block = pack_v4(200, 64, 4, 0, 0, bytes(64), alphanumeric_qr=True)
    assert file_info.parse(base45_encode(block).decode()) is None


def test_binds_to_matching_stream_only():
    file_info.collector.observe(ANDROID_TEXT)
    ours, _ = unpack(pack_v4(123456, 888, 140, 7, 7, bytes(888)))
    other, _ = unpack(pack_v4(123457, 888, 140, 7, 7, bytes(888)))
    assert file_info.collector.for_header(ours) == INFO
    assert file_info.collector.for_header(other) is None


def test_report_verifies_output(tmp_path, capsys):
    data = b"qrstream file information\n" * 100
    out = tmp_path / "out.bin"
    out.write_bytes(data)
    block = pack_v4(len(data), 512, 6, 0, 0, bytes(512))
    good = file_info.FileInfo(len(data), 6, 512, len(data),
                              hashlib.md5(data).digest(),
                              hashlib.sha256(data).digest(), "notes.txt")
    file_info.collector.observe(good.text())
    assert _report_file_info([block], str(out)) is True
    printed = capsys.readouterr().out
    assert "notes.txt" in printed and "matches the sender" in printed

    file_info.collector.reset()
    bad = file_info.FileInfo(len(data), 6, 512, len(data), MD5, SHA, "notes.txt")
    file_info.collector.observe(bad.text())
    assert _report_file_info([block], str(out)) is False
    assert "does not match" in capsys.readouterr().err

    # No information in the stream: nothing printed, success.
    file_info.collector.reset()
    assert _report_file_info([block], str(out)) is True
    assert capsys.readouterr().out == ""
