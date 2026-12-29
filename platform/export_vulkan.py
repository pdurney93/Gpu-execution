# SPDX-License-Identifier: AGPL-3.0-only
"""Read CubeCL 0.11.4's SPIR-V array from a private, closed probe cache."""
import argparse
from io import BytesIO
from pathlib import Path
import sqlite3
import struct


def number(stream, major):
    header = stream.read(1)[0]
    if header >> 5 != major:
        raise ValueError("unexpected CBOR item")
    size = header & 31
    if size < 24:
        return size
    if size > 27:
        raise ValueError("indefinite CBOR item")
    raw = stream.read(1 << (size-24))
    if len(raw) != 1 << (size-24):
        raise ValueError("truncated item")
    return int.from_bytes(raw, "big")


def export(root, target, expected):
    db, = root.glob("*.db")
    matches = []
    with sqlite3.connect(db.resolve().as_uri()+"?mode=ro", uri=True) as conn:
        for value, in conn.execute("SELECT value FROM entries WHERE namespace LIKE 'vulkan/0.11.4/spirv_%'"):
            if not value.startswith(b"\xa2oentrypoint_name"):
                continue
            stream = BytesIO(value[17:])
            name = stream.read(number(stream, 3)).decode("ascii")
            if name != expected:
                continue
            prefix = b"fkernel\xa6passembled_module"
            if stream.read(len(prefix)) != prefix:
                raise ValueError("unexpected CubeCL schema")
            count = number(stream, 4)
            if not 5 <= count <= len(value):
                raise ValueError("invalid word count")
            words = [number(stream, 0) for _ in range(count)]
            if words[0] != 0x07230203:
                raise ValueError("SPIR-V header mismatch")
            matches.append(struct.pack(f"<{count}I", *words))
    payload, = matches
    with target.open("xb") as out:
        out.write(payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("entry")
    args = parser.parse_args()
    export(args.cache, args.output, args.entry)
