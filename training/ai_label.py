"""Machine-readable "this image is AI-generated" marker for every PNG the project delivers.

Answers the EU AI Act Article 50 duty to mark generated output in a machine-readable way (the
reading of the duty is in outputs/reports/, and its dates should be checked against the final
text). What this is and is not, so nobody over-claims it:

- It is three PNG tEXt chunks: AIGenerated, DigitalSourceType (the IPTC term
  "trainedAlgorithmicMedia", the value other tools already look for) and Generator.
- It is NOT a signed provenance manifest (C2PA). Anyone can strip or forge it. It makes honest
  tools and platforms able to tell; it does not stop a bad actor.
- Stdlib only (struct + zlib), so it runs in the Pillow-free dev venv and inside ComfyUI\\.venv.
- Idempotent, and a non-PNG or damaged buffer is returned unchanged rather than raising: a label
  failure must never throw away a finished generation (the same rule as comfyui_client's retries).

Applied at the points where bytes become files: comfyui_client._download_output (every ComfyUI
result) and the PIL re-saves that would otherwise drop the chunks.
"""

import os
import struct
import zlib

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
GENERATOR = "AI-Image-Lab"
LABEL = (
    ("AIGenerated", "true"),
    ("DigitalSourceType", "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"),
    ("Generator", GENERATOR),
)


def _chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def _chunks(data: bytes):
    """Yield (kind, start, end) for each chunk; stops quietly at the first malformed one."""
    pos = len(PNG_MAGIC)
    while pos + 8 <= len(data):
        (length,) = struct.unpack(">I", data[pos : pos + 4])
        end = pos + 12 + length
        if end > len(data):
            return
        yield data[pos + 4 : pos + 8], pos, end
        pos = end


def read_label(data: bytes) -> dict[str, str]:
    """The label keys found in a PNG buffer ({} for none, or for anything that is not a PNG)."""
    if not data.startswith(PNG_MAGIC):
        return {}
    found = {}
    wanted = {k for k, _ in LABEL}
    for kind, start, end in _chunks(data):
        if kind == b"tEXt":
            key, _, value = data[start + 8 : end - 4].partition(b"\x00")
            name = key.decode("latin-1")
            if name in wanted:
                found[name] = value.decode("latin-1")
    return found


def is_labelled(data: bytes) -> bool:
    return read_label(data) == dict(LABEL)


def stamp_png_bytes(data: bytes) -> bytes:
    """`data` with the label inserted before IEND; unchanged if already labelled or not a PNG."""
    if not data.startswith(PNG_MAGIC) or is_labelled(data):
        return data
    iend = None
    for kind, start, _end in _chunks(data):
        if kind == b"IEND":
            iend = start
    if iend is None:
        return data
    block = b"".join(_chunk(b"tEXt", k.encode("latin-1") + b"\x00" + v.encode("latin-1")) for k, v in LABEL)
    return data[:iend] + block + data[iend:]


def stamp_file(path) -> bool:
    """Label the PNG at `path` in place. True if the file is labelled afterwards; never raises."""
    try:
        with open(path, "rb") as f:
            data = f.read()
        out = stamp_png_bytes(data)
        if out is not data:
            tmp = f"{path}.label.tmp"
            with open(tmp, "wb") as f:
                f.write(out)
            os.replace(tmp, path)
        return is_labelled(out)
    except OSError:
        return False
