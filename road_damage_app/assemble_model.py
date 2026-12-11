"""Rebuild ResNet50_best.pth from the parts in model_parts/.

GitHub refuses files over 100 MB, so the 166 MB checkpoint is stored as
smaller parts. This joins them and checks the SHA-256 against
model_parts/SHA256. It does nothing if a correct checkpoint is already there.
"""
import hashlib
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
PARTS = BASE / "model_parts"
TARGET = BASE / "ResNet50_best.pth"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    expected = (PARTS / "SHA256").read_text().split()[0]
    if TARGET.exists() and sha256(TARGET) == expected:
        print("ResNet50_best.pth already present and verified.")
        return 0
    parts = sorted(PARTS.glob("ResNet50_best.pth.part*"))
    if not parts:
        print("No model parts found in model_parts/.", file=sys.stderr)
        return 1
    tmp = TARGET.with_suffix(".pth.tmp")
    with open(tmp, "wb") as out:
        for part in parts:
            out.write(part.read_bytes())
    if sha256(tmp) != expected:
        tmp.unlink()
        print("Checksum mismatch: the model parts are incomplete or damaged.", file=sys.stderr)
        return 1
    tmp.replace(TARGET)
    print(f"Rebuilt ResNet50_best.pth from {len(parts)} parts; checksum verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
