"""Download the model files into models/ and check their SHA-256. Nothing else is downloaded at run time,
except faster-whisper's `small` model, which faster-whisper fetches itself from Hugging Face on first use
(or put a CTranslate2 copy in models/whisper-small)."""

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

OWW = "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/"
KOKORO = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
FILES = {
    "features/melspectrogram.onnx": (OWW + "melspectrogram.onnx",
                                     "ba2b0e0f8b7b875369a2c89cb13360ff53bac436f2895cced9f479fa65eb176f"),
    "features/embedding_model.onnx": (OWW + "embedding_model.onnx",
                                      "70d164290c1d095d1d4ee149bc5e00543250a7316b59f31d056cff7bd3075c1f"),
    "kokoro/kokoro-v1.0.int8.onnx": (KOKORO + "kokoro-v1.0.int8.onnx",
                                     "6e742170d309016e5891a994e1ce1559c702a2ccd0075e67ef7157974f6406cb"),
    "kokoro/voices-v1.0.bin": (KOKORO + "voices-v1.0.bin",
                               "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d"),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dest", default="models")
    ap.add_argument("--only", choices=["features", "kokoro"], help="fetch one group only")
    a = ap.parse_args()
    bad = 0
    for rel, (url, want) in FILES.items():
        if a.only and not rel.startswith(a.only):
            continue
        path = Path(a.dest) / rel
        if not (path.exists() and sha256(path) == want):
            path.parent.mkdir(parents=True, exist_ok=True)
            print("downloading", url, flush=True)
            tmp = path.with_suffix(path.suffix + ".part")
            urllib.request.urlretrieve(url, tmp)   # noqa: S310 (fixed https URLs above)
            tmp.replace(path)
        ok = sha256(path) == want
        bad += not ok
        print("ok  " if ok else "BAD ", rel)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
