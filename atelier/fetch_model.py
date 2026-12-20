"""Fetch the optional fine-line weights from a pinned Hugging Face revision."""

import hashlib
import tempfile
from pathlib import Path
from urllib.request import urlopen

from line_model import MODEL, SHA256

URL = (
    "https://huggingface.co/lllyasviel/Annotators/resolve/"
    "982e7edaec38759d914a963c48c4726685de7d96/sk_model.pth"
)


def main():
    if MODEL.exists():
        with MODEL.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
                raise ValueError(f"Unexpected local file, refusing to replace {MODEL}")
        print("Already verified", MODEL)
        return
    MODEL.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=MODEL.parent) as tmp:
        partial = Path(tmp) / MODEL.name
        digest = hashlib.sha256()
        with urlopen(URL, timeout=90) as response, partial.open("wb") as stream:
            while chunk := response.read(1024 * 1024):
                if stream.tell() + len(chunk) > 17173511:
                    raise ValueError("Model exceeds expected file size")
                stream.write(chunk)
                digest.update(chunk)
        if digest.hexdigest() != SHA256:
            raise ValueError("Model checksum mismatch")
        partial.replace(MODEL)
    print("Downloaded and verified", MODEL)


if __name__ == "__main__":
    main()
