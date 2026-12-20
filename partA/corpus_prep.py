#!/usr/bin/env python3
"""
corpus_prep.py -- Reproducibly download and extract the 4-language parallel FLORES-200 dev corpus.
Source: Official Meta NLLB release (https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz).
Languages: English (eng_Latn), Hindi (hin_Deva), Kannada (kan_Knda), Tamil (tam_Taml).
"""
import io
import tarfile
import unicodedata
from pathlib import Path

import requests

URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
LANGS = [
    ("eng", "eng_Latn"),
    ("hin", "hin_Deva"),
    ("kan", "kan_Knda"),
    ("tam", "tam_Taml"),
]
OUT_DIR = Path(__file__).resolve().parent / "corpus"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {URL} ...")
    r = requests.get(URL, timeout=120)
    r.raise_for_status()
    wanted = {f"/dev/{code}.dev": short for short, code in LANGS}
    counts = {}
    with tarfile.open(fileobj=io.BytesIO(r.content), mode="r:gz") as tf:
        for member in tf.getmembers():
            for suffix, short in wanted.items():
                if member.name.endswith(suffix) or member.name == suffix.lstrip("/"):
                    text = tf.extractfile(member).read().decode("utf-8")
                    lines = [unicodedata.normalize("NFC", l.strip()) for l in text.splitlines() if l.strip()]
                    out_path = OUT_DIR / f"{short}_flores_dev.txt"
                    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
                    counts[short] = len(lines)
                    print(f"  {short} ({member.name}): {len(lines)} lines -> {out_path.name}")
    assert len(counts) == len(LANGS), f"Missing languages: {set(wanted.values()) - set(counts)}"
    assert len(set(counts.values())) == 1, f"Non-parallel counts: {counts}"
    print(f"Verified 1:1 parallel corpus: {next(iter(counts.values()))} sentences x {len(LANGS)} languages.")


if __name__ == "__main__":
    main()
