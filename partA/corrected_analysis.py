#!/usr/bin/env python3
"""
corrected_analysis.py -- Corrected multilingual tokenizer benchmark (Part A3)

Fixes all v0 fertility.py flaws:
  1. Preserves original casing (no asymmetric line.lower()).
  2. Uses line.split() (collapses multiple spaces instead of creating empty words).
  3. Uses corpus-level micro-averages (sum(tokens) / sum(unit)) instead of unweighted line means.
  4. Evaluates on a true 1:1 parallel 4-language corpus (FLORES-200 dev: eng, hin, kan, tam).
  5. Reports multiple denominators: tok/word, tok/codepoint, tok/grapheme, tok/utf8_byte, tok/parallel_sent.
"""
import argparse
import json
import unicodedata
from pathlib import Path

import regex as re

CORPUS_DIR = Path(__file__).resolve().parent / "corpus"
DEFAULT_CORPORA = [
    ("eng", CORPUS_DIR / "eng_flores_dev.txt"),
    ("hin", CORPUS_DIR / "hin_flores_dev.txt"),
    ("kan", CORPUS_DIR / "kan_flores_dev.txt"),
    ("tam", CORPUS_DIR / "tam_flores_dev.txt"),
]
DEFAULT_TOKENIZERS = [
    "gpt2",
    "o200k_base",
    "hf:xlm-roberta-base",
]


def load_tokenizer(spec: str):
    if spec.startswith("hf:"):
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(spec[3:])
        return lambda s: tok.encode(s, add_special_tokens=False)
    import tiktoken

    enc = tiktoken.get_encoding(spec)
    return enc.encode


def read_lines(path: Path):
    return [
        unicodedata.normalize("NFC", line.strip())
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def measure(lines, encode):
    tot_tok = tot_words = tot_cp = tot_graph = tot_bytes = 0
    for line in lines:
        tot_tok += len(encode(line))
        tot_words += len(line.split())
        tot_cp += len(line)
        tot_graph += len(re.findall(r"\X", line))
        tot_bytes += len(line.encode("utf-8"))
    n = len(lines)
    return {
        "n_sent": n,
        "total_tokens": tot_tok,
        "tok_per_sent": tot_tok / n,
        "tok_per_word": tot_tok / tot_words,
        "tok_per_codepoint": tot_tok / tot_cp,
        "tok_per_grapheme": tot_tok / tot_graph,
        "tok_per_byte": tot_tok / tot_bytes,
        "total_words": tot_words,
        "total_codepoints": tot_cp,
        "total_graphemes": tot_graph,
        "total_bytes": tot_bytes,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", action="append", help="Tokenizer spec(s); repeatable")
    ap.add_argument("--json-out", help="Optional path to write JSON results")
    args = ap.parse_args()

    tokenizers = args.tokenizer or DEFAULT_TOKENIZERS
    corpora = [(lang, read_lines(path)) for lang, path in DEFAULT_CORPORA]
    n_set = {len(lines) for _, lines in corpora}
    assert len(n_set) == 1, f"Corpora must be parallel with equal line counts, got {n_set}"

    all_results = {}
    for spec in tokenizers:
        encode = load_tokenizer(spec)
        print(f"\n=== Tokenizer: {spec} ===")
        print(f"{'lang':<6} {'tok/sent':>10} {'(x eng)':>8} {'tok/word':>10} {'(x eng)':>8} {'tok/cp':>9} {'tok/graph':>10} {'tok/byte':>9}")
        print("-" * 78)
        res = {}
        for lang, lines in corpora:
            m = measure(lines, encode)
            res[lang] = m
        base = res["eng"]
        for lang, _ in corpora:
            m = res[lang]
            print(
                f"{lang:<6} {m['tok_per_sent']:>10.2f} {m['tok_per_sent']/base['tok_per_sent']:>7.2f}x "
                f"{m['tok_per_word']:>10.2f} {m['tok_per_word']/base['tok_per_word']:>7.2f}x "
                f"{m['tok_per_codepoint']:>9.3f} {m['tok_per_grapheme']:>10.3f} {m['tok_per_byte']:>9.3f}"
            )
        all_results[spec] = res

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(all_results, indent=2), encoding="utf-8")
        print(f"\nWrote JSON results to {args.json_out}")


if __name__ == "__main__":
    main()
