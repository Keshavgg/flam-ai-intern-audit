#!/usr/bin/env python3
"""
audit_experiments.py -- Isolated, evidence-backed audit experiments for v0 fertility.py
Every claimed flaw is measured with exact before/after numbers and delta direction/magnitude.
"""
import sys
import unicodedata
from pathlib import Path

import regex as re

# Import v0 fertility.py verbatim without modifying it
STARTER = Path(__file__).resolve().parent / "starter_ref"
sys.path.insert(0, str(STARTER))
import fertility as v0  # noqa: E402


def count_graphemes(s: str) -> int:
    return len(re.findall(r"\X", s))


def analyze_custom(
    lines,
    encode,
    *,
    lowercase=True,
    split_on_space=True,
    macro_avg=True,
    norm="NFC",
):
    raw_lines = [unicodedata.normalize(norm, l) if norm else l for l in lines]
    per_fert, per_tpc = [], []
    tot_tok = tot_words = tot_chars = tot_bytes = tot_graph = 0
    for line in raw_lines:
        if lowercase:
            line = line.lower()
        tokens = encode(line)
        words = line.split(" ") if split_on_space else line.split()
        chars = len(line)
        nbytes = len(line.encode("utf-8"))
        ngraph = count_graphemes(line)
        per_fert.append(len(tokens) / len(words))
        per_tpc.append(len(tokens) / chars)
        tot_tok += len(tokens)
        tot_words += len(words)
        tot_chars += chars
        tot_bytes += nbytes
        tot_graph += ngraph
    n = len(lines)
    if macro_avg:
        fert = sum(per_fert) / n
        tpc = sum(per_tpc) / n
    else:
        fert = tot_tok / tot_words
        tpc = tot_tok / tot_chars
    return {
        "fert": fert,
        "tpc": tpc,
        "tot_tok": tot_tok,
        "tot_words": tot_words,
        "tot_chars": tot_chars,
        "tot_bytes": tot_bytes,
        "tot_graph": tot_graph,
        "tok_per_sent": tot_tok / n,
        "tok_per_byte": tot_tok / tot_bytes,
        "tok_per_graph": tot_tok / tot_graph,
    }


def main():
    eng_path = STARTER / "corpus_sample" / "eng_sample.txt"
    hin_path = STARTER / "corpus_sample" / "hin_sample.txt"
    eng_raw = [l.strip() for l in eng_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    hin_raw = [l.strip() for l in hin_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    enc = v0.load_tokenizer("gpt2")

    # 0. Exact v0 baseline
    base_e = analyze_custom(eng_raw, enc, lowercase=True, split_on_space=True, macro_avg=True, norm="NFC")
    base_h = analyze_custom(hin_raw, enc, lowercase=True, split_on_space=True, macro_avg=True, norm="NFC")
    base_ratio = base_h["fert"] / base_e["fert"]
    print("=== 0. EXACT v0 BASELINE (gpt2 on sample corpora) ===")
    print(f"eng: fert={base_e['fert']:.4f} tok/word, tok/char={base_e['tpc']:.4f}, total_tok={base_e['tot_tok']}, total_words={base_e['tot_words']}")
    print(f"hin: fert={base_h['fert']:.4f} tok/word, tok/char={base_h['tpc']:.4f}, total_tok={base_h['tot_tok']}, total_words={base_h['tot_words']}")
    print(f"ratio (hin/eng): fert={base_ratio:.4f}x, tok/char={base_h['tpc']/base_e['tpc']:.4f}x")
    print(f"Sanity check vs REPORT_v0.md: eng 1.27 vs {base_e['fert']:.2f}, hin 7.45 vs {base_h['fert']:.2f}, ratio 5.89x vs {base_ratio:.2f}x")

    # 1. Bug: line.split(" ") vs line.split() (double spaces create empty word tokens)
    print("\n=== 1. ISOLATED EXPERIMENT: split(' ') vs split() ===")
    fix_split_e = analyze_custom(eng_raw, enc, lowercase=True, split_on_space=False, macro_avg=True, norm="NFC")
    fix_split_h = analyze_custom(hin_raw, enc, lowercase=True, split_on_space=False, macro_avg=True, norm="NFC")
    print(f"eng: {base_e['fert']:.4f} -> {fix_split_e['fert']:.4f} (delta={fix_split_e['fert']-base_e['fert']:+.4f}, {(fix_split_e['fert']/base_e['fert']-1)*100:+.2f}%)")
    print(f"hin: {base_h['fert']:.4f} -> {fix_split_h['fert']:.4f} (delta={fix_split_h['fert']-base_h['fert']:+.4f}, {(fix_split_h['fert']/base_h['fert']-1)*100:+.2f}%)")
    print(f"ratio: {base_ratio:.4f}x -> {fix_split_h['fert']/fix_split_e['fert']:.4f}x")
    for name, lines in [("eng", eng_raw), ("hin", hin_raw)]:
        for i, l in enumerate(lines, 1):
            if len(l.split(" ")) != len(l.split()):
                print(f"  Double-space hit: {name} line {i}: split(' ')={len(l.split(' '))}, split()={len(l.split())} | {l!r}")
                # Check if double space ALSO adds extra tokens in gpt2
                l_single = " ".join(l.split())
                print(f"    gpt2 tokens: with double-space={len(enc(l.lower()))}, collapsed single-space={len(enc(l_single.lower()))}")

    # 2. Bug: line.lower() destroys English casing while Hindi is uncased
    print("\n=== 2. ISOLATED EXPERIMENT: line.lower() vs preserve case ===")
    fix_case_e = analyze_custom(eng_raw, enc, lowercase=False, split_on_space=True, macro_avg=True, norm="NFC")
    fix_case_h = analyze_custom(hin_raw, enc, lowercase=False, split_on_space=True, macro_avg=True, norm="NFC")
    print(f"eng fert: {base_e['fert']:.4f} -> {fix_case_e['fert']:.4f} (delta={fix_case_e['fert']-base_e['fert']:+.4f}, {(fix_case_e['fert']/base_e['fert']-1)*100:+.2f}%)")
    print(f"eng total_tok: {base_e['tot_tok']} -> {fix_case_e['tot_tok']} (delta={fix_case_e['tot_tok']-base_e['tot_tok']:+d})")
    print(f"hin fert: {base_h['fert']:.4f} -> {fix_case_h['fert']:.4f} (delta={fix_case_h['fert']-base_h['fert']:+.4f})")
    print(f"ratio: {base_ratio:.4f}x -> {fix_case_h['fert']/fix_case_e['fert']:.4f}x")
    for i, l in enumerate(eng_raw, 1):
        t_lo = enc(l.lower())
        t_orig = enc(l)
        if len(t_lo) != len(t_orig):
            print(f"  eng line {i}: lower={len(t_lo)} tok vs orig={len(t_orig)} tok | {l}")

    # 3. Bug: Macro average (mean of per-line ratios) vs Micro average (sum tok / sum words)
    print("\n=== 3. ISOLATED EXPERIMENT: macro avg vs micro avg ===")
    fix_micro_e = analyze_custom(eng_raw, enc, lowercase=True, split_on_space=True, macro_avg=False, norm="NFC")
    fix_micro_h = analyze_custom(hin_raw, enc, lowercase=True, split_on_space=True, macro_avg=False, norm="NFC")
    print(f"eng fert: {base_e['fert']:.4f} -> {fix_micro_e['fert']:.4f} (delta={fix_micro_e['fert']-base_e['fert']:+.4f}, {(fix_micro_e['fert']/base_e['fert']-1)*100:+.2f}%)")
    print(f"hin fert: {base_h['fert']:.4f} -> {fix_micro_h['fert']:.4f} (delta={fix_micro_h['fert']-base_h['fert']:+.4f}, {(fix_micro_h['fert']/base_h['fert']-1)*100:+.2f}%)")
    print(f"ratio: {base_ratio:.4f}x -> {fix_micro_h['fert']/fix_micro_e['fert']:.4f}x")

    # 4. Suspicious-but-check: unicodedata.normalize("NFC", line) vs raw vs NFD
    print("\n=== 4. ISOLATED EXPERIMENT: NFC vs raw (None) vs NFD ===")
    for nm in [None, "NFC", "NFD"]:
        re_e = analyze_custom(eng_raw, enc, lowercase=False, split_on_space=False, macro_avg=False, norm=nm)
        re_h = analyze_custom(hin_raw, enc, lowercase=False, split_on_space=False, macro_avg=False, norm=nm)
        print(f"norm={str(nm):<4} | eng tok={re_e['tot_tok']} chars={re_e['tot_chars']} bytes={re_e['tot_bytes']} | hin tok={re_h['tot_tok']} chars={re_h['tot_chars']} bytes={re_h['tot_bytes']}")
    for i, r in enumerate(hin_raw, 1):
        nfc = unicodedata.normalize("NFC", r)
        nfd = unicodedata.normalize("NFD", r)
        if r != nfc or r != nfd:
            print(f"  hin line {i}: raw==nfc? {r==nfc} | tok(raw)={len(enc(r))} tok(nfc)={len(enc(nfc))} tok(nfd)={len(enc(nfd))} | chars(raw)={len(r)} chars(nfc)={len(nfc)} chars(nfd)={len(nfd)}")

    # 5. Denominator audit on sample corpora (codepoints vs graphemes vs UTF-8 bytes vs parallel?)
    print("\n=== 5. DENOMINATOR CHECK (preserve case, split(), micro) ===")
    clean_e = analyze_custom(eng_raw, enc, lowercase=False, split_on_space=False, macro_avg=False, norm="NFC")
    clean_h = analyze_custom(hin_raw, enc, lowercase=False, split_on_space=False, macro_avg=False, norm="NFC")
    print(f"eng: {clean_e}")
    print(f"hin: {clean_h}")
    print(f"hin/eng ratios -> tok/word: {clean_h['fert']/clean_e['fert']:.3f}x | tok/codepoint: {clean_h['tpc']/clean_e['tpc']:.3f}x | tok/grapheme: {clean_h['tok_per_graph']/clean_e['tok_per_graph']:.3f}x | tok/byte: {clean_h['tok_per_byte']/clean_e['tok_per_byte']:.3f}x | tok/sent: {clean_h['tok_per_sent']/clean_e['tok_per_sent']:.3f}x")

    # 6. Check if eng_sample.txt and hin_sample.txt are actually parallel!
    print("\n=== 6. PARALLELISM CHECK (line-by-line) ===")
    for i, (el, hl) in enumerate(zip(eng_raw, hin_raw), 1):
        print(f"  L{i:02d}: {el:<62} || {hl}")


if __name__ == "__main__":
    main()
