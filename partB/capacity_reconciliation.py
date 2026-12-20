#!/usr/bin/env python3
"""
capacity_reconciliation.py -- Exact arithmetic verification for Part B (B1-B4)
Reads bench/bench_log.csv and verifies every claim from model_spec.md.
"""
import csv
from pathlib import Path

LOG_PATH = Path(__file__).resolve().parent.parent / "partA" / "starter_ref" / "bench" / "bench_log.csv"


def main():
    # Model spec (FLM-4B-Instruct, dense)
    params = 4.2e9
    layers = 28
    kv_heads = 8
    head_dim = 128
    dtype_bytes = 2  # fp16
    gpu_mem_gb = 24.0  # 1x NVIDIA L4 (24 GB)
    gpu_mem_util = 0.92
    non_kv_overhead_gb = 1.6
    max_model_len = 4096

    # B1 (a): Exact KV-cache bytes per token
    kv_bytes_per_token = 2 * layers * kv_heads * head_dim * dtype_bytes
    print("=== B1 (a): EXACT KV-CACHE BYTES PER TOKEN ===")
    print(f"2 (K+V) * {layers} layers * {kv_heads} kv_heads * {head_dim} head_dim * {dtype_bytes} bytes(fp16)")
    print(f"= {kv_bytes_per_token:,} bytes/token = {kv_bytes_per_token / 1024:.2f} KiB/token")

    kv_bytes_per_4096_seq = kv_bytes_per_token * max_model_len
    print(f"KV per 4096-token sequence = {kv_bytes_per_4096_seq:,} bytes = {kv_bytes_per_4096_seq / 1e6:.2f} MB = {kv_bytes_per_4096_seq / (1024**2):.2f} MiB")

    # B1 (b): Approximate max concurrent 4096-token sequences
    # Show both decimal GB (10^9) and binary GiB (1024^3) since L4 spec sheets vary
    print("\n=== B1 (b): MAX CONCURRENT 4096-TOKEN SEQUENCES ===")
    for label, unit in [("Decimal GB (1e9)", 1e9), ("Binary GiB (1024^3)", 1024**3)]:
        total = gpu_mem_gb * unit
        usable = gpu_mem_util * total
        weights = params * dtype_bytes  # 8.4e9 bytes always
        overhead = non_kv_overhead_gb * unit
        kv_budget = usable - weights - overhead
        max_seqs = kv_budget / kv_bytes_per_4096_seq
        print(f"[{label}] total={total/unit:.2f}, usable(0.92)={usable/unit:.2f}, weights={weights/unit:.2f}, overhead={overhead/unit:.2f}, kv_budget={kv_budget/unit:.2f} -> max_seqs={max_seqs:.2f} (floor={int(max_seqs)})")

    # Read bench_log.csv
    rows = list(csv.DictReader(LOG_PATH.open(encoding="utf-8")))
    print("\n=== FULL LOG RECONCILIATION (reported_tok_s vs total_tok/s vs decode_tok/s) ===")
    print(f"{'b':>3} {'p_len':>5} {'g_len':>5} {'wall_s':>7} {'rep_ts':>8} {'tot_ts':>8} {'dec_ts':>8} {'pref_ts':>8} {'preemp':>6} {'kv_util':>7} {'implied_cap':>11}")
    for r in rows:
        b = int(r["batch_size"])
        p = int(r["prompt_len"])
        g = int(r["gen_len"])
        n = int(r["num_requests"])
        w = float(r["wall_clock_s"])
        rep = float(r["reported_tok_s"])
        pre = int(r["preempted_seqs"])
        kv = float(r["kv_cache_util"])
        tot_ts = n * (p + g) / w
        dec_ts = n * g / w
        pref_ts = n * p / w
        implied_cap = f"{(b * (p + g) / 4096) / kv:.1f}" if kv > 0.1 else "-"
        print(f"{b:>3} {p:>5} {g:>5} {w:>7.2f} {rep:>8.1f} {tot_ts:>8.1f} {dec_ts:>8.1f} {pref_ts:>8.1f} {pre:>6} {kv:>7.2f} {implied_cap:>11}")

    # B3: Two independent derivations of honest decode goodput for batch-24, prompt 3584, gen 512
    r24 = [r for r in rows if int(r["batch_size"]) == 24 and int(r["prompt_len"]) == 3584][0]
    b, p, g, n, w, rep = (
        int(r24["batch_size"]),
        int(r24["prompt_len"]),
        int(r24["gen_len"]),
        int(r24["num_requests"]),
        float(r24["wall_clock_s"]),
        float(r24["reported_tok_s"]),
    )
    way1 = (n * g) / w
    way2 = rep * (g / (p + g))
    print("\n=== B3: HONEST DECODE GOODPUT (batch=24, prompt=3584, gen=512) ===")
    print(f"Way 1 (num_requests * gen_len / wall_clock_s): {n} * {g} / {w} = {way1:.2f} tok/s")
    print(f"Way 2 (reported_tok_s * gen_len / (prompt_len + gen_len)): {rep} * {g} / {p+g} = {way2:.2f} tok/s")
    print(f"Compare vs short-prompt batch=16 (512+256): {16*256/13.91:.2f} tok/s decode goodput (vs 883.2 reported)")
    print(f"Compare vs short-prompt batch=64 (512+256): {64*256/21.68:.2f} tok/s decode goodput (vs 2267.3 reported)")


if __name__ == "__main__":
    main()
