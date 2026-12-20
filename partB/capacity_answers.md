# Part B — Capacity Reconciliation (`FLM-4B-Instruct` on 1× NVIDIA L4 24 GB)

All calculations below are reproduced by running:
```bash
python3 partB/capacity_reconciliation.py
```

---

## B1. KV-cache sizing and max concurrent 4096-token sequences

### (a) Exact KV-cache bytes per token
From `bench/model_spec.md`:
- `layers` = 28
- `KV heads (GQA)` = 8 *(not `Q` heads = 24)*
- `head_dim` = 128
- `KV cache precision` = fp16 → 2 bytes/element
- Factor of `2` for **Key + Value** tensors

$$\text{KV bytes/token} = 2 \times 28 \times 8 \times 128 \times 2 = 114{,}688\text{ bytes/token} = 112.00\text{ KiB/token}$$

For one full 4096-token sequence:
$$4096 \times 114{,}688 = 469{,}762{,}048\text{ bytes} = 469.76\text{ MB} = 448.00\text{ MiB}$$

### (b) Approximate maximum concurrent 4096-token sequences
Using decimal GB (`1 GB = 10^9 B`, matching standard NVIDIA L4 marketing / vLLM reporting):
- Usable GPU memory: `0.92 × 24.00 GB = 22.08 GB`
- Model weights (fp16, 4.2 B params): `4.2 × 10^9 × 2 B = 8.40 GB`
- Non-KV runtime overhead: `1.60 GB`
- Available KV-cache budget: `22.08 − 8.40 − 1.60 = 12.08 GB`
- Max concurrent 4096-token sequences:
  $$\frac{12.08 \times 10^9}{469{,}762{,}048} = 25.72 \implies \mathbf{25\text{ sequences}}$$

*(Note: under binary GiB `1 GiB = 1024³ B`, weights are `7.82 GiB`, KV budget is `12.66 GiB`, giving `28.93 → 28` sequences. Comparing against the log distinguishes which convention matches the actual hardware.)*

### Check against `bench_log.csv`
Implied KV capacity from every non-preempted row with `kv_cache_util > 0.1` is `(batch_size × (prompt_len + gen_len) / 4096) / kv_cache_util`:
- Row `b=16, p=512, g=256`: `kv_util = 0.12` → `25.0`
- Row `b=32, p=512, g=256`: `kv_util = 0.23` → `26.1`
- Row `b=64, p=512, g=256`: `kv_util = 0.47` → `25.5`
- Row `b=16, p=3584, g=512`: `kv_util = 0.62` → `25.8`
- Row `b=24, p=3584, g=512`: `kv_util = 0.93`, `preempted_seqs = 0` → **`25.8`**

The log matches the **25.72 (~25–26)** decimal-GB prediction to within ~0.1 sequences, and confirms the cliff immediately past 25: at `b=32, p=3584, g=512`, `kv_cache_util` saturates at `0.97` and `preempted_seqs` jumps from `0` to `7`.

---

## B2. Throughput anomaly in the long-context sweep (`prompt_len = 3584`)

- **Anomaly:** In the `prompt_len = 3584, gen_len = 512` sweep, throughput rises from `b=4` (`565.4 tok/s`) → `b=8` (`902.6`) → `b=16` (`1311.4`) → `b=24` (`1607.4`), then **reverses and drops** at `b=32` (`1384.0 tok/s`, **−13.9%**) and drops further at `b=48` (`1298.5 tok/s`, **−19.2%** vs `b=24`).
- **Mechanism (rows & columns):** Total sequence length is `3584 + 512 = 4096`. Our B1 ceiling is **~25–26 concurrent sequences**.
  - At `b=24` (row 12): `kv_cache_util = 0.93`, `preempted_seqs = 0`, `wall_clock_s = 61.16s`, `e2e_ms_p95 = 69,221 ms`.
  - At `b=32` (row 13): `kv_cache_util` pins at `0.97`, **`preempted_seqs = 7`**, `wall_clock_s` jumps **+54.9%** (`61.16s → 94.71s`), and `ttft_ms_p50` rises `500.5 → 636.9 ms`.
  - At `b=48` (row 14): `kv_cache_util` stays pinned at `0.97`, **`preempted_seqs = 23`** (48% of the batch!), `wall_clock_s` hits `151.41s`, and `ttft_ms_p50` nearly doubles to `955.4 ms`.
  - Once active KV demand exceeds ~25 sequences, the scheduler evicts/preempts KV blocks to make room for progressing requests, then later re-admits and **recomputes prefill** for the evicted sequences—spending GPU cycles on duplicate work and serializing the batch.
- **Proposed config/deployment change + predicted effect:**
  - **Change:** Cap `max_num_seqs` at **24** for 4096-token traffic (or enable **fp8 KV cache** quantization, halving KV bytes/token from `114,688 B` to `57,344 B`).
  - **Predicted quantitative effect:**
    - *Config-only (`max_num_seqs=24`):* Eliminates all preemptions (`preempted_seqs: 7/23 → 0`), recovers `reported_tok_s` from `1298.5–1384.0` back to **~1607 tok/s** (+16% to +24%), and keeps `p95` tail bounded per wave instead of thrashing.
    - *KV quantization (fp8 KV cache):* Doubles KV-cache sequence capacity from **~25 → ~51 concurrent 4096-token sequences**, allowing `b=32` and `b=48` to run with `preempted_seqs = 0` and avoiding the preemption cliff entirely.

---

## B3. Misreading of `reported_tok_s` & honest decode goodput

- **The misreading:** `reported_tok_s` measures **total tokens (`prompt_len + gen_len`) divided by `wall_clock_s`**, NOT output/decode tokens generated per second. Verify on row 1 (`b=1, 512+256, wall=10.94s`): `768 / 10.94 = 70.20` (`reported_tok_s = 70.2`). Every row in the table matches `num_requests × (prompt_len + gen_len) / wall_clock_s` within rounding.
  - That is why `REPORT_v0` mistakenly concludes *"longer prompts give better throughput"* — packing `7×` more prompt tokens (`3584` vs `512`) inflates the **prefill** numerator (`1406.4 tok/s` of the `1607.4` at `b=24` is just reading the prompt!).
  - It is also why *"batch 48 will deliver ~3200 tok/s"* is doubly wrong: throughput is sublinear even before saturation and **collapses** past the KV capacity cliff (`b=48` actually delivers `1298.5 tok/s` total, **59% below** the claimed `3200 tok/s`).
- **Honest decode goodput for batch-24 long-prompt row (two independent ways):**
  1. From total generated tokens & wall clock:
     $$\frac{\text{num\_requests} \times \text{gen\_len}}{\text{wall\_clock\_s}} = \frac{24 \times 512}{61.16} = \mathbf{200.92\text{ tok/s}}$$
  2. From `reported_tok_s` scaled by output token share:
     $$1607.4 \times \frac{512}{3584 + 512} = 1607.4 \times 0.125 = \mathbf{200.93\text{ tok/s}}$$
- **What `REPORT_v0` should have said:** At `b=16`, long prompts (`3584+512`) deliver **31.8% LOWER** decode goodput than short prompts (`512+256`): **`163.9 tok/s` vs `294.5 tok/s`**. Peak observed decode goodput on this L4 is **`755.7 tok/s`** at `b=64` short prompts (`512+256`) and **`200.9 tok/s`** at `b=24` long prompts (`3584+512`). Do **not** encourage clients to pack extra context, and do **not** linearly extrapolate past the ~25-sequence KV-cache ceiling.

---

## B4. Single serving-stack counter to confirm the B2 mechanism

Pull **`num_preemptions_total`** (or vLLM's **`vllm:num_preemptions_total`** — specifically broken out by **recomputation vs swap**, e.g. `num_recomputed_requests`). While `b=4..24` (`kv_cache_util ≤ 0.93`) should show **`0`**, at `b=32` we expect **`≥7` preemption/recomputation events** (matching `preempted_seqs = 7`) and at `b=48` **`≥23` events** (matching `preempted_seqs = 23`), rising monotonically once `kv_cache_util` pins at `0.97`—directly proving that the throughput drop comes from KV-eviction recomputation rather than compute exhaustion or network queueing.
