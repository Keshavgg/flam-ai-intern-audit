# NOTEBOOK.md — Chronological Lab Notebook

## Entry 1 — Initial Inspection & Hypothesis (`fertility.py` + `REPORT_v0.md`)
- **Hypothesis:** `REPORT_v0.md` makes strong claims (`5.89×` Hindi fertility, `7.0×` tok/char, "property of the script not the tokenizer") on a 10-line sample. Likely contains both preprocessing bugs and a conceptual denominator flaw.
- **First surprise:** Reading `eng_sample.txt` and `hin_sample.txt` side-by-side revealed they are **not parallel line-by-line** despite `REPORT_v0` implying they are. Only 5/10 sentences overlap in meaning (shuffled).
- **Suspicious lines flagged for testing:** `random.seed(1337)` (L25), `unicodedata.normalize("NFC", line)` (L49), `line.lower()` (L60), `line.split(" ")` (L62), macro-average across lines (L67).

## Entry 2 — Isolated Audit Experiments (`partA/audit_experiments.py`)
- **Command:** `.venv/bin/python partA/audit_experiments.py`
- **Result 0 (Baseline reproduction):** `eng=1.2652 (1.27)`, `hin=7.4485 (7.45)`, `ratio=5.8871x (5.89x)` — matches `REPORT_v0.md` exactly.
- **Result 1 (`split(" ")` → `split()`):**
  - `eng`: `1.2652 → 1.2831` (`+0.0179`, `+1.41%`) — L7 double space `books  in` gave 8 vs 7 words.
  - `hin`: `7.4485 → 7.5985` (`+0.1500`, `+2.01%`) — L10 double space `किताबें  अलमारी` gave 6 vs 5 words.
  - Also verified double spaces emit **+1 extra GPT-2 token** on both lines (`10→9` eng, `45→44` hin).
- **Result 2 (`line.lower()` → preserve case):**
  - `eng`: `1.2652 → 1.2293` (`-0.0359`, `-2.84%`, total tokens `99 → 96`).
  - `hin`: `7.4485 → 7.4485` (`0.0000` delta — Devanagari is uncased).
  - `ratio`: `5.8871x → 6.0590x`. Lowercasing hid part of the true `gpt2` gap by breaking `Quarterly Review`, `NASA`/`ISRO`, and `GPU` casing!
- **Result 3 (Macro → Micro avg):**
  - `eng`: `1.2652 → 1.2532` (`-0.95%`), `hin`: `7.4485 → 7.4032` (`-0.61%`), `ratio`: `5.8871x → 5.9076x`.
- **Result 4 (Dead end / Falsified suspicion — `NFC` normalization):**
  - *Expected:* Nukta characters (`हफ़्ते`, `दफ़्तर`) would differ between `NFC`, `NFD`, and raw.
  - *Actual:* **Zero difference** across `None`, `NFC`, `NFD` (`eng: 96 tok, 448 chars, 448 bytes`; `hin: 459 tok, 290 chars, 764 bytes`). Recorded as **harmless / good hygiene**, NOT a bug!
- **Result 5 (Root cause refutation):**
  - `hin_sample.txt` has **fewer** Unicode codepoints (`290 vs 448`) and graphemes (`188 vs 448`) than `eng_sample.txt`, yet **more UTF-8 bytes** (`764 vs 448`).

## Entry 3 — Real Eval Corpus Build (Dead Ends → FLORES-200)
- **Dead end 1:** `Muennighoff/flores200` raw `/dev/*.dev` URLs returned HTTP `404`.
- **Dead end 2:** `facebook/flores` parquet files returned HTTP `401 Unauthorized` (gated HF repo).
- **Working path:** Official Meta NLLB release `https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz` (25.5 MB, HTTP `200`).
- **Minor script bug caught:** Initial tar filter expected `flores200_dataset/dev/...` without leading `./`; updated to match suffix `/dev/{code}.dev` and extracted `997` 1:1 parallel sentences each for `eng_Latn`, `hin_Deva`, `kan_Knda`, `tam_Taml`.

## Entry 4 — Multi-Tokenizer Cross-Language Analysis (`partA/corrected_analysis.py`)
- **Command:** `.venv/bin/python partA/corrected_analysis.py --json-out partA/results.json`
- **Results (997 parallel sentences):**
  - `gpt2`: `eng 25.82`, `hin 192.41 (7.45×)`, `kan 350.82 (13.59×)`, `tam 398.36 (15.43×)` tok/sent.
  - `o200k_base`: `eng 25.61`, `hin 40.36 (1.58×)`, `kan 51.22 (2.00×)`, `tam 50.60 (1.98×)` tok/sent.
  - `hf:xlm-roberta-base`: `eng 29.08`, `hin 36.74 (1.26×)`, `kan 39.72 (1.37×)`, `tam 39.21 (1.35×)` tok/sent.
- **Key insight:** `tok/word` wildly exaggerates agglutinative Dravidian scripts (`kan` `18.45×` vs `13.59×` on `gpt2`), while `tok/byte` reverses the sign (`0.111` vs `0.231` on `xlm-r`). `tok/parallel_sentence` holds semantic content constant.

## Entry 5 — Capacity Reconciliation (`partB/capacity_reconciliation.py`)
- **Arithmetic:** `2 × 28 × 8 × 128 × 2 = 114,688 B/token (112 KiB/token)`.
- **Max 4096-token seqs:** Decimal GB gives `25.72 → 25` seqs; Binary GiB gives `28.93 → 28` seqs.
- **Surprise check against log:** Implied capacity from `bench_log.csv` is **25.8** across `b=8,16,24` (`prompt 3584`), matching decimal GB (`25.72`) almost identically.
- **Metric trap:** Verified `reported_tok_s == num_requests * (prompt_len + gen_len) / wall_clock_s` across every row. Honest decode goodput for `b=24, 3584+512` is **200.92 tok/s** (not `1607.4`), which is *lower* than short-prompt `b=16` (`294.46 tok/s`).
