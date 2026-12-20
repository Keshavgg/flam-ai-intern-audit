# Part A — Tokenizer Audit Findings & Recommendation Memo (≤1 Page)

## 1. Corrected Headline Numbers (997-sentence 1:1 parallel FLORES-200 dev)

| Tokenizer | `eng` tok/sent | `hin` tok/sent (`× eng`) | `kan` tok/sent (`× eng`) | `tam` tok/sent (`× eng`) |
|---|---|---|---|---|
| `gpt2` (v0 tokenizer) | `25.82` (1.00×) | `192.41` (**7.45×**) | `350.82` (**13.59×**) | `398.36` (**15.43×**) |
| `o200k_base` (modern BPE) | `25.61` (1.00×) | `40.36` (**1.58×**) | `51.22` (**2.00×**) | `50.60` (**1.98×**) |
| `xlm-roberta-base` (multilingual) | `29.08` (1.00×) | `36.74` (**1.26×**) | `39.72` (**1.37×**) | `39.21` (**1.35×**) |

`tok/parallel_sentence` is the single metric that should drive routing and cost decisions because it holds **semantic content** constant across languages:
- `tok/word` penalizes agglutinative Dravidian scripts (`kan` looks `18.45×` on `gpt2` / `1.85×` on `xlm-r` even though real per-sentence cost is `13.59×` / `1.37×`).
- `tok/byte` artificially flatters Indic scripts (`0.111` vs `0.231` on `xlm-r`) because each Indic codepoint encodes to 3 UTF-8 bytes vs 1 for ASCII.
- `tok/codepoint` and `tok/grapheme` break whenever combining marks (matras, viramas) differ across scripts.

## 2. What `REPORT_v0` Got Wrong (Evidence-Backed)
1. **Non-parallel sample corpora (`eng_sample.txt` vs `hin_sample.txt`):** Only 5 of 10 lines overlap in meaning (shuffled order); the other 5 are unrelated topics.
2. **Code bugs in `fertility.py`:** `line.split(" ")` creates phantom empty words on double spaces (`eng: 1.2652 → 1.2831`, `hin: 7.4485 → 7.5985`), `line.lower()` asymmetrically adds +3 tokens on English (`96 → 99`, masking `hin/eng` from `6.06×` down to `5.89×`), and macro-averaging weights short lines equally with long lines.
3. **Harmless check (`unicodedata.normalize("NFC")`):** Produced **0 delta** across `None`/`NFC`/`NFD` on the sample corpora and is safe defensive hygiene. `random.seed(1337)` is unused dead code.
4. **False root-cause claim:** `REPORT_v0` claims *"Hindi has more Unicode characters per word, so any tokenizer will struggle."* False: on `hin_sample.txt`, Hindi has **fewer** codepoints (`290` vs `448`) and graphemes (`188` vs `448`) than English, and simply switching from `gpt2` to `o200k_base` cuts Hindi's per-sentence penalty **4.7×** (`7.45× → 1.58×`).

## 3. Routing & Budget Recommendation
- **Do NOT budget 6× for Hindi or split traffic solely based on `gpt2` numbers.** The 6×–15× penalty is an artifact of using an English-centric 50k-vocab tokenizer (`gpt2`).
- **Standardize on a modern multilingual tokenizer** (e.g. `o200k_base`-class or Indic/multilingual SentencePiece like `xlm-roberta-base`):
  - Budget **~1.3×–1.6×** English token cost for Hindi, and **~1.4×–2.0×** for Kannada/Tamil — **not 6×–20×**.
  - Only route Indic traffic to a separate Indic-specialized model if a **downstream quality/latency eval** justifies maintaining two serving stacks.

## 4. Biggest Caveat & Production Metric to Monitor
- **Biggest caveat:** FLORES-200 dev contains formal, edited Wikipedia/news sentences—not messy, code-mixed (**Hinglish / Kanglish / Tanglish**), typo-heavy, emoji-laden user chat. Production token counts per turn will differ from clean news prose.
- **Single metric to monitor in production:** **Median & p95 billed tokens per completed user turn, segmented by detected language/script** (`tokens_in + tokens_out` per resolved conversation turn). If real Indic traffic consistently diverges >25% from the `1.3×–2.0×` FLORES-200 band, re-run this benchmark on a de-identified sample of real production logs.
