# Flam AI Intern Assignment — The Audit

Reproducible audit of `REPORT_v0.md`, `fertility.py`, and the serving load-test log (`bench/`).

## Structure
- `NOTEBOOK.md` — chronological lab notebook (hypotheses, dead ends, evidence)
- `AI_USAGE.md` — honest summary of AI assistance and corrections
- `partA/`
  - `corpus_prep.py` — downloads 997 parallel FLORES-200 dev sentences × 4 languages (`eng`, `hin`, `kan`, `tam`)
  - `audit_experiments.py` — isolated before/after evidence for every flaw (and harmless check) in `fertility.py`
  - `corrected_analysis.py` — corrected benchmark across `gpt2`, `o200k_base`, and `hf:xlm-roberta-base`
  - `results.json` — full machine-readable output
  - `memo.md` — ≤1-page recommendation memo
  - `starter_ref/` — unmodified starter reference files
- `partB/`
  - `capacity_reconciliation.py` — exact KV-cache arithmetic & log reconciliation
  - `capacity_answers.md` — written answers to B1–B4
- `partC/memo.md` — ≤1-page decision memo for casual Indic tone

## Quick Start
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python tiktoken regex transformers huggingface_hub sentencepiece protobuf requests
.venv/bin/python partA/audit_experiments.py
.venv/bin/python partA/corrected_analysis.py --json-out partA/results.json
.venv/bin/python partB/capacity_reconciliation.py
```
