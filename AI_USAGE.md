# AI_USAGE.md

Honest log of where AI assisted in this audit and where checks were required:

## Where AI Helped
- Bootstrapped Python 3.12 virtualenv via `uv` and installed `tiktoken`, `transformers`, `regex`, `sentencepiece`, and `pyarrow`.
- Wrote `partA/audit_experiments.py`, `partA/corpus_prep.py`, `partA/corrected_analysis.py`, and `partB/capacity_reconciliation.py`, executing every script against the real starter files and official FLORES-200 dev corpus.
- Structured the Part A memo, Part B reconciliation, Part C decision memo, and `NOTEBOOK.md`.

## Where Initial Attempts Failed / Were Corrected by Running Real Experiments
- **FLORES-200 download paths:** Initial URL guesses (`Muennighoff/flores200` raw `.dev` and `facebook/flores` parquet) failed with `404` and `401`. Switching to Meta's official NLLB tarball (`dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz`) succeeded, and inspecting archive member paths caught a leading `./` prefix mismatch.
- **`NFC` normalization suspicion:** Before running the script, I suspected `unicodedata.normalize("NFC")` might alter nukta-based Hindi words (`हफ़्ते`, `दफ़्तर`). Running the isolated test proved **zero delta** across `None`, `NFC`, and `NFD` on the sample corpus, so it was explicitly recorded as harmless rather than claimed as a bug.
- **Decimal GB vs Binary GiB ambiguity:** Computed both (`25.72` vs `28.93` concurrent 4096-token sequences) and let `bench_log.csv` (`implied_cap = 25.8`, cliff between `b=24` and `b=32`) decide which matches the deployment.

## Verification
Every numerical claim in `partA/`, `partB/`, and `NOTEBOOK.md` comes directly from stdout of the scripts in this repository (plus `partA/results.json`). No numbers were estimated or invented for Parts A or B; Part C explicitly labels its back-of-the-envelope assumptions.
