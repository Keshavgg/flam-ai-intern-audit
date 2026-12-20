# Part C — Decision Memo: Casual Conversational Tone in 6 Indic Languages

**Decision:** Choose **(c) Prompt-engineering + few-shot register calibration first** for the 3-week launch review, gated by a **Day-5 kill criterion**. Do **not** start with (a) SFT or (b) a ≤1B rewriter under these constraints.

---

## 1. Explicit Assumptions
- 6 target languages: Hindi, Kannada, Tamil, Telugu, Bengali, Marathi.
- Compute: `1× A100-80GB` for 2 weeks (`~336 GPU-hours` raw; realistically `~200` usable hours after debugging/eval/restarts).
- Human review: **1 native speaker covering ONLY Hindi + Kannada** for `10 h/week` (`30 h` total before launch review; `0 h` of native review for Tamil, Telugu, Bengali, Marathi!).
- Zero external API budget (cannot call GPT-4/Claude/Gemini to generate or judge synthetic data).
- Launch review in **3 weeks**.

## 2. Back-of-the-Envelope Arithmetic

| Option | Data / Compute / Latency Cost | Reviewer Throughput Bottleneck | Verdict |
|---|---|---|---|
| **(a) SFT on synthetic casualized pairs** | With 0 API budget, synthetic data must come from self-hosted models on the same 1× A100. For 6 languages × 2,000 pairs = 12,000 pairs, generation + filtering + 2–3 LoRA/QLoRA runs consumes ~40–80 GPU-hours + prompt iteration. | At ~45–60 sec/pair to read source + target + judge naturalness/meaning preservation, 1 reviewer at `10 h/week` can audit **~600–800 pairs/week** (~1,200 total in 2 weeks) — **only in Hindi & Kannada**. The other 4 languages (Tamil, Telugu, Bengali, Marathi) get **0 human QA**, risking silent hallucinations/register drift/broken honorifics. | **Defer to post-launch** (high silent-error risk on 4 unreviewed languages). |
| **(b) ≤1B inference-time rewriter** | Needs the same synthetic dataset + extra training + adds a second model in prod serving (extra GPU memory, extra p95 latency of ~30–120 ms/req, plus failure mode of dropping facts/numbers during rewrite). | Same **0 native review** problem for 4/6 languages, plus **extra fact-preservation audit** overhead doubles reviewer effort per sample (~300–400 pairs/week). | **Reject for 3-week launch** (worst complexity-to-confidence ratio). |
| **(c) Prompt-engineering + few-shot register examples** | **0 training cost**, **0 extra model memory**, **~0.01–0.05 s extra prefill** on L4 (few-shot exemplars cached via prefix caching). Frees the A100 for **offline eval/benchmarking** across all 6 languages. | Reviewer spends `10 h/week` **evaluating real outputs** rather than cleaning noisy training data: 100 prompts × 2 languages (`hin`, `kan`) = 200 pairs ≈ **3–4 hours**, leaving time for **2–3 rapid iteration rounds** in Week 1–2. | **Recommended for launch review.** |

## 3. Success Metric (with numeric threshold)
On a **held-out 100-prompt eval set per language** (`hin` + `kan` blind A/B reviewed by the native speaker, plus automated checks on all 6):
1. **Register preference (primary, `hin` + `kan`):** Blind preference win-rate **≥ 70%** for casual/conversational tone over the current formal baseline (`p < 0.01`, two-sided sign test over `n = 100` pairs per language).
2. **Meaning / safety guardrail:** **≤ 2%** factual or instruction-following regressions (no dropped numbers, dates, or policy caveats) and **0%** inappropriate/disrespectful honorific shifts (e.g., *tu* vs *tum/aap* errors in user-facing contexts).

## 4. Kill Criterion (when and why we abandon path c)
**By end of Week 1 (Day 5):** If after **2 systematic prompt + few-shot iterations** (including explicit register rules, honorific anchors, and 3–5 curated casual examples per language), either **Hindi or Kannada** scores **< 55% casual-tone win-rate** *or* exhibits **> 5% fact/safety regressions** against the baseline, **abandon pure prompt-only (c)** for that language and pivot Week 2's A100 budget to **(a) a narrow LoRA SFT strictly on Hindi + Kannada** (where we actually have native QA!) while keeping (c) for the 4 unreviewed languages until native reviewers are staffed.

## 5. First Experiment to Run on Day 1
1. Sample **50 real user queries** (Hindi + Kannada; covering FAQ, troubleshooting, polite refusal, and casual chit-chat).
2. Generate outputs under **3 variants** from the current base model (no training):
   - `V0`: Current production system prompt (control)
   - `V1`: Explicit register instruction ("write like a helpful, friendly peer using everyday spoken phrasing, avoid textbook/sanskritized words, keep respectful *aap/tum* / *neevu*")
   - `V2`: `V1` + **3 curated few-shot casual Q/A pairs** in-language.
3. Run **blind randomized evaluation** with the native reviewer on Day 2 (~2 hours total for 50 × 2 langs) to measure baseline headroom before committing the remaining 2 weeks.
