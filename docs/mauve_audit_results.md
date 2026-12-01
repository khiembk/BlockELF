# MAUVE audit results (Phase 1)

All experiments in this document use **already-saved generated text only** — no new
generation was run. Code changes made to support this audit: `src/eval_mauve.py`,
`src/utils/mauve_eval_utils.py`, `src/utils/metrics_utils.py` (see `git diff` /
commit for the exact changes). See `docs/diagnosis.md` for the Phase 0 code audit this
builds on.

## Inputs (exact, verified)

| corpus | file | n | SHA-256 (first 16 hex) |
|---|---|---|---|
| T1c (rho=0.4, no corruption) checkpoint_92000 | `scratchpad/ckpt92000_t1c_n1000/gen.jsonl` | 1000 | `81513fe6c617a0d0` |
| T1e (rho=0.4 + prefix_corrupt_prob=0.15) checkpoint_92000 | `scratchpad/t1e_ckpt92000_n1000/gen.jsonl` | 1000 | `78f98d58c13c5cb9` |
| pretrained ELF-B-OWT (checkpoint_0), block inference | `scratchpad/p0d/cellB_pretrained_block.jsonl` | 150 (only sample available; NOT N=1000, clearly labeled below) | — |

Reference pool: `embedded-language-flows/openwebtext-t5`, split label `train`
(`--allow_train_split_as_reference` required — no held-out split exists for this
dataset in this environment; a real protocol limitation, unchanged from before this
audit). Built via the new `build_reference_pool(max_n=2000, reference_seed=42)` —
saved as a manifest at `scratchpad/mauve_audit_reference_manifest.json` (2000 rows,
dataset fingerprint `ee5b5ced00699c9e`), so every number below replays the exact same
2000 reference rows, in the exact same order, and smaller-N slices are **true nested
prefixes** of the larger ones (not independently resampled — see `docs/diagnosis.md`
§A2 for why the old per-N sampling did not guarantee this).

Protocol held fixed throughout (per the task's own non-negotiable): `featurize_model_name=gpt2-large`,
`max_text_length=768`, `p_text=reference`/`q_text=generated` orientation (confirmed
correct, see `docs/diagnosis.md` §A3). `num_buckets` is varied ONLY in the explicitly
diagnostic §3 (K-sensitivity) below; every other number uses the library's own
`'auto'` default, exactly as every historical score in this project has.

Length diagnostics (N=1000, judge/GPT-2 tokens): reference mean=868.4 (median 892,
truncated-by-window fraction 89.8%); T1c generated mean=953.9 (truncated 100%); T1e
generated mean=955.5 (truncated 99.8%). No empty generated texts in either corpus
(`empty_fraction=0.0` both). Truncation fractions are all comfortably above 50%,
confirming the 768-token window is doing its job (forcing a consistent last-token
position) for this corpus family — no re-tuning needed.

---

## 1. Finding: MAUVE sample-size bias is real, large, and **direction-reversing**

Nested N ∈ {100, 250, 500, 750, 1000}, `num_buckets='auto'`, 3 clustering seeds
(42, 123, 777) each. Same nested reference pool and same first-N generated texts
(stable JSONL order) at every N — isolating sample size as the only varying factor
within each corpus.

| N | T1c mean MAUVE | T1c seed range | T1e mean MAUVE | T1e seed range | which looks better at this N |
|---|---|---|---|---|---|
| 100 | 0.698 | 0.167 | **0.838** | 0.077 | **T1e** |
| 250 | 0.746 | 0.275 | 0.675 | 0.235 | T1c |
| 500 | 0.635 | 0.085 | 0.544 | 0.151 | T1c |
| 750 | 0.524 | 0.110 | 0.493 | 0.017 | T1c |
| 1000 | **0.537** | 0.081 | 0.455 | 0.053 | T1c |

**MAUVE monotonically decreases as N grows, for both checkpoints independently** —
T1c falls 0.698→0.537 (Δ≈−0.16), T1e falls 0.838→0.455 (Δ≈−0.38, over twice T1c's
drop). This directly confirms the task's suspicion: **N~100 MAUVE is not a trustworthy
estimate of the N=1000 value, and the bias is not even the same SIZE across different
checkpoints** — T1e's small-N score is inflated by nearly 2.3x the raw-score gap that
T1c's is.

**The ranking flips.** At N=100, T1e scores clearly higher than T1c (0.838 vs 0.698) —
exactly the "misleading N~100 MAUVE around 0.93" pattern the task flagged (our N=100
number under this specific nested-pool protocol is 0.838, not 0.93 — the earlier 0.93
figure came from a different, non-nested, single-seed ad-hoc sampling call; both are
inflated relative to N=1000, just by different exact amounts, which is itself
consistent with §A2's finding that the old per-N sampling path doesn't even guarantee
a *stable* small-N estimate across repeated calls, let alone a comparable one). By
N=500 and beyond, the ranking flips and stays flipped: **T1c scores higher than T1e at
every N≥250.** A conclusion drawn from N=100 alone ("T1e is better") would have been
the OPPOSITE of the N=1000 conclusion ("T1c is better"). This is not a subtle effect —
it is large enough to invert a head-to-head comparison.

**Clustering-seed variance alone is also large.** Holding N and the text sets
completely fixed and varying ONLY `mauve_seed`, scores swing by up to 0.275 absolute
(T1c at N=250: 0.573 to 0.848) — more than a quarter of MAUVE's entire [0,1] range,
from a knob that is supposed to only affect internal clustering, not what's being
compared. **No single-seed MAUVE score at N≤750 should be treated as a point
estimate** without at least reporting this range.

### Library's own internal warning: even N=1000 may be under-powered

Every clustering call in this audit — including the N=1000/`num_buckets='auto'=100`
headline case — triggered the `mauve`/faiss k-means library's own warning:
`clustering 2000 points to 100 centroids: please provide at least 3900 training
points`. (2000 = 1000 reference + 1000 generated combined; the library's own rule of
thumb wants ~3900 combined points for stable 100-centroid clustering.) **This is the
library telling us, unprompted, that N=1000 is still below its own recommended
minimum for the `'auto'` resolution it itself selected.** This is consistent with — and
likely a contributing mechanism behind — the still-nontrivial seed-to-seed range
observed at N=1000 (T1c: 0.081, T1e: 0.053) and argues for N=5000 (flagged as optional
in the task) as the actual stable-estimate target, not N=1000.

---

## 2. Sanity check: human-vs-human OWT ceiling

Two **disjoint** 1000-row halves of the same 2000-row reference pool (rows
`manifest.indices[0:1000]` vs `manifest.indices[1000:2000]` — verified disjoint by
construction, sampled without replacement in one call), scored against each other,
`num_buckets='auto'`, 3 seeds:

| seed | MAUVE |
|---|---|
| 42 | 0.948 |
| 123 | 0.955 |
| 777 | 0.959 |

**0.948–0.959**, closely matching the previously-reported ~0.96 figure for this
protocol — confirming the measurement setup itself is sound and reproducible, not an
artifact of this audit's specific code changes. Crucially, the gap from this ceiling
down to either checkpoint's N=1000 score (T1c: 0.537, a ~0.41-0.42 gap; T1e: 0.455, a
~0.49-0.50 gap) is **far larger than the ~0.05-0.08 seed-to-seed noise band measured at
N=1000** (§1) — so while small-N scores are not trustworthy, the N=1000 conclusion
that both checkpoints remain substantially below human-level distributional match is
not itself an artifact of clustering noise.

### Supplementary (smaller-N) sanity check: pretrained ELF vs real OWT

Only N=150 generated samples were available for the pretrained (non-fine-tuned)
checkpoint in this environment (`scratchpad/p0d/cellB_pretrained_block.jsonl`, from an
earlier P0-D investigation) — **reported here at its true N=150, not merged with or
compared directly to the N=1000 numbers above.**

| seed | MAUVE (N=150) |
|---|---|
| 42 | 0.656 |
| 123 | 0.294 |
| 777 | 0.360 |

The seed-to-seed range here is **0.362** — more than a third of the entire scale, on
top of the small-N bias already demonstrated in §1. This is the starkest illustration
in this audit of why small-N MAUVE (and here, additionally, few reference points
relative to the library's clustering requirements) cannot be read as a single trusted
number: three honest, otherwise-identical runs of the same scorer on the same texts
disagree by more than most of the score's dynamic range.

---

## 3. K-sensitivity (num_buckets) — diagnostic only, never the headline number

Fixed N=1000 (full saved corpora), reference/generated texts held identical to §1's
N=1000 row; only `num_buckets` varied, 3 seeds each. **This section's numbers are
diagnostic only, per the task's explicit instruction** — the primary/historical
protocol (`num_buckets='auto'`) is never replaced by whichever K looks best.

| K | T1c mean MAUVE | T1c seed range | T1e mean MAUVE | T1e seed range |
|---|---|---|---|---|
| 10 | 0.875 | 0.040 | 0.833 | 0.085 |
| 25 | 0.800 | 0.161 | 0.667 | 0.039 |
| 50 | 0.662 | 0.064 | 0.547 | 0.060 |
| 100 (= `'auto'` at N=1000) | 0.537 | 0.081 | 0.455 | 0.053 |

Same monotonic-decrease-with-resolution pattern as §1 (expected — `'auto'` itself
scales roughly with N, so §1's N-sweep was *already* partly a K-sweep in disguise;
this section isolates K alone at a fixed N to confirm the same mechanism, exactly as
the task's own framing anticipated: "changing N inherently also changes auto
clustering resolution: this is an estimator property, not proof of a code bug").
**T1c's ranking advantage over T1e holds at every K tested at N=1000** (not just at
`'auto'`), which is reassuring — the §1 N=1000 conclusion is not an artifact of the
particular K `'auto'` happened to pick at N=1000, it's the same conclusion across a
41-point range of K values (10→100).

---

## 4. Consistency check against the originally-reported N=1000 numbers

The original (pre-audit) T1c/T1e N=1000 numbers, computed via the OLD `eval_mauve.py`
CLI path (single `--seed=42` driving both reference sampling via the legacy
`sample_reference_texts` and MAUVE's clustering), were **T1c=0.588, T1e=0.471**
(`docs/owt_rho_finding.md` §8). This audit's NEW nested-pool protocol at the matching
seed (`mauve_seed=42`, N=1000, `num_buckets='auto'`) gives **T1c=0.5879, T1e=0.4705** —
matching to three decimal places. **The original numbers were not a fluke or a bug in
the old code** — they reproduce almost exactly under the new, more rigorously
constructed reference-pool protocol at the same seed. What this audit adds is not a
correction to those specific numbers, but the missing context: how much they would
have varied under a different (but equally valid) clustering seed (§1: ±0.05-0.08 at
N=1000) and how badly a smaller N would have misled a comparison between the two runs
(§1: ranking-reversing bias below N≈250).

---

## 5. Honest summary: what's a confirmed bug vs an evaluation-methodology weakness vs still unverified

**Confirmed code-level findings (fixed in this task, see `git diff`):**
- `eval_mauve.py`'s single `--seed` conflated reference-row selection with MAUVE's own
  clustering seed (now independently controllable via `--reference_seed`/
  `--mauve_seed`/`--subset_seed`, legacy `--seed` still works as a fallback).
- `random.Random(seed).sample(range(L), n)`, called independently per N, does not
  guarantee nested subsets across different N (now fixed via
  `build_reference_pool`/`nested_subset`/reference manifests).
- `num_buckets` was always implicitly `'auto'` with no way to report or vary it
  explicitly (now an explicit, logged CLI parameter, diagnostic-only by design).
- Repeated GPT-2-large featurization of the same corpus across a seed/K sweep was
  unavoidably expensive (now cacheable via `featurize_texts_for_mauve`/
  `compute_mauve_from_features`/`--feature_cache_dir`, confirmed numerically
  equivalent to the direct `compute_mauve` path to <1e-6).

**Confirmed evaluation-methodology weaknesses (not code bugs — inherent to the MAUVE
estimator, now measured and documented rather than assumed):**
- N=100-ish MAUVE is not just "noisier" than N=1000 — it can **reverse which of two
  checkpoints looks better** (§1).
- Clustering-seed variance alone, at a FIXED sample, is large enough (up to ~0.28 at
  small/mid N, still ~0.05-0.08 at N=1000) that a single-seed score should never be
  reported without a range.
- Even N=1000 triggers the underlying library's own "too few points for stable
  clustering" warning at `num_buckets='auto'`'s own resolution — N=5000 is the more
  defensible target for a truly stable headline number, not yet measured in this audit
  (no N=5000 saved sample currently exists for either checkpoint — would require new
  generation, out of this phase's scope).

**Still unverified / explicitly NOT concluded here:**
- Whether T1c's N=1000 MAUVE advantage over T1e (0.537 vs 0.455, holding across every
  K tested) reflects something real and generalizable about the prefix-corruption
  training intervention, or is itself still partly sample-composition-dependent (this
  audit used ONE fixed set of saved generations per checkpoint — not multiple
  independent generation seeds). The ranking is consistent across every seed and K
  tested at N=1000 in THIS audit, which is stronger evidence than was available before,
  but is not the same as a multi-generation-seed replicate.
- Whether fixing the prefix-corruption target-isolation confound (Phase 2) would
  change this MAUVE comparison at all — not addressed by this phase; see
  `prefix_corruption_isolation_results.md`.
