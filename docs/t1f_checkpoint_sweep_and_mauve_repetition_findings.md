# T1f (rho=0.5 + target-isolation fix) checkpoint sweep and MAUVE/repetition findings

Written for handoff to another reviewer. Covers: the T1f training run, a full N=1000
checkpoint sweep across 7 checkpoints from 4 different training runs, a qualitative
investigation into *why* repetition-rate and MAUVE disagree with each other, and the
current best candidate for Stage 2. All MAUVE numbers below use the **identical**
audited protocol/reference manifest (`docs/mauve_audit_results.md`): same 1000
reference rows (`reference_seed=42`, saved manifest, no resampling), `mauve_seed=42`,
`featurize_model_name=gpt2-large`, `max_text_length=768`, `num_buckets=auto` — fully
comparable across all 7 rows in the table below.

## 1. Background: what T1f changed

`docs/prefix_corruption_isolation_results.md` (Phase 2 of the prior MAUVE-audit task)
fixed a real confound in the OWT `prefix_corrupt_prob` exposure-bias mitigation: the
old (still-default) code used one tensor (`x0`) for both the flow-matching TARGET and
the denoiser's conditioning input, so corrupting committed-TARGET token ids *also*
silently corrupted the active-position training target (via encoder self-attention,
Fix A), not just the context the model is allowed to condition on. The new opt-in
`prefix_corrupt_preserve_active_targets=True` separates `x0_target` (always clean,
feeds `v_target`) from `x0_condition` (clean except at committed-target positions,
feeds the denoiser input and self-conditioning) — see `train_step.py` and the tests in
`tests/test_prefix_corruption_isolation.py`.

T1f (`configs/training_configs/train_owt_ELF-B_block16_t1f_rho050_prefixcorrupt_fixed_80k.yml`)
is the first training run to actually exercise this fix: `block_round_zero_mix=0.5`
(new, untested rho point — T1c/T1e used 0.4, an earlier T1d used 0.6),
`prefix_corrupt_prob=0.15` (same magnitude as T1e), `prefix_corrupt_preserve_active_targets=true`,
`max_train_steps=80000`, warm-started fresh from the same pretrained ELF-B-OWT
checkpoint as every other run in this lineage. **This changes two variables at once
relative to T1e (rho 0.4→0.5, and the isolation fix) — it is not a clean
single-variable A/B.** Training completed cleanly (no NaNs/errors), checkpoints saved
every ~4000 steps (Flax's `save_checkpoint(..., keep=10)` auto-prunes older ones, so
only checkpoints 40000–80000 survive on disk from this run; 4000–36000 are gone).

## 2. Full N=1000 checkpoint comparison (all same protocol, directly comparable)

| checkpoint | run / config | training steps seen | Gen. PPL | entropy | seq_rep_4 | loop>0.3 | loop>0.5 | loop>0.7 | **MAUVE** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **T1f @ 40000** | rho=0.5, corruption+fix | 40k | 28.49 | 5.079 | 0.069 | 0.8% | 0.1% | 0.0% | **0.718** |
| T1f @ 56000 | rho=0.5, corruption+fix | 56k | 22.76 | 4.958 | 0.102 | 3.7% | 0.5% | 0.0% | 0.700 |
| T1c @ 92000 | rho=0.4, no corruption | 92k | 14.66 | 4.666 | 0.235 | 30.9% | 10.7% | 1.6% | 0.588 |
| T1f @ 80000 (final) | rho=0.5, corruption+fix | 80k | 17.57 | 4.785 | 0.162 | 12.1% | 1.5% | 0.1% | 0.517 |
| T1e @ 84000 | rho=0.4, corruption (confounded) | 84k | 15.26 | 4.691 | 0.210 | 23.3% | 4.5% | 0.6% | 0.479 |
| T1e @ 92000 (final) | rho=0.4, corruption (confounded) | 92k | 13.47 | 4.611 | 0.246 | 31.8% | 7.0% | 0.8% | 0.470 |
| owt_146k @ 146075 | pre-dates this lineage; no rho-mix, no corruption | 146k | **3.90** | **3.70** | **0.635** | **90.5%** | **77.9%** | **47.5%** | **0.080** |
| *(reference)* | human-vs-human OWT ceiling | — | — | — | — | — | — | — | ~0.95 |

Also relevant: the user separately reports a checkpoint trained to **200k steps**
(saved at `/home.na1/ad.wsu.edu/khiem.tran/pvt/checkpoints/block-flows/`, not yet run
through this audited N=1000 protocol) as qualitatively "trash" with MAUVE ≈ 0.3 by
their own informal assessment — consistent in direction with (though less severe than)
`owt_146k@146075`'s measured collapse, and another independent confirmation that more
training steps make this worse, not better.

## 3. Core finding: quality peaks EARLY in training, then degrades monotonically all the way to collapse

Across every single trajectory measured in this whole project (T1c, T1e, T1f, and now
the much-longer `owt_146k`/200k-user-checkpoint): **generative PPL and entropy fall
monotonically with more training steps, while repetition/looping rises monotonically,
all the way to outright collapse if pushed far enough.** `owt_146k@146075`'s PPL=3.90
is not "excellent fluency" — it's the signature of total mode collapse (the model is
so repetitive GPT-2-large finds it almost perfectly predictable); entropy (3.70) and
MAUVE (0.080) confirm it. There is no point in any of these curves where the trend
reverses or plateaus before collapsing. **Do not use PPL alone, or "train longer," as
a quality signal or quality-improvement strategy for this training recipe** — both
actively point toward the worst checkpoints.

**T1f@40000 is the best checkpoint measured in this entire project** (MAUVE=0.718 vs.
the previous best of 0.588 from T1c@92000), despite having the *worst* PPL of the top
rows (28.49). This directly falsifies a simpler "lower PPL → better MAUVE" story: the
relationship is non-monotonic. PPL measures how predictable/confident GPT-2-large
finds the text — which can come from genuine fluency *or* from repetitive,
falsely-confident shortcuts. MAUVE measures whether the *distribution* of generated
samples resembles real text's distribution, which rewards diversity and punishes mode
collapse specifically. Early in training the model hasn't yet learned the low-entropy
shortcuts that eventually tank MAUVE — it's less confident (higher PPL) but still
genuinely diverse.

**Caveat:** T1f's checkpoints before 40000 (i.e. 4000–36000) were already auto-pruned
during training before this sweep started, so we could not test whether something even
earlier is better still. The trend between 40000 (0.718) and 56000 (0.700) suggests it
might be. **Any future run should checkpoint more densely in the 0–50k range** and
plan to stop well before 80k.

## 4. Why MAUVE didn't simply track the repetition metric (qualitative text investigation)

Before the full checkpoint sweep, we compared **T1f@80000** (seq_rep_4=0.162, low
looping) against **T1c@92000** (seq_rep_4=0.235, high looping) and found T1f's MAUVE
(0.517) was still *worse* than T1c's (0.588) — despite T1f looping far less by every
lexical metric tried:
- Exact 4-gram repetition (`seq_rep_4`): T1f lower, even restricted to MAUVE's actual
  768-token judge window (T1f: 0.142 vs T1c: 0.200 in-window) — ruling out "MAUVE just
  doesn't see T1f's repetitive tail" as the explanation.
- A custom near-duplicate-sentence metric (Jaccard≥0.5 over non-stopword content words
  between sentences in the same sample, catching paraphrase-level repetition that exact
  n-grams miss): T1f still lower (0.150 vs T1c's 0.206 mean rate).
- Corpus-level type-token ratio and inter-sample (different-sample) bag-of-words
  Jaccard: roughly comparable, T1f marginally *more* homogeneous across samples
  (0.126 vs 0.117) but not by a margin that plausibly explains the MAUVE gap alone.

**Reading actual generated text directly** found the real difference: T1f@80000
frequently breaks down *within* single sentences — ungrammatical or semantically
nonsensical local phrasing — even in portions with no literal repetition at all.
Examples pulled directly from `t1f_ckpt80000_n1000/gen.jsonl`:
- *"I'm a close near as big as these are, and when they're on a smartphone..."*
- *"connecting to a mobile phone's wireless network by connecting to a micro-music
  content while watching a movie"*
- *"Interconnecting between devices can be heterocyclic, wireless, heterocyclic or
  otherwise connected"* (a chemistry term nonsensically applied to WiFi)

The old failure mode (literal token-repetition collapse) is reduced in *frequency* but
not eliminated — e.g. one T1f@80000 sample's tail degenerates into *"HOW TO TDO IT TO
WRING YOUR ADAME Sports Sports Sports Sports Sports Sports..."* (×22).

T1c@92000's samples, for comparison, also hallucinate entities and invent nonsense
(e.g. a fake "Sana Mattuca" news article, fabricated academic citations with garbled
author names) but stay **locally grammatical** even while looping — e.g. *"the
architectural design of the walls, the life-like design of the monument, the
architectural design of the wallss, the business design of the monument"* is a clear
phrase-level loop, but each clause parses as English.

**Mechanistic hypothesis (not yet isolated/confirmed):** the target-isolation fix makes
training strictly harder — pre-fix, the FM target was itself corrupted when the
conditioning was corrupted, so the model could partially "coast" (even the ground
truth had drifted toward the corruption). Post-fix, the model must produce the *true*
clean continuation even from a corrupted recent context — a harder denoising task. At
80k steps (and with rho=0.5 simultaneously diverting more training mass toward k=0
cold-start rounds, away from long-committed-context rounds), the model may be
under-converged on specifically this harder task, manifesting as pervasive local
incoherence rather than literal repetition. **This was a hypothesis only; it was not
tested by a controlled ablation.** It's superseded in practical importance by §3's
finding — once we found T1f@40000's actual MAUVE (0.718), this particular puzzle
(why 80000's MAUVE sits between T1c and T1e) became secondary to the much larger
and more actionable early-vs-late-checkpoint effect.

## 5. Current recommendation for Stage 2

**Use `T1f @ checkpoint_40000`** (training step 40,000, from
`/scratch/khiem.tran@ad.wsu.edu/elf_block/outputs/elf_b-owt-block16-t1f-rho050-prefixcorrupt-fixed-80k/checkpoint_40000`,
config `configs/training_configs/train_owt_ELF-B_block16_t1f_rho050_prefixcorrupt_fixed_80k.yml`).
MAUVE=0.718, seq_rep_4=0.069, loop>0.5=0.1%, loop>0.7=0.0% — best on every repetition
and distributional-similarity axis measured, at the cost of a higher PPL (28.49) than
later checkpoints, which per §3 is not actually evidence against it.

## 6. Open questions / what a next review should look at

1. **Rho vs. the fix are conflated in T1f.** No single-variable ablation has been run
   (rho=0.4 + the isolation fix, holding rho fixed at T1c/T1e's value). This would
   clarify whether rho=0.5 or the fix (or their interaction) drives T1f's own
   mid-training incoherence pattern described in §4 — though note this may matter less
   now that §3's early-checkpoint effect dominates.
2. **No checkpoint before step 40000 was tested at N=1000** for T1f (auto-pruned
   before this sweep). The MAUVE trend between 40000→56000→80000 is strictly
   decreasing; whether it's still *increasing* going below 40000, or whether 40000 is
   itself near a peak, is unknown. A fresh short run with dense early checkpointing
   (e.g. every 2000–4000 steps from step 0, `max_train_steps` capped around 40–60k)
   would answer this directly.
3. **The §4 local-incoherence hypothesis was never isolated.** If a future run wants
   to understand (not just route around) why the harder/isolated objective produces
   more local incoherence at a fixed, non-trivial step count, that needs its own
   controlled experiment — not attempted here.
4. **The `/checkpoints/block-flows/` 200k checkpoint** the user trained independently
   has not been run through this audited N=1000 protocol (only an informal ~0.3 MAUVE
   estimate exists) — could be added to this table if useful.
5. **This sweep mixes training-run families** (T1c/T1e/T1f share a lineage;
   `owt_146k` predates it entirely, no rho-mix/corruption at all). The "more steps →
   collapse" pattern replicating across both families is the strongest evidence in
   this doc that it's a property of the base training recipe (teacher-forced
   committed-prefix revelation becoming increasingly confident/narrow over time),
   not specific to any one experimental arm — but this was not controlled for
   explicitly (e.g. no single lineage was swept past 92k except `owt_146k`/the user's
   200k checkpoint).

## 7. Reproducing these numbers

All seven rows used the same three-stage pipeline (generate N=1000 → offline
repetition diagnostics → MAUVE against the fixed reference manifest):

```bash
cd src
PY=/scratch/khiem.tran@ad.wsu.edu/conda_envs/blockelf/bin/python
CONFIG=configs/training_configs/train_owt_ELF-B_block16_t1f_rho050_prefixcorrupt_fixed_80k.yml  # or the relevant run's own config.yml
CKPT=/path/to/checkpoint_N

$PY eval_block_uncond.py --config $CONFIG --checkpoint_path $CKPT \
  --num_samples 1000 --batch_size 200 --seed 42 --out_path gen.jsonl

$PY eval_repetition_diagnostics.py --generated_path gen.jsonl --report_path rep.json

$PY eval_mauve.py --generated_path gen.jsonl \
  --reference_dataset embedded-language-flows/openwebtext-t5 \
  --reference_split_label train --allow_train_split_as_reference \
  --reference_manifest_path <saved reference manifest> \
  --num_reference_samples 1000 --mauve_seed 42 --report_path mauve.json
```

(`--reference_dataset`/`--reference_split_label` are required by `eval_mauve.py`'s
argparse even when replaying from a saved manifest, for validation against the
manifest's recorded fields — easy to miss, caused one failed run during this sweep.)
