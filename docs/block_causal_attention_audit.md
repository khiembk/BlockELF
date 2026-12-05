# Block-causal attention audit (P0)

Repo state at the start of this audit: HEAD `938110d50d131f7256b1c675a8e64b80b3637cd4`
(branch `main`), `git status --short` showing only one untracked file
(`src/configs/training_configs/train_owt_ELF-B_block16_ablationB_lowlr_cosine_44k.yml`,
an already-launched eval config, not part of this task). All six files touched by an
earlier, now-abandoned "clean-bucket causal ordering" prototype
(`src/configs/config.py`, `src/modules/model.py`, `src/train.py`, `src/train_step.py`,
`src/utils/block_utils.py`, `src/utils/generation_utils.py`) were reverted with `git
checkout --` before this audit; all six are back to their exact `938110d` content. A
full `pytest tests/ -q --ignore=tests/test_mauve_eval.py` run (CPU, `JAX_PLATFORMS=cpu`)
against this exact state passes (exit 0) and is the regression baseline for P1-A's
legacy-mode bit-exactness test.

Best verified checkpoint referenced throughout: T1f@40k
(`/scratch/khiem.tran@ad.wsu.edu/elf_block/outputs/elf_b-owt-block16-t1f-rho050-prefixcorrupt-fixed-80k/checkpoint_40000`),
MAUVE≈0.718 @ N=1000, seq_rep_4≈0.069, loop>0.5≈0.1%.

## 1. How BlockELF constructs and runs attention today

### 1.1 One shared transformer body for both outputs

`src/modules/model.py`, `ELF.__call__` (lines 76-207): a single stack of
`self.depth` `ELFBlock`s (line 179-187) runs once, under **one** `attention_mask`,
over the concatenated `[prefix tokens; model-mode tokens; content tokens]` sequence.
*After* that loop (line 189: `x = x[:, prefix_len + model_mode_offset:]`), the same
final hidden state `x` is read out twice:

- `decoder_logits` (lines 198-204): `jax.lax.cond(decoder_step_active, ...)` through
  `proj_kernel`/`unembed_kernel` → vocab logits (the CE / token-decoding head).
- `output` (line 206): `FinalLayer(...)` → the flow-matching velocity prediction.

There is **no structural separation** between "the denoiser's view" and "the
decoder's view" of the sequence inside one call — both heads are linear functions of
the identical, identically-masked post-transformer representation. Any
leakage/causality property has to be enforced on the single `attention_mask` fed into
this one call; it is not something that can differ between the two heads unless the
caller runs the model twice with two different masks (which, see §3, is exactly what
inference already does for the decoder vs. denoiser passes, but *without* ever
passing a mask to the decoder pass at all).

### 1.2 Fix A — frozen T5 encoder's committed-context mask

`src/utils/block_utils.py::build_committed_context` (lines 188-201) and its
pre-block-revelation sibling `src/utils/encoder_utils.py::build_self_attn_cond_masks`
(lines 20-28) both compute, for `is_clean = is_source | is_committed_target`:

```
encoder_attention_mask = (is_clean_q & is_clean_k) | (~is_clean_q & is_valid_k)
```

i.e. clean (source+committed) queries see only clean keys; **active queries see
every valid key, clean or active, with no further structure among the active
positions** — the entire active region is one undifferentiated bidirectional mass as
far as this mask is concerned. This is consumed by the actual T5 encoder in
`src/modules/t5_encoder.py` (lines 451-476): `attention_mask` may be rank-2
`(B,S)` (standard padding mask, broadcast over queries) or rank-3 `(B,S,S)` (full
pairwise mask, used here), converted to an additive `-inf`-style bias before
self-attention (line 472). So Fix A's pairwise structure is genuinely enforced
inside the encoder, not a superficial label.

Called identically in training (`train_step.py` line 113-117) and generation
(`generation_utils.py` line 406-412 `generate_block_cond`, line 577-579
`generate_block_uncond`) — train/infer construct the committed context the same way.

### 1.3 Fix C — ELF denoiser's own role-based self-attention mask

`src/modules/model.py` lines 149-171: when `role_clean_mask` is not `None`, special
tokens (time/self-cond-cfg prefix tokens, model-mode tokens) are forced to "clean
query" status (line 164: `is_clean_special = ones(...)`), concatenated with the
caller's `role_clean_mask` (line 165), and:

```python
role_mask = where(is_clean_q, is_clean_k, ones_like(is_clean_k))   # line 168
role_mask = role_mask * attention_mask[:, None, :]                  # line 170 (validity)
```

So: clean queries (committed target + source + all special tokens) see only clean
keys; **active queries see everything valid (clean ∪ active), again with no
ordering among active keys.** This is the mechanism the external task spec
correctly identifies as "not block-causal": it stops clean queries from being
contaminated by active content, but it does **not** stop one active query from
attending to another active query's position regardless of which commit-round
block each belongs to. Both are in the *same* active mass by construction (see §2 —
there is currently no block index computed for active positions at all).

Built in `train_step.py` line 140: `role_clean_mask = None if
legacy_train_attention else clean_mask[:, :, 0]` (`legacy_train_attention` =
`config.block_train_legacy_attention`, default `False`). Threaded as
`denoiser_attention_mask = attention_mask if role_clean_mask is not None else None`
(line 187) through every denoiser-side call (see §4).

At inference, `generation_utils.py::generate_block_uncond` only activates Fix C
(`use_role_aware`, line 545-549) when `config.role_aware_uncond_attention` is `True`
— **OWT's production config sets this to `False`** (the file's own docstring, lines
523-540, documents that role-aware attention *increases* repetition-loop collapse
on OWT's long (1024-token, 64-round) canvas despite lowering Gen. PPL, a known
GPT-2-scoring artifact of repeated text). So **every currently-deployed OWT
checkpoint, including T1f@40k, trains with Fix C's role-aware mask (`role_clean_mask`
is active during training) but infers with it switched off** (`attention_mask=None,
role_clean_mask=None` passed into `_generate_samples_single_batch`, fully-unmasked
bidirectional attention over the whole canvas) — a **train/infer mask mismatch**
that is itself a confound on top of whatever future-active-block leakage exists.
This is load-bearing context for P2: Arm A (legacy control) must match T1f@40k's
actual *inference* behavior (fully unmasked), not its training behavior.

### 1.4 `sample_block_round` — no block structure within the active region

`src/utils/block_utils.py::sample_block_round` (lines 16-74) samples a single
per-example scalar `boundary = cond_len + k*block_size` and derives:

```python
committed_mask = (pos < boundary) & is_valid
active_mask    = (pos >= boundary) & is_valid
```

That's it — `active_mask` is **one** contiguous span from `boundary` to the end of
the valid sequence; the function never subdivides it into the `block_size`-wide
chunks that will actually be committed one-at-a-time in later rounds.
`next_block_mask_from_boundary` (lines 77-92) does identify the *single* next
`[boundary, boundary+block_size)` window, but only for the optional auxiliary
`block_next_loss_weight` loss term — it is never used to build an attention mask,
and it only distinguishes "next block" from "everything after," not a full
per-position block index. **Concretely: there is currently no code anywhere in this
repository that computes `block_id(pos) = floor((pos - boundary) / block_size)` for
active positions.** This computation does not exist yet and is the core new
primitive P1 must add.

## 2. The decoder is currently completely unmasked — training and inference

Both confirmed by direct read, independent of the above:

- **Training**, `train_step.py`, `loss_fn`'s `_decoder_branch` (lines 408-425): its
  `state.apply_fn(...)` call passes neither `attention_mask=` nor
  `role_clean_mask=` — omitted entirely (contrast with `_denoiser_branch`,
  lines 427-466, whose call at lines 441/447 explicitly passes
  `attention_mask=denoiser_attention_mask, role_clean_mask=role_clean_mask`).
  `jax.lax.cond(decoder_step_active, _decoder_branch, _denoiser_branch, None)`
  (line 468) selects exactly one branch per step, so this is not a dead path — it is
  the live CE-loss branch whenever `decoder_step_active` is sampled true
  (`decoder_prob`, drawn via `decoder_step_rng`, line 305 area).
- **Inference**, `generation_utils.py::_dlm_decode_logits_batch` (lines 164-186),
  the shared decoder-head forward used by `_dlm_decode_batch`'s argmax path (lines
  189-197) and by `_sample_decoder_tokens`'s categorical/top-p path — the single
  `model_apply_fn(...)` call at lines 180-185 passes only
  `self_cond_cfg_scale=`/`decoder_step_active=jnp.array(True)`, **no
  `attention_mask`, no `role_clean_mask`, at all.** `generate_block_uncond`'s two
  call sites (lines 619-622 greedy, 630-633 categorical/top-p) pass nothing extra
  either — confirmed by direct read of both call sites (§ above). Same for
  `generate_block_cond` (not re-quoted here; same shared function).

**Consequence**: the token IDs that actually get committed into the growing prefix
every round — the only thing that persists across rounds and that future rounds'
`build_committed_context`/Fix-A re-encoding ever sees — are chosen by a decoder head
with unrestricted bidirectional access to the *entire* active region's current,
about-to-be-discarded latent values, in both training and inference, regardless of
`block_train_legacy_attention`/`role_aware_uncond_attention`/Fix C status. Fix C only
ever constrains the denoiser's velocity-prediction forward pass; it has never
touched the decoder path. This is the single largest, most concrete gap found in
this audit, and is exactly the "decoder is a potential leakage path" concern in the
task spec — a `block_causal_denoiser`-only ablation would leave this path entirely
open, which is why the spec requires `block_causal_both` as a separate, non-default
arm.

## 3. Self-conditioning / CFG mask propagation (denoiser side only)

Read in full in `train_step.py`. All three self-cond/CFG helper closures correctly
thread the same `denoiser_attention_mask`/`role_clean_mask` as the main denoiser
pass — no separate leak here:

- `get_z_input` (self-cond pre-pass, lines 336-359): passes
  `attention_mask=denoiser_attention_mask, role_clean_mask=role_clean_mask` into its
  own `state.apply_fn` call.
- `get_sc_cond_and_uncond` / `get_v_target` / `get_sc_guided_v` (lines 361-404): the
  shared kwargs dict built there includes
  `"attention_mask": denoiser_attention_mask, "role_clean_mask": role_clean_mask`,
  reused for both the conditional and CFG-unconditional forward passes.
- `_denoiser_branch` (lines 427-466) itself: same two kwargs, lines 441 and 447.

So: whatever mask P1 builds for the denoiser, routing it through
`denoiser_attention_mask`/`role_clean_mask` in `train_step.py` is sufficient to reach
self-conditioning and CFG automatically — these are not separate plumbing sites.

## 4. BD3-LM's block-causal mask — exact mechanism, for comparison

Reference: `/home.na1/ad.wsu.edu/khiem.tran/pvt/bd3lms`, `models/dit.py`,
`block_diff_mask` (lines 30-74), reproduced exactly:

```python
x0_flag_q = (q_idx >= n); x0_flag_kv = (kv_idx >= n)        # noisy (xt) vs. clean (x0) side
block_q = (q_idx - n)//block_size if x0_flag_q else q_idx//block_size
block_kv = (kv_idx - n)//block_size if x0_flag_kv else kv_idx//block_size

block_diagonal      = (block_q == block_kv) & (x0_flag_q == x0_flag_kv)              # M_BD
offset_block_causal = (block_q > block_kv) & (x0_flag_kv==1) & (x0_flag_q==0)         # M_OBC
block_causal        = (block_q >= block_kv) & (x0_flag_kv==1) & (x0_flag_q==1)        # M_BC
mask = block_diagonal | offset_block_causal | block_causal
```

Model input is the length-`2n` concatenation `[xt (noisy); x0 (clean)]` (hence the
`x0_flag = idx >= n` split) — **not** two separate forward calls like BlockELF's
denoiser/decoder split. Three components, each with a distinct, named role:

- **M_BD** (block-diagonal): bidirectional self-attention *within* a noisy block (or
  within a clean block) — the noisy query can see every key in its own noisy block
  (and every clean query can see every key in its own clean block).
- **M_OBC** (offset block-causal): a noisy query (block `i`) may see clean (`x0`)
  keys only from **strictly earlier** blocks (`block_q > block_kv`) — this is the
  "conditioning context" grant, analogous to BlockELF's active-query-sees-committed
  rule, except BD3-LM additionally forbids a noisy block from peeking at its *own*
  block's already-resolved `x0` answer (not meaningful in BlockELF, whose committed
  region is contiguous and strictly precedes every active position by construction).
- **M_BC** (block-causal, clean↔clean only): `block_q >= block_kv` — bidirectional
  *within* a clean block, strictly causal *across* clean blocks (block `i`'s clean
  representation can see block `i-1`, `i-2`, ... clean content, never block `i+1`'s,
  even after block `i+1` is itself later resolved). This is the key structural
  difference from BlockELF: **BlockELF's committed/clean region is fully
  bidirectional across all committed blocks** (Fix A/Fix C's `is_clean_q & is_clean_k`
  term has no ordering term at all) — every committed block can always attend to
  every other committed block regardless of commit order. BD3-LM's clean side is
  causal-across-blocks by construction, which is also precisely what licenses their
  KV-caching (`diffusion.py::_ddpm_caching_update`, `store_kv=True` once a block is
  fully unmasked) — a resolved block's clean KV entries, under M_BC, can never change
  again no matter what gets resolved later, so they're safe to cache. BlockELF's
  bidirectional-committed-region design means a newly-committed block can in
  principle change every earlier committed position's representation, so analogous
  caching would be unsound without first adopting an M_BC-style causal-clean
  restriction — **out of scope for this task** (the spec explicitly says do not
  implement Stage 2 / do not change the committed-region bidirectionality; noted here
  only as a difference, not a target to copy).

There is **no analogue of `block_diagonal`'s "`x0_flag_q == x0_flag_kv`, noisy side"
term in BlockELF at all** — i.e. BD3-LM's *noisy*-side self-attention is *already*
restricted to one block at a time (`block_q == block_kv`, strict — a noisy query
cannot see another noisy block's noisy keys, period, only its own-block noisy keys
plus strictly-earlier clean/`x0` keys via M_OBC). BlockELF's active region has no
such restriction today (§2.4 above): it is one single bidirectional mass with no
internal block subdivision. The spec's required `allow(q,j)` formula for BlockELF
(`block_id(j) <= block_id(q)` for active-active, i.e. non-strict, bidirectional
within a block, causal across blocks) is deliberately *looser* than BD3-LM's noisy-
side M_BD (which is same-block-only, not <=) — this is correct and intentional
per the spec: BlockELF's Stage-1 objective jointly denoises *all* remaining active
positions every round (not one block at a time like BD3-LM), so an active query in
block `r` legitimately needs to see earlier *active* blocks' current noisy state too
(they're also being jointly predicted this round, not yet committed) — only *later*
active blocks must be hidden, matching the spec's "future-block leakage" framing
exactly, not BD3-LM's "same-noisy-block-only" framing.

## 5. Frozen T5 encoder — future-token leakage into training targets (document only)

This is a pre-existing, independently-already-documented phenomenon (Fix A's own
code comments, `train_step.py` lines 66-73 and 225-256;
`docs/diagnosis.md` section B; `docs/prefix_corruption_isolation_results.md`),
generalized here to the new task's framing.

`x0 = encode_text(..., attention_mask=encoder_attention_mask, ...)` (line 198) uses
Fix A's mask, under which **active queries see every valid key, including every
other active position** (§1.2). `x0` (and, absent `prefix_corrupt_preserve_active_
targets`, `x0_target == x0`, the literal flow-matching regression target
`v_target = (x0_target - denoiser_z)/(1-t)`, line 318) therefore already encodes,
at every active position, bidirectional contextual information about **every other
active position's true token identity** — including positions in strictly later
commit-order blocks that will not actually be revealed to the model (as committed
context) until some future round, if ever at this training step.

**This means a block-causal mask on the *denoiser's own self-attention* does not,
and cannot, make the training objective itself block-causal.** The denoiser is
still being supervised to match a velocity target (`x0_target`) that was computed
by a fully bidirectional frozen encoder pass over the true future content, no matter
what mask restricts the denoiser's *own* forward computation. This is a second,
independent information pathway — through the training *label*, not through the
model's runtime attention — that `block_attention_mode` cannot close by
construction, and is exactly the spec's "Crucial conceptual caveat — T5 targets."
It does not need fixing for this task (the spec explicitly forbids modifying
T5/targets here), but P0-A and P2's reporting must not conflate "model forward pass
is provably block-causal" with "training signal contains no future information" —
they are different claims, and only the first is achievable by `block_attention_mode`.
The existing `prefix_corrupt_preserve_active_targets` fix (lines 246-256) addresses
a narrower instance of this same general phenomenon (isolating the *corruption*
experiment's target from the leak) but does not, and was never intended to,
eliminate the underlying bidirectional-encoder-target property itself.

## 6. Special tokens, padding, and edge cases

- **Special tokens as a relay risk**: under the *existing* Fix C (`model.py` lines
  149-171), every special token (time-embedding prefix tokens, self-cond-CFG prefix
  tokens, model-mode tokens) is unconditionally classified as a **clean query**
  (line 164: `is_clean_special = ones(...)`, no exception). Per Fix C's rule
  (`role_mask = where(is_clean_q, is_clean_k, ones)`), a clean query — including
  every special token — sees **only clean keys**, i.e. **special tokens currently
  cannot attend to any active-region content at all** when Fix C is active. This
  means special tokens cannot act as an information relay for active-region content
  today: there is nothing for an active query to indirectly learn about other active
  positions *through* a special token, since the special token's own representation
  never incorporated active content in the first place. **This property must be
  preserved by whatever new `block_attention_mode` policy is designed** — the
  simplest safe choice is to keep classifying all special tokens as the lowest
  "block index" / effectively-committed category (visible to everyone as keys,
  restricted to only committed keys as queries), identical to Fix C's existing
  convention, and P1-A test (5) (decoder-path invariance under `block_causal_both`)
  must explicitly re-verify this holds once the decoder path is also masked (the
  decoder path has never been exercised by Fix C before — see §2 — so this
  no-relay property is *not yet verified* for it and must not be assumed).
- **Padding**: `model.py` line 169-170 multiplies `role_mask` by the caller's
  validity `attention_mask`. The caller must pass the real (non-padding)
  `attention_mask` whenever `role_clean_mask` is used (`train_step.py` line 187's
  `denoiser_attention_mask = attention_mask if role_clean_mask is not None else
  None` comment at lines 179-186 documents a previously-fixed real bug of exactly
  this kind — padding keys being treated as valid active content when this
  combination was missed). Any new mask builder must preserve this same
  padding-exclusion behavior unconditionally.
- **Source vs. target / conditional tasks**: Fix A/Fix C's `is_clean = is_source |
  is_committed_target` already treats source tokens as permanently clean/committed
  (round-0 committed, never active) — the new block-causal active-active
  restriction only subdivides positions that are *target* and *active*; source
  positions are never subject to it. `block_id` must be computed in the
  **target coordinate system** (offset from `boundary`/`cond_len`, not from
  absolute sequence position 0) per the spec, exactly because `cond_len` varies
  per-example in the conditional (WMT14/XSum) task and per-round in the OWT
  unconditional task (`boundary = cond_len + k*block_size`, already computed this
  way by `sample_block_round` line 69).
- **All-clean / all-active edge cases**: round `k=0` (OWT unconditional, no source):
  `committed_mask` is all-zero, `active_mask` is all the valid canvas — block index
  0 for every active position, so the new restriction has zero effect at `k=0` (every
  active position is in the same, lowest block) — consistent with needing `k=0` as a
  no-op sanity check in P1-A test (2). Last/partial round: `active_mask`'s final
  block may be shorter than `block_size` (canvas end or EOS truncation) — `block_id`
  arithmetic (`floor((pos-boundary)/block_size)`) handles this correctly without
  special-casing since it only compares block indices, never relies on a block being
  full-width.

## 7. Summary of the gap `block_attention_mode` must close

| Path | Current masking | Gap |
|---|---|---|
| T5 encoder (Fix A) | clean-query→clean-key only; active-query→any valid key | Not in scope to change (spec: do not alter targets/encoder) |
| Denoiser self-attn, train (Fix C) | clean-query→clean-key only; active-query→any valid key, **no active-active ordering** | Needs active-active `block_id(j)<=block_id(q)` restriction |
| Denoiser self-attn, self-cond/CFG | mirrors main denoiser pass exactly (§3) | Automatically fixed once denoiser mask builder is fixed |
| Decoder, train (`_decoder_branch`) | **no mask at all** | Needs full mask (committed-committed, active-committed, active-active-causal) under `block_causal_both` |
| Decoder, inference (`_dlm_decode_logits_batch`) | **no mask at all**, both `generate_block_cond` and `generate_block_uncond` | Same as above |
| Inference denoiser (`generate_block_uncond`) | Fix C only when `role_aware_uncond_attention=True`; OWT prod config disables it (train/infer mismatch, §1.3) | New mode must be explicit and independent of this flag |

This confirms the external task spec's hypothesis is well-targeted: the concrete,
previously-unquantified gap is (a) active-to-active attention within the denoiser has
no block ordering at all today, and (b) the decoder path — which is what actually
determines the committed token IDs — has no masking whatsoever, in training or
inference, under any existing flag. Next step (P0-A) is to measure, not assume, how
much the *decoder's* committed output actually changes when only future active-block
latents are perturbed, on the frozen T1f@40k checkpoint.
