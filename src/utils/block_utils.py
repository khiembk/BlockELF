"""Fixed-size block revelation for Stage-1 block-to-block generation.

On revelation round k, the committed target prefix is {1, ..., min(k*b, L)}; every
remaining ("active") target position is noised and supervised this round, matching
Algorithm 1 / 2 of the Adaptive BlockFlow spec (docs/main.tex). Unlike the full
Gaussian-to-categorical reformulation in that spec, this reuses ELF's existing
continuous-embedding flow: committed positions (source + already-committed target)
are treated exactly like the existing clean "cond" tokens, just extended to include
the committed target prefix.
"""

import jax
import jax.numpy as jnp


def sample_block_round(rng, cond_seq_mask, attention_mask, block_size: int, rho: float = 0.0):
    """Sample a per-example committed/active split for one block-revelation round.

    Args:
        rng: JAX PRNGKey.
        cond_seq_mask: (B, S) float/bool, 1 at source ("cond") positions.
        attention_mask: (B, S) float/bool, 1 at any valid (non-pad) position.
        block_size: fixed commit size b (>=1).
        rho: OWT-only opt-in round-sampling curriculum mix, in [0, 1]. Default 0.0
            reproduces the EXACT original single-uniform-draw code path (same PRNG
            consumption, same outputs, bit-for-bit) -- every existing caller/config is
            therefore unaffected unless it explicitly opts in. When rho > 0, k is drawn
            from the mixture q_rho(k|K_i) = (1-rho)/K_i + rho*1[k=0]: with probability
            rho, k is forced to 0 (never-yet-revealed-anything round); otherwise k is
            drawn exactly as before, k ~ Uniform{0,...,K_i-1}. This directly counters
            the late-round-heavy effective training weight documented in
            docs/owt_collapse_root_cause_findings.md section on round-sampling
            imbalance -- see that doc's corrected (batch-pooled, not per-example)
            simulation of the actual effect size. Does not touch committed_mask/
            active_mask/boundary semantics, encoder masking, or any loss computation;
            only shifts which k gets sampled before those are built from it.

    Returns:
        committed_mask: (B, S) float32, 1 at source + committed-target positions
            (i.e. positions that stay clean this round; cond ⊆ committed).
        active_mask: (B, S) float32, 1 at target positions to noise/supervise this
            round. Always disjoint from committed_mask and from padding.
        boundary: (B,) float32, absolute index of the first active position
            (cond_len + k*block_size). Exposed for logging/debugging only.
    """
    cond_seq_mask = cond_seq_mask.astype(jnp.float32)
    attention_mask = attention_mask.astype(jnp.float32)
    is_valid = attention_mask > 0

    cond_len = cond_seq_mask.sum(axis=1)            # (B,)
    total_len = attention_mask.sum(axis=1)           # (B,)
    target_len = jnp.maximum(total_len - cond_len, 0.0)
    target_len_safe = jnp.maximum(target_len, 1.0)

    # K_i = ceil(target_len_i / b) rounds; k sampled uniformly from [0, K_i) by default.
    num_rounds = jnp.ceil(target_len_safe / block_size)
    if rho == 0.0:
        # Exact original code path -- unchanged PRNG consumption/outputs.
        u = jax.random.uniform(rng, cond_len.shape)
        k = jnp.floor(u * num_rounds)
    else:
        rng_u, rng_mix = jax.random.split(rng)
        u = jax.random.uniform(rng_u, cond_len.shape)
        k_uniform = jnp.floor(u * num_rounds)
        force_zero = jax.random.bernoulli(rng_mix, rho, cond_len.shape)
        k = jnp.where(force_zero, jnp.zeros_like(k_uniform), k_uniform)
    committed_target_len = k * block_size            # < target_len_safe whenever target_len > 0

    boundary = cond_len + committed_target_len        # (B,)
    pos = jnp.arange(cond_seq_mask.shape[1], dtype=jnp.float32)[None, :]  # (1, S)

    committed_mask = ((pos < boundary[:, None]) & is_valid).astype(jnp.float32)
    active_mask = ((pos >= boundary[:, None]) & is_valid).astype(jnp.float32)
    return committed_mask, active_mask, boundary


def next_block_mask_from_boundary(active_mask, boundary, block_size: int):
    """(B, S) subset of `active_mask`: active positions in [boundary, boundary +
    block_size) -- i.e. the committed-NEXT target block once this round's commit
    actually lands. Always a strict subset of `active_mask` (never beyond it, never
    includes committed/source/padding positions, which `active_mask` already
    excludes), and contains at most `block_size` positions per example. Pure function
    of `sample_block_round`'s own outputs -- no new randomness, no model/params
    dependency. Used by the OWT-only opt-in `block_next_loss_weight` training option
    (see train_step.py and configs.config.Config.block_next_loss_weight) and reusable
    as a plain diagnostic (next_block_token_count) independent of whether that option
    is actually enabled.
    """
    seq_len = active_mask.shape[1]
    positions = jnp.arange(seq_len, dtype=jnp.float32)[None, :]
    in_next_block = (positions >= boundary[:, None]) & (positions < boundary[:, None] + block_size)
    return ((active_mask > 0) & in_next_block).astype(active_mask.dtype)


def _staggered_bk(desired_block_size: float, length: float, max_block_size: float = None):
    """(b, k) schedule-shape parameters, ported exactly from the reference `setdlms`
    repo's `StaggeredNoise.init_schedule` (src/noise_schedule/noise_schedules.py),
    `desired_block_size not in [1, max_block_size]` branch — the one actually used by
    its LM1B training config (`configs/noise/staggered.yaml` +
    `bash_scripts/run_train_setdlm_lm1b.sh`, which sets `desired_block_size=4`,
    `max_block_size=2*desired_block_size`, `length=128`). `b` is the window width
    (in timestep units) over which one position transitions from fully-noisy to
    fully-resolved; `k` is the power-law shape of that transition. Both are derived
    deterministically from `desired_block_size`/`length` — there is no free "intensity"
    knob to tune, unlike this repo's first (abandoned) stagger_scale attempt.
    """
    if max_block_size is None:
        max_block_size = 2.0 * desired_block_size
    desired_num_blocks = length / desired_block_size
    desired_area = 1.0 / (2.0 * desired_num_blocks)
    b = max_block_size / (length + max_block_size - 1.0)
    k = desired_area / (b - desired_area)
    return b, k


def compute_staggered_timesteps(t_global, cond_seq_mask, attention_mask, block_size: int, target_capacity: int):
    """Per-position effective timestep: a faithful port of SetDLM's `StaggeredNoise`
    (see `_staggered_bk` and the reference repo's `noise_schedules.py`), re-derived for
    this repo's OPPOSITE time convention (t=0 noise -> t=1 clean; SetDLM's masked
    discrete diffusion uses t=0 clean -> t=1 masked).

    Unlike a discrete per-round reveal (`sample_block_round`), there is no "committed
    boundary" sampled at all: every target position gets its own continuous effective
    timestep, smoothly and monotonically increasing left-to-right across the *entire*
    target region, as a function of (a) its absolute position within that region and
    (b) one globally-sampled `t_global` (same scalar `sample_timesteps` already draws).
    A single training step therefore supervises positions at every stage of
    revelation — from untouched noise far from the start to fully-resolved right at the
    start — simultaneously, which is the actual SetDLM mechanism (their title:
    "interpolating token orderings between autoregression and diffusion"), not a
    localized approximation of it.

    Positions exactly at the start of the target region reach t_pos=1 (fully resolved)
    almost immediately as t_global grows past ~0; positions at the far end only start
    resolving once t_global approaches 1. Source ("cond") positions are unaffected here
    — they're forced clean via the existing `cond_seq_mask` override already passed to
    `add_noise`, same as always.

    v3 fix: the position-rank used to place each position on the [0, 1-b] schedule
    range is normalized by that example's OWN real target length (from
    `attention_mask`), not the fixed `target_capacity`. The reference repo's `length`
    hyperparameter assumes every example's canvas is actually filled with content
    (true for packed/wrapped corpora); LM1B sentences are short (mean ~35 tokens) and
    are tokenized/used one-per-example (not packed) into a 128-token canvas, so most of
    each example's "target region" is pad, not real content. Normalizing by the fixed
    target_capacity crushed a typical short example's entire real content into a tiny
    initial slice of the schedule (e.g. loc in [0, 0.21] for a 35-token example, out of
    the full [0, 0.80] range) while padding occupied the unused rest — and, since the
    crushed fraction depends on each example's own length, different examples
    effectively trained under very different schedules despite sharing the same
    `t_global` distribution. That inconsistency (not just generic exposure bias) is the
    most likely cause of the checkpoint-to-checkpoint quality oscillation seen in the
    first version of this function. `b`/`k` (the schedule's width/shape) are still
    derived from the fixed `target_capacity`, matching the reference repo's intended
    block_size granularity; only the position normalization is now per-example.

    Args:
        t_global: (B,) per-example timestep, as already sampled by sample_timesteps.
        cond_seq_mask: (B, S) float/bool, 1 at source ("cond") positions.
        attention_mask: (B, S) float/bool, 1 at any valid (non-pad) position — used to
            derive each example's real (unpadded) target length.
        block_size: fixed commit size b (>=1) — plays the role of SetDLM's
            `desired_block_size` (their published LM1B config matches its reveal
            granularity to this exact parameter).
        target_capacity: the maximum possible target-region length (e.g.
            `max_length - max_input_length`, or `max_length` when unconditional) —
            plays the role of SetDLM's fixed `length` hyperparameter (used only for the
            `b, k` schedule-shape derivation now, not for position normalization).

    Returns:
        t_pos: (B, S) float32 per-position effective timestep.
    """
    b, k = _staggered_bk(float(block_size), float(target_capacity))

    cond_len = cond_seq_mask.astype(jnp.float32).sum(axis=1)  # (B,)
    total_len = attention_mask.astype(jnp.float32).sum(axis=1)  # (B,)
    target_len = jnp.maximum(total_len - cond_len, 1.0)  # (B,) real (unpadded) target length

    pos = jnp.arange(cond_seq_mask.shape[1], dtype=jnp.float32)[None, :]  # (1, S)
    rank_in_target = pos - cond_len[:, None]  # 0 at first target position, grows rightward
    rank_norm = jnp.clip(rank_in_target / jnp.maximum(target_len[:, None] - 1.0, 1.0), 0.0, 1.0)
    loc = rank_norm * (1.0 - b)

    x = jnp.clip((t_global[:, None] - loc) / b, 0.0, 1.0)
    return x ** k


def compute_active_block_id(active_mask, boundary, block_size: int):
    """(B, S) int32 block index for ACTIVE positions, in TARGET coordinates:
    `floor((pos - boundary) / block_size)`. `-1` (sentinel, never a valid block id)
    at every non-active position (committed target, source, padding) -- callers must
    gate on their own committed/clean mask before reading this array, exactly as
    `next_block_mask_from_boundary` already requires its caller to respect
    `active_mask`. Block 0 is the NEXT block to be committed this round
    (positions [boundary, boundary+block_size)); block 1 is the one after, etc. --
    monotonically non-decreasing left-to-right, consistent with left-to-right
    commit order, with NO upper bound (unlike `next_block_mask_from_boundary`,
    which only ever isolates block 0). Used by the OWT-only opt-in
    `block_attention_mode` option (configs.config.Config.block_attention_mode) to
    build the active-to-active block-causal restriction
    `build_role_attention_mask` needs -- see that function's docstring for the
    full `allow(q,j)` rule this is one ingredient of. Pure function of
    `sample_block_round`'s own `boundary` output (plus `active_mask`, itself pure);
    no new randomness, no model/params dependency.
    """
    pos = jnp.arange(active_mask.shape[1], dtype=jnp.float32)[None, :]
    block_id = jnp.floor((pos - boundary[:, None]) / block_size).astype(jnp.int32)
    return jnp.where(active_mask > 0, block_id, jnp.int32(-1))


def build_role_attention_mask(is_clean, active_block_id=None, xp=jnp):
    """Pure (B, S, S) pairwise self-attention allow-mask over a single, already-
    concatenated token axis (real content plus any prepended special tokens --
    see `modules.model.ELF.__call__`'s `role_clean_mask`/`role_active_block_id`
    docstring for how the two axes get stitched together before this is called).

    `is_clean`: (B, S) bool -- 1 at committed (source + already-committed target)
    positions AND at every prepended special token (time/self-cond-cfg/model-mode)
    -- i.e. exactly Fix C's existing "clean" definition, generalized to also cover
    this function's new special-token convention (see below).

    `active_block_id`: optional (B, S) int32, meaningful ONLY where `is_clean` is
    False (i.e. real active-target positions); value at every `is_clean` position
    (including special tokens) is never read, so any sentinel works there as long
    as the caller is consistent -- `compute_active_block_id`'s `-1` is the
    convention used throughout this repo.

    allow(q, j) = is_clean(q) ? is_clean(j)
                              : is_clean(j) OR (active_block_id(j) <= active_block_id(q))

    i.e.:
      - clean query (committed target / source / special token): sees only clean
        keys (Fix C's existing rule, unchanged) -- never sees active content at all,
        so special tokens cannot relay active-region information to any later
        clean/committed query (see docs/block_causal_attention_audit.md section 6).
      - active query: sees every clean key (unchanged -- active always sees all
        committed context) PLUS every active key whose block index is <= its own
        (bidirectional within a block, causal across blocks -- this is the ONLY
        new restriction relative to the pre-existing Fix C rule, which let every
        active query see every other active key regardless of block).

    `active_block_id=None` reproduces the EXACT original Fix C formula
    (`where(is_clean_q, is_clean_k, ones)`), bit-for-bit -- every existing
    `role_clean_mask`-using caller is therefore unaffected unless it explicitly
    also passes `active_block_id`.
    """
    is_clean_q = is_clean[:, :, None]
    is_clean_k = is_clean[:, None, :]
    if active_block_id is None:
        return jnp.where(is_clean_q, is_clean_k, jnp.ones_like(is_clean_k)).astype(xp.float32)
    block_id_q = active_block_id[:, :, None]
    block_id_k = active_block_id[:, None, :]
    active_sees_active = block_id_k <= block_id_q
    allow_as_active_query = is_clean_k | active_sees_active
    return jnp.where(is_clean_q, is_clean_k, allow_as_active_query).astype(xp.float32)


def build_committed_context(is_source, is_committed_target, is_valid, xp=jnp):
    """Build (encoder_attention_mask, attention_mask, clean_mask) for a fixed committed
    prefix, mirroring `encoder_utils.build_self_attn_cond_masks` but with "clean"
    covering source ∪ committed target instead of just source. Used at inference time
    when re-encoding the growing committed context each revelation round.
    """
    is_clean = is_source | is_committed_target
    encoder_attention_mask = (
        (is_clean[:, :, None] & is_clean[:, None, :]) |
        (~is_clean[:, :, None] & is_valid[:, None, :])
    ).astype(xp.float32)
    attention_mask = is_valid.astype(xp.float32)
    clean_mask = is_clean.astype(xp.float32)
    return encoder_attention_mask, attention_mask, clean_mask
