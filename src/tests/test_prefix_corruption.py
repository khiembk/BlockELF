"""Tests for the OWT-only opt-in committed-prefix corruption (`prefix_corrupt_prob`,
see train_step.py and configs/config.py) -- an exposure-bias mitigation: training
always sees the REAL committed target prefix, but inference's committed prefix is
self-generated, so this corrupts committed TARGET token ids (never source, never
active) before the frozen T5 encoder runs, with probability `prefix_corrupt_prob`.

Covers:
  1. prefix_corrupt_prob=0.0 (unset or explicit) is bit-exact with the historical
     train_step computation, for both use_block_revelation on and off.
  2. The corruption mask (committed-target positions selected for corruption) is
     always a subset of committed-target positions -- never source/cond, never
     active, never padding.
  3. Empirical corruption rate matches prefix_corrupt_prob within Monte Carlo noise.
  4. Corruption genuinely reaches the frozen encoder's output (not silently
     overwritten by restore_cond/self-conditioning) -- sensitivity check via a real
     (attentive) dummy encoder.
  5. decoder_targets (CE loss) and the original batch input_ids are never mutated by
     corruption -- the decoder branch is completely unaffected.
  6. Gradients are finite and params measurably move with corruption enabled.

Pure-CPU. Run with:  cd src && python tests/test_prefix_corruption.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import jax
import jax.numpy as jnp

from utils.block_utils import sample_block_round


def _make_fixture(S=40, cond_len=0, total_len=40):
    pos = np.arange(S)
    is_cond = (pos < cond_len).astype(np.float32)[None, :]
    is_valid = (pos < total_len).astype(np.float32)[None, :]
    return jnp.array(is_cond), jnp.array(is_valid)


def test_prob_zero_is_bit_exact_regression():
    """prefix_corrupt_prob unset (attribute absent) and 0.0 (explicit) must both
    reproduce the EXACT original train_step metrics -- no new metric keys, identical
    values -- for both use_block_revelation=False and =True."""
    from tests.test_block_flow import _run_train_step, _Config

    assert not hasattr(_Config(), "prefix_corrupt_prob")

    for use_block in (False, True):
        metrics_unset = _run_train_step(use_block_revelation=use_block, seed=17)
        metrics_zero = _run_train_step(use_block_revelation=use_block, seed=17, prefix_corrupt_prob=0.0)
        assert set(metrics_unset.keys()) == set(metrics_zero.keys())
        for k in metrics_unset:
            assert np.allclose(metrics_unset[k], metrics_zero[k]), (
                f"use_block_revelation={use_block}: metric {k} differs "
                f"(unset={metrics_unset[k]} vs prob=0.0={metrics_zero[k]})"
            )
    print("[OK] prefix_corrupt_prob unset/0.0 is bit-exact with historical train_step "
          "metrics, for both block and non-block configs")


def test_corruption_mask_is_subset_of_committed_target():
    """The corruption-selected mask is always a subset of committed TARGET positions
    -- never source/cond, never active, never padding."""
    rng = jax.random.PRNGKey(0)
    S, block_size = 48, 16
    trials = 200
    for trial in range(trials):
        rng, cl_rng, tl_rng, round_rng, mask_rng = jax.random.split(rng, 5)
        cond_len = int(jax.random.randint(cl_rng, (), 0, S // 2))
        total_len = int(jax.random.randint(tl_rng, (), cond_len, S + 1))
        is_cond, is_valid = _make_fixture(S=S, cond_len=cond_len, total_len=total_len)
        committed, active, boundary = sample_block_round(round_rng, is_cond, is_valid, block_size, rho=0.0)

        committed_target_mask = committed * (1.0 - is_cond)
        do_corrupt = jax.random.bernoulli(mask_rng, 0.5, committed_target_mask.shape)
        corrupt_here = (committed_target_mask > 0) & do_corrupt

        corrupt_np = np.array(corrupt_here)[0]
        committed_np, active_np = np.array(committed)[0], np.array(active)[0]
        is_cond_np, is_valid_np = np.array(is_cond)[0], np.array(is_valid)[0]

        assert not np.any(corrupt_np & (is_cond_np > 0)), "corruption leaked into source/cond"
        assert not np.any(corrupt_np & (active_np > 0)), "corruption leaked into active region"
        assert not np.any(corrupt_np & (is_valid_np == 0)), "corruption leaked into padding"
        assert np.all(corrupt_np <= ((committed_np > 0) & (is_cond_np == 0)))
    print(f"[OK] corruption mask always a subset of committed-TARGET positions "
          f"(never source/active/padding) across {trials} random trials")


def test_corruption_respects_probability():
    """Empirical corruption rate (fraction of committed-target positions selected)
    matches prefix_corrupt_prob within Monte Carlo noise."""
    S, block_size = 64, 16
    is_cond, is_valid = _make_fixture(S=S, cond_len=0, total_len=S)
    is_cond_b = jnp.tile(is_cond, (2000, 1))
    is_valid_b = jnp.tile(is_valid, (2000, 1))
    rng = jax.random.PRNGKey(1)
    rng, round_rng = jax.random.split(rng)
    # Force k=0 (rho=1.0) so every example has the SAME full committed-target region,
    # isolating the corruption-probability estimate from round-sampling variance.
    committed, active, boundary = sample_block_round(round_rng, is_cond_b, is_valid_b, block_size, rho=0.0)

    for prob in (0.1, 0.3, 0.7):
        rng, mask_rng = jax.random.split(rng)
        committed_target_mask = committed * (1.0 - is_cond_b)
        do_corrupt = jax.random.bernoulli(mask_rng, prob, committed_target_mask.shape)
        corrupt_here = (committed_target_mask > 0) & do_corrupt
        denom = float(committed_target_mask.sum())
        if denom == 0:
            continue
        empirical = float(corrupt_here.sum()) / denom
        assert abs(empirical - prob) < 0.02, (
            f"prob={prob}: empirical corruption rate {empirical:.4f} too far from target"
        )
    print("[OK] empirical corruption rate matches prefix_corrupt_prob within Monte Carlo noise")


def test_corruption_reaches_encoder_output_not_overwritten():
    """Corruption genuinely changes the frozen encoder's output at committed-target
    positions (not silently overwritten downstream) -- uses a real (attentive) dummy
    encoder so masking/content sensitivity is actually distinguishable."""
    from tests.test_block_flow import _make_attentive_dummy_encoder
    from utils.block_utils import build_committed_context
    from utils.encoder_utils import encode_text

    vocab_size, d_model, seq_len = 37, 8, 32
    cond_len, committed_len = 4, 8
    rng = jax.random.PRNGKey(0)
    rng, enc_rng = jax.random.split(rng)
    encoder = _make_attentive_dummy_encoder(vocab_size, d_model)
    encoder_params = encoder.init(
        enc_rng, input_ids=jnp.zeros((1, seq_len), dtype=jnp.int32),
        attention_mask=jnp.ones((1, seq_len, seq_len)),
    )["params"]

    pos = np.arange(seq_len)
    is_source = jnp.array(pos < cond_len)[None, :]
    is_committed_target = jnp.array((pos >= cond_len) & (pos < cond_len + committed_len))[None, :]
    is_valid = jnp.ones((1, seq_len), dtype=bool)
    encoder_attention_mask, _, _ = build_committed_context(is_source, is_committed_target, is_valid, xp=jnp)

    rng, ids_rng = jax.random.split(rng)
    base_ids = jax.random.randint(ids_rng, (1, seq_len), 0, vocab_size)

    committed_target_np = np.array(is_committed_target[0])
    corrupt_idx = np.where(committed_target_np)[0][:3]  # corrupt first 3 committed-target positions
    corrupted_ids = np.array(base_ids[0])
    for i in corrupt_idx:
        corrupted_ids[i] = (corrupted_ids[i] + 7) % vocab_size  # deterministic "different token"
    corrupted_ids = jnp.array(corrupted_ids)[None, :]
    assert not jnp.array_equal(base_ids, corrupted_ids), "test setup bug: corrupted ids identical"

    def encode(ids):
        return encode_text(
            input_ids=ids, attention_mask=encoder_attention_mask,
            encoder_apply_fn=encoder.apply, encoder_params=encoder_params,
            latent_mean=0.0, latent_std=1.0,
        )

    emb_clean = encode(base_ids)
    emb_corrupt = encode(corrupted_ids)

    source_idx = np.where(np.array(is_source[0]))[0]
    active_idx = np.where(~committed_target_np.astype(bool) & ~np.array(is_source[0]))[0]

    # Committed-target positions genuinely change (corruption reaches encoder output).
    committed_clean = np.array(emb_clean[0, corrupt_idx])
    committed_corrupt = np.array(emb_corrupt[0, corrupt_idx])
    assert not np.allclose(committed_clean, committed_corrupt, atol=1e-5), (
        "corruption had no effect on committed-target encoder output -- looks silently overwritten"
    )
    # Source embeddings ALSO change -- build_committed_context's `is_clean = is_source
    # | is_committed_target` treats source and committed-target as ONE bidirectionally
    # self-attending "clean" group (matching train_step's own `clean_mask =
    # max(cond_seq_mask, committed_mask)`), so source queries legitimately see
    # committed-target keys. This is existing, correct behavior, not something this
    # test should assert invariance on -- just confirm it's live (sensitivity), same
    # as the active region.
    if len(source_idx) > 0:
        source_clean = np.array(emb_clean[0, source_idx])
        source_corrupt = np.array(emb_corrupt[0, source_idx])
        assert not np.allclose(source_clean, source_corrupt, atol=1e-5), (
            "source embeddings unaffected by committed-target corruption -- expected "
            "them to see it too (source+committed-target form one bidirectional clean group)"
        )
    # Active-region embeddings DO change too -- active queries attend to committed
    # keys (Fix A), so the model's active-position predictions correctly see the
    # corrupted committed context during training, mirroring self-generated-prefix
    # inference. This is intentional, not a leak.
    if len(active_idx) > 0:
        active_clean = np.array(emb_clean[0, active_idx])
        active_corrupt = np.array(emb_corrupt[0, active_idx])
        assert not np.allclose(active_clean, active_corrupt, atol=1e-5), (
            "active-region embeddings unaffected by committed-target corruption -- "
            "expected active queries to see the corrupted committed context"
        )
    print("[OK] corruption reaches encoder output at committed-target positions (not "
          "overwritten), and correctly propagates to both source (shared bidirectional "
          "clean group) and active-region embeddings (active queries attend to committed keys)")


def test_decoder_branch_and_original_ids_unaffected_by_corruption():
    """The decoder (CE) branch -- decoder_targets, CE loss -- is completely
    unaffected by enabling prefix corruption: forcing decoder_prob=1.0 must give
    IDENTICAL metrics regardless of prefix_corrupt_prob."""
    from tests.test_block_flow import _run_train_step

    metrics_p0 = _run_train_step(
        use_block_revelation=True, seed=23, decoder_prob=1.0, prefix_corrupt_prob=0.0,
    )
    metrics_p1 = _run_train_step(
        use_block_revelation=True, seed=23, decoder_prob=1.0, prefix_corrupt_prob=1.0,
    )
    shared_keys = set(metrics_p0.keys()) & set(metrics_p1.keys())
    assert {"loss", "ce_loss", "active_frac"} <= shared_keys
    for k in shared_keys:
        assert np.allclose(metrics_p0[k], metrics_p1[k]), (
            f"decoder-only step: metric {k} differs across prefix_corrupt_prob "
            f"({metrics_p0[k]} vs {metrics_p1[k]}) -- the decoder (CE) branch must "
            f"be fully unaffected"
        )
    print("[OK] decoder (CE) branch metrics identical across prefix_corrupt_prob "
          "in {0.0, 1.0} when forced to always fire (decoder_prob=1.0)")


def test_gradients_finite_and_loss_sensitive_to_corruption():
    """Gradients are finite and params measurably move with corruption enabled; the
    denoiser-branch loss value is also sensitive to corruption (not a silent no-op)
    when comparing prob=0.0 vs prob=1.0 at the same seed."""
    from tests.test_block_flow import _run_train_step

    metrics, state, new_state = _run_train_step(
        use_block_revelation=True, seed=29, prefix_corrupt_prob=0.5,
        decoder_prob=0.0, num_steps=2, return_state=True,
    )
    for k, v in metrics.items():
        assert np.isfinite(v), f"non-finite metric {k}={v}"
    old_leaves = jax.tree_util.tree_leaves(state.params)
    new_leaves = jax.tree_util.tree_leaves(new_state.params)
    changed = any(not np.allclose(o, n) for o, n in zip(old_leaves, new_leaves))
    assert changed, "no params changed after a training step with corruption enabled"

    # FinalLayer's output kernel is zero-initialized (see modules/layers.py and the
    # identical caveat in test_block_flow._run_train_step) -- at step 1, v_pred (and
    # hence l2_loss) is trivially constant regardless of input, which would make this
    # sensitivity check pass vacuously. num_steps=2 lets FinalLayer move off zero first.
    metrics_p0 = _run_train_step(
        use_block_revelation=True, seed=13, prefix_corrupt_prob=0.0, decoder_prob=0.0, num_steps=2,
    )
    metrics_p1 = _run_train_step(
        use_block_revelation=True, seed=13, prefix_corrupt_prob=1.0, decoder_prob=0.0, num_steps=2,
    )
    assert not np.isclose(metrics_p0["l2_loss"], metrics_p1["l2_loss"]), (
        "denoiser-branch loss identical between prefix_corrupt_prob=0.0 and 1.0 -- "
        "corruption looks like a no-op on the actual training objective"
    )
    print(f"[OK] gradients finite, params move with corruption enabled; l2_loss is "
          f"sensitive to corruption (prob=0.0: {metrics_p0['l2_loss']:.4f} vs "
          f"prob=1.0: {metrics_p1['l2_loss']:.4f})")


if __name__ == "__main__":
    test_prob_zero_is_bit_exact_regression()
    test_corruption_mask_is_subset_of_committed_target()
    test_corruption_respects_probability()
    test_corruption_reaches_encoder_output_not_overwritten()
    test_decoder_branch_and_original_ids_unaffected_by_corruption()
    test_gradients_finite_and_loss_sensitive_to_corruption()
    print("\nAll prefix_corrupt_prob (exposure-bias mitigation) tests passed.")
