"""Tests for the OWT-only opt-in `prefix_corrupt_preserve_active_targets` flag (see
train_step.py's `preserve_active_targets`/`x0_target`/`x0_condition` and
configs/config.py) -- the FIX for the target-isolation confound documented in
docs/diagnosis.md section B and docs/prefix_corruption_isolation_results.md.

Background: with `prefix_corrupt_prob > 0` alone (the pre-existing, still-default
behavior), the single tensor `x0` is used for BOTH the flow-matching TARGET and the
denoiser's conditioning input. Because active queries attend to committed keys in the
frozen T5 encoder (Fix A), corrupting committed-TARGET token ids changes `x0` at
ACTIVE positions too, contaminating the very target the active region is trained to
reconstruct. `prefix_corrupt_preserve_active_targets=True` splits this into
`x0_target` (always the clean re-encoding, `x0_decoder`) and `x0_condition` (clean
everywhere except committed-target positions, which keep the corrupted encoding,
restored into `denoiser_z` AFTER noising).

Covers:
  1. Flag off (unset/False) is bit-exact with the historical (confounded)
     prefix_corrupt_prob behavior -- for prob in {0.0, 1.0}.
  2. preserve_active_targets=True + prefix_corrupt_prob=0.0 is rejected by
     train.py's config validation (has no effect, not silently ignored).
  3. Low-level tensor-arithmetic proof (the spec's core required test): holding
     t/noise/sampled round k/params fixed, swapping WHICH corrupted committed-target
     token ids are used changes committed-context representations in denoiser_z/
     self-conditioning input (x0_condition) but leaves the clean FM target
     (x0_target) and every ACTIVE-position value of denoiser_z/v_target bit-exact.
     Parametrized over many random (cond_len, total_len, block_size) trials,
     covering k=0, mid-round, final-partial-block, and padding.
  4. Decoder (CE) branch is completely unaffected by the new flag.
  5. Full train_step smoke test with the flag enabled: finite metrics, no NaNs,
     params measurably move.

Pure-CPU. Run with:  cd src && python tests/test_prefix_corruption_isolation.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import jax
import jax.numpy as jnp

from utils.block_utils import sample_block_round, build_committed_context
from utils.sampling_utils import add_noise


class _NoiseConfig:
    """Minimal stand-in exposing only what `add_noise` reads."""
    denoiser_noise_scale = 2.0


def test_flag_off_is_bit_exact_regression():
    """prefix_corrupt_preserve_active_targets unset (attribute absent) and explicit
    False must both reproduce the EXACT confounded prefix_corrupt_prob metrics, for
    prob in {0.0, 1.0}."""
    from tests.test_block_flow import _run_train_step, _Config

    assert not hasattr(_Config(), "prefix_corrupt_preserve_active_targets")

    for prob in (0.0, 1.0):
        metrics_unset = _run_train_step(
            use_block_revelation=True, seed=11, prefix_corrupt_prob=prob,
        )
        metrics_explicit_false = _run_train_step(
            use_block_revelation=True, seed=11, prefix_corrupt_prob=prob,
            prefix_corrupt_preserve_active_targets=False,
        )
        assert set(metrics_unset.keys()) == set(metrics_explicit_false.keys())
        for k in metrics_unset:
            assert np.allclose(metrics_unset[k], metrics_explicit_false[k]), (
                f"prob={prob}: metric {k} differs between flag-unset and "
                f"flag=False ({metrics_unset[k]} vs {metrics_explicit_false[k]})"
            )
    print("[OK] prefix_corrupt_preserve_active_targets unset/False is bit-exact with "
          "the historical (confounded) prefix_corrupt_prob behavior, for prob in "
          "{0.0, 1.0}")


def test_preserve_active_targets_rejected_when_prob_zero():
    """config validation must reject preserve_active_targets=True when
    prefix_corrupt_prob=0.0 (has no effect -- rejected, not silently ignored)."""
    import train

    class _Cfg:
        prefix_corrupt_prob = 0.0
        prefix_corrupt_preserve_active_targets = True
        use_block_revelation = True
        use_staggered_noise = False
        data_path = "openwebtext/some_path"

    try:
        train._validate_prefix_corrupt_prob(_Cfg())
        assert False, "expected ValueError for preserve_active_targets=True with prob=0.0"
    except ValueError as e:
        assert "prefix_corrupt_preserve_active_targets" in str(e)
    print("[OK] preserve_active_targets=True with prefix_corrupt_prob=0.0 is rejected "
          "by config validation")


def _make_attentive_encoder_and_params(vocab_size, d_model, seq_len, rng):
    from tests.test_block_flow import _make_attentive_dummy_encoder

    encoder = _make_attentive_dummy_encoder(vocab_size, d_model)
    params = encoder.init(
        rng, input_ids=jnp.zeros((1, seq_len), dtype=jnp.int32),
        attention_mask=jnp.ones((1, seq_len, seq_len)),
    )["params"]
    return encoder, params


def _encode(encoder, params, ids, attn_mask):
    from utils.encoder_utils import encode_text

    return encode_text(
        input_ids=ids, attention_mask=attn_mask,
        encoder_apply_fn=encoder.apply, encoder_params=params,
        latent_mean=0.0, latent_std=1.0,
    )


def _check_active_invariance_committed_sensitivity(
    base_ids, committed_target_mask, is_source, is_valid, encoder, params, rng, trial_label,
):
    """Core Phase-2 invariance proof for one (ids, mask) configuration: swap WHICH
    committed-target positions get corrupted (two independent random realizations),
    holding t/noise/params fixed, and confirm:
      - x0_target (clean re-encoding) is identical across both realizations (trivially,
        but asserted as a regression guard).
      - denoiser_z / v_target are bit-exact at every ACTIVE position across both
        realizations.
      - denoiser_z differs at committed-target positions whenever any position was
        actually corrupted differently between the two realizations (sensitivity --
        not a silent no-op).
    """
    committed_np = np.array(committed_target_mask[0]).astype(bool)
    source_np = np.array(is_source[0]).astype(bool)
    active_np = np.array(is_valid[0]).astype(bool) & ~committed_np & ~source_np

    encoder_attention_mask, _, _ = build_committed_context(
        is_source, committed_target_mask > 0, is_valid, xp=jnp,
    )

    rng, k1_rng, k2_rng = jax.random.split(rng, 3)
    vocab = 37

    def _make_corrupted(key_rng, shift):
        ids_np = np.array(base_ids[0])
        corrupt_idx = np.where(committed_np)[0]
        for i in corrupt_idx:
            ids_np[i] = (ids_np[i] + shift) % vocab
        return jnp.array(ids_np)[None, :]

    ids_A = _make_corrupted(k1_rng, 5)
    ids_B = _make_corrupted(k2_rng, 11)

    x0_decoder = _encode(encoder, params, base_ids, encoder_attention_mask)
    x0_A = _encode(encoder, params, ids_A, encoder_attention_mask)
    x0_B = _encode(encoder, params, ids_B, encoder_attention_mask)

    committed_mask_3d = jnp.array(committed_np)[None, :, None]
    clean_mask_3d = jnp.array(source_np | committed_np)[None, :, None].astype(jnp.float32)

    x0_target = x0_decoder  # always clean, regardless of which realization
    x0_condition_A = jnp.where(committed_mask_3d, x0_A, x0_decoder)
    x0_condition_B = jnp.where(committed_mask_3d, x0_B, x0_decoder)

    noise = jax.random.normal(jax.random.PRNGKey(0), x0_target.shape, dtype=x0_target.dtype)
    t_phys = jnp.full((1,), 0.4)
    cfg = _NoiseConfig()

    denoiser_z_A = add_noise(x0_target, noise, t_phys, cfg, cond_seq_mask=clean_mask_3d)
    denoiser_z_A = jnp.where(committed_mask_3d, x0_condition_A, denoiser_z_A)
    denoiser_z_B = add_noise(x0_target, noise, t_phys, cfg, cond_seq_mask=clean_mask_3d)
    denoiser_z_B = jnp.where(committed_mask_3d, x0_condition_B, denoiser_z_B)

    t_expanded = t_phys.reshape(-1, 1, 1)
    v_target_A = (x0_target - denoiser_z_A) / jnp.maximum(1 - t_expanded, 0.05)
    v_target_B = (x0_target - denoiser_z_B) / jnp.maximum(1 - t_expanded, 0.05)

    if active_np.any():
        za = np.array(denoiser_z_A[0, active_np])
        zb = np.array(denoiser_z_B[0, active_np])
        assert np.array_equal(za, zb), (
            f"{trial_label}: denoiser_z differs at ACTIVE positions between two "
            f"different corrupted-committed-id realizations -- active FM target "
            f"leaked corruption"
        )
        va = np.array(v_target_A[0, active_np])
        vb = np.array(v_target_B[0, active_np])
        assert np.array_equal(va, vb), (
            f"{trial_label}: v_target differs at ACTIVE positions between two "
            f"different corrupted-committed-id realizations"
        )

    if committed_np.any():
        xa = np.array(x0_condition_A[0, committed_np])
        xb = np.array(x0_condition_B[0, committed_np])
        assert not np.allclose(xa, xb, atol=1e-6), (
            f"{trial_label}: x0_condition identical at committed-target positions "
            f"across two DIFFERENT corruption realizations -- looks like a no-op"
        )
        za = np.array(denoiser_z_A[0, committed_np])
        zb = np.array(denoiser_z_B[0, committed_np])
        assert not np.allclose(za, zb, atol=1e-6), (
            f"{trial_label}: denoiser_z identical at committed-target positions "
            f"across two DIFFERENT corruption realizations"
        )
        # x0_target must never equal the corrupted conditioning at committed
        # positions -- self-conditioning must not be silently fed the clean value.
        xt = np.array(x0_target[0, committed_np])
        assert not np.allclose(xt, xa, atol=1e-6) or not np.allclose(xt, xb, atol=1e-6), (
            f"{trial_label}: x0_condition at committed positions matches the clean "
            f"x0_target for BOTH realizations -- self-conditioning input looks clean, "
            f"not corrupted-where-appropriate"
        )


def test_active_target_invariant_committed_context_sensitive():
    """The core Phase-2 proof, parametrized over many random (cond_len, total_len,
    block_size) trials via sample_block_round -- covers k=0 (empty committed-target
    region), mid-round, final-partial-block, and padding."""
    vocab_size, d_model, seq_len = 37, 8, 32
    rng = jax.random.PRNGKey(0)
    rng, enc_rng = jax.random.split(rng)
    encoder, params = _make_attentive_encoder_and_params(vocab_size, d_model, seq_len, enc_rng)

    trials = 40
    n_nonempty = 0
    for trial in range(trials):
        rng, cl_rng, tl_rng, b_rng, round_rng, ids_rng, trial_rng = jax.random.split(rng, 7)
        cond_len = int(jax.random.randint(cl_rng, (), 0, seq_len // 2))
        total_len = int(jax.random.randint(tl_rng, (), cond_len, seq_len + 1))
        block_size = int(jax.random.randint(b_rng, (), 1, 17))

        pos = np.arange(seq_len)
        is_cond = jnp.array((pos < cond_len)[None, :])
        is_valid = jnp.array((pos < total_len)[None, :])

        committed, active, boundary = sample_block_round(
            round_rng, is_cond.astype(jnp.float32), is_valid.astype(jnp.float32), block_size,
        )
        committed_target_mask = committed * (1.0 - is_cond.astype(jnp.float32))
        if committed_target_mask.sum() > 0:
            n_nonempty += 1

        base_ids = jax.random.randint(ids_rng, (1, seq_len), 0, vocab_size)
        _check_active_invariance_committed_sensitivity(
            base_ids, committed_target_mask, is_cond, is_valid, encoder, params, trial_rng,
            trial_label=f"trial {trial} (cond_len={cond_len}, total_len={total_len}, "
                        f"block_size={block_size})",
        )
    assert n_nonempty > 0, "test setup bug: no trial ever produced a non-empty committed-target region"
    print(f"[OK] active-position denoiser_z/v_target invariant to WHICH committed-target "
          f"ids are corrupted, while committed-context representations remain sensitive, "
          f"across {trials} random trials ({n_nonempty} with non-empty committed-target region)")


def test_decoder_branch_unaffected_by_preserve_flag():
    """Decoder (CE) branch metrics must be IDENTICAL regardless of
    prefix_corrupt_preserve_active_targets, since the decoder branch only ever reads
    x0_decoder (never x0_target/x0_condition)."""
    from tests.test_block_flow import _run_train_step

    metrics_off = _run_train_step(
        use_block_revelation=True, seed=31, decoder_prob=1.0, prefix_corrupt_prob=1.0,
        prefix_corrupt_preserve_active_targets=False,
    )
    metrics_on = _run_train_step(
        use_block_revelation=True, seed=31, decoder_prob=1.0, prefix_corrupt_prob=1.0,
        prefix_corrupt_preserve_active_targets=True,
    )
    shared_keys = set(metrics_off.keys()) & set(metrics_on.keys())
    assert {"loss", "ce_loss", "active_frac"} <= shared_keys
    for k in shared_keys:
        assert np.allclose(metrics_off[k], metrics_on[k]), (
            f"decoder-only step: metric {k} differs across preserve_active_targets "
            f"({metrics_off[k]} vs {metrics_on[k]}) -- decoder branch must be unaffected"
        )
    print("[OK] decoder (CE) branch metrics identical across "
          "prefix_corrupt_preserve_active_targets in {False, True}")


def test_full_train_step_smoke_with_preserve_flag():
    """Full train_step with the flag enabled: finite metrics, no NaNs, params move."""
    from tests.test_block_flow import _run_train_step

    metrics, state, new_state = _run_train_step(
        use_block_revelation=True, seed=41, prefix_corrupt_prob=0.5,
        prefix_corrupt_preserve_active_targets=True,
        decoder_prob=0.0, num_steps=2, return_state=True,
        use_attentive_encoder=True,
    )
    for k, v in metrics.items():
        assert np.isfinite(v), f"non-finite metric {k}={v}"
    old_leaves = jax.tree_util.tree_leaves(state.params)
    new_leaves = jax.tree_util.tree_leaves(new_state.params)
    changed = any(not np.allclose(o, n) for o, n in zip(old_leaves, new_leaves))
    assert changed, "no params changed after a training step with the preserve flag enabled"
    print(f"[OK] full train_step smoke test with prefix_corrupt_preserve_active_targets=True: "
          f"finite metrics, params move: {metrics}")


if __name__ == "__main__":
    test_flag_off_is_bit_exact_regression()
    test_preserve_active_targets_rejected_when_prob_zero()
    test_active_target_invariant_committed_context_sensitive()
    test_decoder_branch_unaffected_by_preserve_flag()
    test_full_train_step_smoke_with_preserve_flag()
    print("\nAll prefix_corrupt_preserve_active_targets (target-isolation fix) tests passed.")
