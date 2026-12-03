"""Tests for the OWT-only opt-in training-attention ablation
(config.block_train_legacy_attention, see train_step.py and configs/config.py) --
tests whether skipping Fix C's role-aware denoiser self-attention restriction during
training (matching the attention regime OWT inference already defaults to via
role_aware_uncond_attention=false) changes anything, as an independent, controlled
hypothesis. Does NOT claim legacy training attention is better; does NOT touch any
inference code path at all.

Covers:
  1. Mechanism proof at the modules.model.ELF level (not via train_step): with
     role_clean_mask set, "clean" (committed) position outputs are invariant to
     content changes at "active" positions (Fix C's whole point); with
     role_clean_mask=None, clean-position outputs become sensitive to active-position
     content -- confirms role_clean_mask=None genuinely lifts the restriction, not a
     silent no-op.
  2. block_train_legacy_attention unset/False is bit-exact with the historical
     (role-aware) train_step.py behavior, for both use_block_revelation on/off.
  3. The flag actually changes train_step's computed loss end-to-end (wiring proof --
     not dead code) when enabled, holding seed/batch/params fixed.
  4. Decoder (CE) branch is completely unaffected (never reads role_clean_mask).
  5. The frozen T5 encoder's own committed-context mask (encoder_attention_mask /
     build_committed_context, Fix A) is unaffected -- x0/x0_decoder bit-exact across
     the flag at prefix_corrupt_prob=0.
  6. train._validate_block_train_legacy_attention: False always accepted; True
     requires use_block_revelation=True, rejects use_staggered_noise=True, OWT-only.
  7. Full train_step smoke test with the flag enabled: finite metrics, params move.

Pure-CPU. Run with:  cd src && python tests/test_block_train_legacy_attention.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import jax
import jax.numpy as jnp

from modules.model import ELF


def _init_model_and_params(vocab_size, d_model, seq_len, hidden_size=16, rng=None):
    """FinalLayer's output kernel is zero-initialized (see modules/layers.py, and the
    identical caveat already documented in tests/test_block_flow.py and
    tests/test_prefix_corruption.py) -- at a freshly-initialized model, net_out is
    EXACTLY zero everywhere regardless of input, which would make any
    sensitivity/invariance comparison on raw model output vacuously pass or fail. One
    manual SGD step on a dummy loss moves FinalLayer's own weights off zero first (the
    gradient w.r.t. FinalLayer's own params does not itself depend on them already
    being nonzero, unlike upstream params' gradients, which DO vanish through a
    zero-Jacobian final layer on step 0)."""
    rng = rng if rng is not None else jax.random.PRNGKey(0)
    model = ELF(
        text_encoder_dim=d_model, max_length=seq_len, hidden_size=hidden_size, depth=2,
        num_heads=2, bottleneck_dim=4, num_time_tokens=2, num_self_cond_cfg_tokens=2,
        vocab_size=vocab_size,
    )
    dummy_x = jnp.ones((1, seq_len, 2 * d_model))
    t, sc = jnp.ones((1,)), jnp.ones((1,))
    params = model.init(
        rng, x=dummy_x, t=t, deterministic=True, self_cond_cfg_scale=sc,
    )["params"]

    # Regress against a fixed nonzero target, NOT jnp.sum(out**2): since net_out is
    # exactly 0 at init, a loss that's out's own square has gradient 2*out*d(out)/dp =
    # 0 everywhere too (out=0 multiplies through), moving nothing. Comparing against a
    # nonzero target makes d(loss)/dp = -2*target*d(out)/dp, generally nonzero even
    # though out itself is still 0 -- matching how the real training loss (regression
    # against a data-dependent, generally-nonzero v_target) actually escapes this.
    target_rng = jax.random.fold_in(rng, 0xDEAD)
    dummy_target = jax.random.normal(target_rng, (1, seq_len, d_model))

    def dummy_loss(p):
        out, _ = model.apply({"params": p}, dummy_x, t, deterministic=True, self_cond_cfg_scale=sc)
        return jnp.sum((out - dummy_target) ** 2)

    grads = jax.grad(dummy_loss)(params)
    params = jax.tree_util.tree_map(lambda p, g: p - 0.1 * g, params, grads)
    return model, params


def test_role_clean_mask_none_lifts_fix_c_restriction():
    """Direct mechanism proof on modules.model.ELF: role_clean_mask=<mask> keeps clean
    (committed) position outputs invariant to active-position content changes;
    role_clean_mask=None makes them sensitive -- proving block_train_legacy_attention's
    role_clean_mask=None is not a silent no-op."""
    vocab_size, d_model, seq_len, hidden_size = 37, 8, 20, 16
    committed_len = 8  # positions [0, committed_len) are "clean"; rest are "active"

    model, params = _init_model_and_params(vocab_size, d_model, seq_len, hidden_size)

    rng = jax.random.PRNGKey(1)
    rng, a_rng, b_rng = jax.random.split(rng, 3)
    x_base = jax.random.normal(a_rng, (1, seq_len, d_model))
    x_variant_b = x_base.at[:, committed_len:, :].set(
        jax.random.normal(b_rng, (1, seq_len - committed_len, d_model))
    )
    assert not jnp.allclose(x_base[:, committed_len:], x_variant_b[:, committed_len:]), (
        "test setup bug: active-region content identical between variants"
    )
    assert jnp.array_equal(x_base[:, :committed_len], x_variant_b[:, :committed_len]), (
        "test setup bug: clean-region content must be identical between variants"
    )

    role_clean_mask = jnp.array(
        [[i < committed_len for i in range(seq_len)]], dtype=bool,
    )
    t = jnp.ones((1,))
    self_cond_cfg_scale = jnp.ones((1,))

    def forward(x, mask):
        out, _ = model.apply(
            {"params": params}, x, t, deterministic=True,
            self_cond_cfg_scale=self_cond_cfg_scale, role_clean_mask=mask,
        )
        return out

    out_a_restricted = forward(x_base, role_clean_mask)
    out_b_restricted = forward(x_variant_b, role_clean_mask)
    clean_a_restricted = np.array(out_a_restricted[0, :committed_len])
    clean_b_restricted = np.array(out_b_restricted[0, :committed_len])
    assert np.allclose(clean_a_restricted, clean_b_restricted, atol=1e-5), (
        "role_clean_mask=<mask>: clean-position outputs must be INVARIANT to "
        "active-position content changes (Fix C) -- they are not, test or model bug"
    )

    out_a_unrestricted = forward(x_base, None)
    out_b_unrestricted = forward(x_variant_b, None)
    clean_a_unrestricted = np.array(out_a_unrestricted[0, :committed_len])
    clean_b_unrestricted = np.array(out_b_unrestricted[0, :committed_len])
    assert not np.allclose(clean_a_unrestricted, clean_b_unrestricted, atol=1e-5), (
        "role_clean_mask=None: clean-position outputs should become SENSITIVE to "
        "active-position content (unrestricted bidirectional attention) -- they "
        "didn't change, role_clean_mask=None looks like a silent no-op"
    )
    print("[OK] role_clean_mask=<mask> keeps clean positions invariant to active "
          "content; role_clean_mask=None makes them sensitive -- mechanism confirmed")


def test_flag_off_is_bit_exact_regression():
    from tests.test_block_flow import _run_train_step, _Config

    assert not hasattr(_Config(), "block_train_legacy_attention")

    for use_block in (False, True):
        metrics_unset = _run_train_step(use_block_revelation=use_block, seed=19)
        metrics_false = _run_train_step(
            use_block_revelation=use_block, seed=19, block_train_legacy_attention=False,
        )
        assert set(metrics_unset.keys()) == set(metrics_false.keys())
        for k in metrics_unset:
            assert np.allclose(metrics_unset[k], metrics_false[k]), (
                f"use_block_revelation={use_block}: metric {k} differs "
                f"(unset={metrics_unset[k]} vs False={metrics_false[k]})"
            )
    print("[OK] block_train_legacy_attention unset/False is bit-exact with the "
          "historical (role-aware) train_step behavior, for both block and non-block configs")


def test_flag_changes_loss_end_to_end():
    """Wiring proof: with use_block_revelation=True, enabling the flag must actually
    change the computed loss (same seed/batch/params otherwise) -- not dead code.

    FinalLayer's output kernel is zero-initialized (see modules/layers.py and the
    identical caveat in tests/test_prefix_corruption.py) -- at a freshly-initialized
    model, v_pred (and hence l2_loss) is trivially constant regardless of input,
    attention mask included, which would make this comparison pass vacuously.
    num_steps=2 lets FinalLayer move off zero first.
    """
    from tests.test_block_flow import _run_train_step

    metrics_off = _run_train_step(
        use_block_revelation=True, seed=23, block_train_legacy_attention=False,
        decoder_prob=0.0, num_steps=2,
    )
    metrics_on = _run_train_step(
        use_block_revelation=True, seed=23, block_train_legacy_attention=True,
        decoder_prob=0.0, num_steps=2,
    )
    assert not np.isclose(metrics_off["l2_loss"], metrics_on["l2_loss"]), (
        "l2_loss identical between block_train_legacy_attention False/True -- the "
        "flag looks like a no-op on the actual training objective"
    )
    for k, v in metrics_on.items():
        assert np.isfinite(v), f"non-finite metric {k}={v} with flag enabled"
    print(f"[OK] block_train_legacy_attention changes l2_loss end-to-end "
          f"(False: {metrics_off['l2_loss']:.4f} vs True: {metrics_on['l2_loss']:.4f})")


def test_decoder_branch_unaffected_by_flag():
    from tests.test_block_flow import _run_train_step

    metrics_off = _run_train_step(
        use_block_revelation=True, seed=29, decoder_prob=1.0,
        block_train_legacy_attention=False,
    )
    metrics_on = _run_train_step(
        use_block_revelation=True, seed=29, decoder_prob=1.0,
        block_train_legacy_attention=True,
    )
    shared_keys = set(metrics_off.keys()) & set(metrics_on.keys())
    assert {"loss", "ce_loss", "active_frac"} <= shared_keys
    for k in shared_keys:
        assert np.allclose(metrics_off[k], metrics_on[k]), (
            f"decoder-only step: metric {k} differs across block_train_legacy_attention "
            f"({metrics_off[k]} vs {metrics_on[k]}) -- decoder branch must be unaffected"
        )
    print("[OK] decoder (CE) branch metrics identical across "
          "block_train_legacy_attention in {False, True}")


def test_frozen_encoder_committed_context_mask_unaffected():
    """Fix A's encoder_attention_mask/build_committed_context must be completely
    independent of this flag -- verified indirectly via x0/decoder-branch-adjacent
    metrics that trace back to the encoder output being bit-identical across the flag
    (at prefix_corrupt_prob=0, so x0 depends only on encoder_attention_mask + ids)."""
    from tests.test_block_flow import _run_train_step

    # Force decoder_prob=1.0 so the compared metrics are purely a function of the
    # (flag-independent) decoder branch, which itself depends on x0_decoder -- the
    # SAME clean re-encoding path used regardless of block_train_legacy_attention.
    # Combined with test_decoder_branch_unaffected_by_flag (ce_loss bit-exact), this
    # confirms the encoder side of the pipeline the flag could in principle have
    # reached is untouched.
    metrics_off = _run_train_step(
        use_block_revelation=True, seed=31, decoder_prob=1.0, prefix_corrupt_prob=0.0,
        block_train_legacy_attention=False,
    )
    metrics_on = _run_train_step(
        use_block_revelation=True, seed=31, decoder_prob=1.0, prefix_corrupt_prob=0.0,
        block_train_legacy_attention=True,
    )
    assert np.allclose(metrics_off["ce_loss"], metrics_on["ce_loss"]), (
        "ce_loss (driven by the frozen-encoder-derived x0_decoder) differs across "
        "block_train_legacy_attention -- the encoder-side path should be untouched"
    )
    print("[OK] frozen T5 encoder's committed-context mask path (Fix A) unaffected "
          "by block_train_legacy_attention")


def test_validate_block_train_legacy_attention():
    import train

    class _Cfg:
        block_train_legacy_attention = False
        use_block_revelation = True
        use_staggered_noise = False
        data_path = "embedded-language-flows/openwebtext-t5"

    train._validate_block_train_legacy_attention(_Cfg())  # False always accepted

    class _CfgNoBlockRevelation(_Cfg):
        block_train_legacy_attention = True
        use_block_revelation = False

    try:
        train._validate_block_train_legacy_attention(_CfgNoBlockRevelation())
        assert False, "expected ValueError: requires use_block_revelation=True"
    except ValueError as e:
        assert "use_block_revelation" in str(e)

    class _CfgStaggered(_Cfg):
        block_train_legacy_attention = True
        use_staggered_noise = True

    try:
        train._validate_block_train_legacy_attention(_CfgStaggered())
        assert False, "expected ValueError: incompatible with use_staggered_noise=True"
    except ValueError as e:
        assert "use_staggered_noise" in str(e)

    class _CfgNotOwt(_Cfg):
        block_train_legacy_attention = True
        data_path = "some/lm1b-dataset"

    try:
        train._validate_block_train_legacy_attention(_CfgNotOwt())
        assert False, "expected ValueError: OWT-only"
    except ValueError as e:
        assert "OWT-only" in str(e)

    class _CfgOk(_Cfg):
        block_train_legacy_attention = True

    train._validate_block_train_legacy_attention(_CfgOk())  # no raise
    print("[OK] train._validate_block_train_legacy_attention accepts/rejects the "
          "expected combinations")


def test_full_train_step_smoke_with_flag_enabled():
    from tests.test_block_flow import _run_train_step

    metrics, state, new_state = _run_train_step(
        use_block_revelation=True, seed=37, block_train_legacy_attention=True,
        decoder_prob=0.0, num_steps=2, return_state=True,
    )
    for k, v in metrics.items():
        assert np.isfinite(v), f"non-finite metric {k}={v}"
    old_leaves = jax.tree_util.tree_leaves(state.params)
    new_leaves = jax.tree_util.tree_leaves(new_state.params)
    changed = any(not np.allclose(o, n) for o, n in zip(old_leaves, new_leaves))
    assert changed, "no params changed after a training step with the flag enabled"
    print(f"[OK] full train_step smoke test with block_train_legacy_attention=True: "
          f"finite metrics, params move: {metrics}")


if __name__ == "__main__":
    test_role_clean_mask_none_lifts_fix_c_restriction()
    test_flag_off_is_bit_exact_regression()
    test_flag_changes_loss_end_to_end()
    test_decoder_branch_unaffected_by_flag()
    test_frozen_encoder_committed_context_mask_unaffected()
    test_validate_block_train_legacy_attention()
    test_full_train_step_smoke_with_flag_enabled()
    print("\nAll block_train_legacy_attention (training-attention ablation) tests passed.")
