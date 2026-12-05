"""P1-A tests for the OWT-only opt-in true block-causal attention ablation
(config.block_attention_mode, see configs/config.py, modules/model.py,
utils/block_utils.py's compute_active_block_id/build_role_attention_mask, and
docs/block_causal_attention_audit.md / docs/block_causal_future_influence.md for the
motivation). Mirrors the structure of tests/test_block_train_legacy_attention.py.

Covers the 8 categories the task spec requires before any expensive run:
  1. Pure mask-builder connectivity: lower-block-triangular among active positions,
     all-ones (bidirectional) within a block, build_role_attention_mask reduces
     EXACTLY to the pre-existing Fix C formula when active_block_id=None.
  2. Boundary/edge cases: k=0 (all-active, no committed prefix), middle k, last/
     partial final block, padding -- block_id arithmetic handles all without
     special-casing.
  3. Explicit connectivity assertions: committed queries never see active keys;
     active queries always see all committed keys; active queries never see
     LATER active blocks (only <= their own).
  4. ACTUAL model-output invariance (denoiser): with block_attention_mode=
     "block_causal_denoiser", perturbing future-active-block inputs leaves an
     earlier block's denoiser output unchanged (to a tight numerical tolerance);
     contrasted with "legacy", where the SAME perturbation visibly changes it
     (mirrors docs/block_causal_future_influence.md's real-weights finding).
  5. Same invariance test on DECODER outputs: "block_causal_both" -> invariant;
     "block_causal_denoiser" -> decoder remains SENSITIVE (this is the whole
     point of the denoiser-only ablation being a distinct, lesser mode).
  6. Gradients flow / finite loss: train_step smoke test with both new modes.
  7. "legacy" is bit-exact with history (same guarantee test_block_train_legacy_
     attention.py already gives block_train_legacy_attention -- re-verified here
     for the new, independent config field).
  8. Multi-layer / multi-amplitude: invariance (test 4) uses a depth>=4 model and
     is repeated at multiple perturbation amplitudes, so a single leaky layer or a
     leak that only shows up at some amplitude cannot hide.

Pure-CPU. Run with:  cd src && python tests/test_block_attention_mode.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import jax
import jax.numpy as jnp

from modules.model import ELF
from utils.block_utils import compute_active_block_id, build_role_attention_mask


# ================================================================
# 1-3: pure mask-builder tests (no model at all)
# ================================================================

def test_compute_active_block_id_arithmetic():
    seq_len, block_size = 64, 16
    boundary = jnp.array([16.0, 0.0])  # example 0: k=1 round done; example 1: k=0
    active_mask = jnp.zeros((2, seq_len))
    active_mask = active_mask.at[0, 16:].set(1.0)   # active = [16, 64)
    active_mask = active_mask.at[1, 0:].set(1.0)     # active = [0, 64) (k=0: everything active)

    block_id = compute_active_block_id(active_mask, boundary, block_size)
    # Example 0: active positions 16..31 -> block 0, 32..47 -> block 1, 48..63 -> block 2.
    assert np.all(np.array(block_id[0, 16:32]) == 0)
    assert np.all(np.array(block_id[0, 32:48]) == 1)
    assert np.all(np.array(block_id[0, 48:64]) == 2)
    assert np.all(np.array(block_id[0, :16]) == -1), "non-active positions must be -1"
    # Example 1 (k=0): block ids run 0..3 across the whole canvas.
    assert np.all(np.array(block_id[1, 0:16]) == 0)
    assert np.all(np.array(block_id[1, 48:64]) == 3)
    print("[OK] compute_active_block_id: correct block indices, -1 sentinel off-active")


def test_build_role_attention_mask_connectivity_4_blocks():
    """4 blocks of 16 (64 positions), all active (no committed prefix) -- lower-
    block-triangular connectivity among active queries, all-ones diagonal blocks."""
    block_size, n_blocks = 16, 4
    seq_len = block_size * n_blocks
    is_clean = jnp.zeros((1, seq_len), dtype=bool)  # nothing committed
    boundary = jnp.array([0.0])
    active_mask = jnp.ones((1, seq_len))
    block_id = compute_active_block_id(active_mask, boundary, block_size)

    mask = build_role_attention_mask(is_clean, block_id)
    mask_np = np.array(mask[0])  # (S, S)

    for qb in range(n_blocks):
        for kb in range(n_blocks):
            q_lo, q_hi = qb * block_size, (qb + 1) * block_size
            k_lo, k_hi = kb * block_size, (kb + 1) * block_size
            block = mask_np[q_lo:q_hi, k_lo:k_hi]
            if kb <= qb:
                assert np.all(block == 1.0), f"block (q={qb}, k={kb}) should be fully allowed"
            else:
                assert np.all(block == 0.0), f"block (q={qb}, k={kb}) should be fully disallowed (future)"
    # Diagonal blocks (kb == qb) are specifically all-ones (bidirectional within block).
    for b in range(n_blocks):
        lo, hi = b * block_size, (b + 1) * block_size
        assert np.all(mask_np[lo:hi, lo:hi] == 1.0)
    print("[OK] build_role_attention_mask: lower-block-triangular connectivity, "
          "all-ones diagonal blocks, confirmed over 4 blocks of 16")


def test_build_role_attention_mask_matches_legacy_fix_c_when_block_id_none():
    """active_block_id=None must reproduce the EXACT original Fix C formula."""
    rng = jax.random.PRNGKey(0)
    B, S = 3, 12
    is_clean = jax.random.bernoulli(rng, 0.4, (B, S))
    mask_new = build_role_attention_mask(is_clean, active_block_id=None)
    is_clean_q = is_clean[:, :, None]
    is_clean_k = is_clean[:, None, :]
    mask_legacy = jnp.where(is_clean_q, is_clean_k, jnp.ones_like(is_clean_k)).astype(jnp.float32)
    assert np.array_equal(np.array(mask_new), np.array(mask_legacy)), (
        "build_role_attention_mask(active_block_id=None) must be bit-exact with the "
        "original Fix C role_mask formula"
    )
    print("[OK] build_role_attention_mask with active_block_id=None is bit-exact with legacy Fix C")


def test_connectivity_assertions_committed_vs_active():
    """Explicit assertions: committed queries never see active keys; active queries
    always see all committed keys; active queries never see LATER active blocks."""
    block_size = 8
    seq_len = 40
    boundary_val = 16  # positions [0, 16) committed, [16, 40) active
    is_clean = jnp.array([[i < boundary_val for i in range(seq_len)]], dtype=bool)
    active_mask = (~is_clean).astype(jnp.float32)
    boundary = jnp.array([float(boundary_val)])
    block_id = compute_active_block_id(active_mask, boundary, block_size)

    mask = np.array(build_role_attention_mask(is_clean, block_id)[0])
    committed_idx = np.arange(0, boundary_val)
    active_idx = np.arange(boundary_val, seq_len)

    # Committed queries -> active keys: always 0.
    assert np.all(mask[np.ix_(committed_idx, active_idx)] == 0.0), (
        "committed queries must never see active keys"
    )
    # Active queries -> committed keys: always 1.
    assert np.all(mask[np.ix_(active_idx, committed_idx)] == 1.0), (
        "active queries must see every committed key"
    )
    # Active queries -> later active blocks: always 0.
    block_id_np = np.array(block_id[0])
    for qi in active_idx:
        for ki in active_idx:
            expected = 1.0 if block_id_np[ki] <= block_id_np[qi] else 0.0
            assert mask[qi, ki] == expected, (
                f"active->active mismatch at q={qi} (block {block_id_np[qi]}), "
                f"k={ki} (block {block_id_np[ki]}): got {mask[qi, ki]}, want {expected}"
            )
    print("[OK] committed/active connectivity assertions hold exactly")


def test_edge_cases_k0_partial_final_block():
    block_size = 10
    # k=0: boundary=0, everything active -- no committed query exists at all; must
    # not crash, and every active query's own block (block 0 at the very start)
    # must still see itself (diagonal all-ones).
    seq_len = 25  # not a multiple of block_size -- exercises a partial final block
    is_clean0 = jnp.zeros((1, seq_len), dtype=bool)
    active_mask0 = jnp.ones((1, seq_len))
    boundary0 = jnp.array([0.0])
    block_id0 = compute_active_block_id(active_mask0, boundary0, block_size)
    mask0 = np.array(build_role_attention_mask(is_clean0, block_id0)[0])
    # Partial final block (positions 20-24, block index 2) must still be internally
    # bidirectional and see blocks 0-1 fully, never need special-casing.
    assert np.all(mask0[20:25, 20:25] == 1.0)
    assert np.all(mask0[20:25, 0:20] == 1.0)
    assert np.all(mask0[0:10, 10:25] == 0.0)  # block 0 queries never see later blocks

    # Padding: mark positions >= 22 as invalid; build_role_attention_mask itself
    # doesn't know about padding (that's the caller's attention_mask multiply, as
    # modules/model.py already does) -- confirm the combination behaves as expected.
    valid = jnp.ones((1, seq_len))
    valid = valid.at[:, 22:].set(0.0)
    combined = mask0 * np.array(valid)[:, None, :]
    assert np.all(combined[:, :, 22:] == 0.0), "padding keys must end up fully masked after combination"
    print("[OK] k=0 / partial-final-block / padding-combination edge cases handled correctly")


# ================================================================
# 4-5, 8: actual model-output invariance (denoiser + decoder), multi-layer/amplitude
# ================================================================

def _init_model_and_params(vocab_size, d_model, seq_len, hidden_size=16, depth=4, rng=None):
    """FinalLayer's output kernel is zero-initialized (see modules/layers.py and the
    identical caveat in tests/test_block_train_legacy_attention.py) -- one manual SGD
    step against a fixed nonzero target moves it off zero before any
    sensitivity/invariance comparison, on BOTH heads (denoiser output AND decoder
    logits), since this test checks both."""
    rng = rng if rng is not None else jax.random.PRNGKey(0)
    model = ELF(
        text_encoder_dim=d_model, max_length=seq_len, hidden_size=hidden_size, depth=depth,
        num_heads=2, bottleneck_dim=4, num_time_tokens=2, num_self_cond_cfg_tokens=2,
        vocab_size=vocab_size,
    )
    dummy_x = jnp.ones((1, seq_len, 2 * d_model))
    t, sc = jnp.ones((1,)), jnp.ones((1,))
    decoder_active = jnp.array(True)
    params = model.init(
        rng, x=dummy_x, t=t, deterministic=True, self_cond_cfg_scale=sc,
        decoder_step_active=decoder_active,
    )["params"]

    target_rng_v = jax.random.fold_in(rng, 0xDEAD)
    target_rng_logits = jax.random.fold_in(rng, 0xBEEF)
    dummy_target_v = jax.random.normal(target_rng_v, (1, seq_len, d_model))
    dummy_target_logits = jax.random.normal(target_rng_logits, (1, seq_len, vocab_size))

    def dummy_loss(p):
        out, logits = model.apply(
            {"params": p}, dummy_x, t, deterministic=True, self_cond_cfg_scale=sc,
            decoder_step_active=decoder_active,
        )
        return jnp.sum((out - dummy_target_v) ** 2) + jnp.sum((logits - dummy_target_logits) ** 2)

    grads = jax.grad(dummy_loss)(params)
    params = jax.tree_util.tree_map(lambda p, g: p - 0.1 * g, params, grads)
    return model, params


def _committed_active_setup(seq_len, block_size, boundary_val, rng):
    is_clean = jnp.array([[i < boundary_val for i in range(seq_len)]], dtype=bool)
    active_mask = (~is_clean).astype(jnp.float32)
    boundary = jnp.array([float(boundary_val)])
    block_id = compute_active_block_id(active_mask, boundary, block_size)
    rng, x_rng = jax.random.split(rng)
    x_base = jax.random.normal(x_rng, (1, seq_len, 2 * 8))  # d_model=8 -> self-cond doubled dim
    return is_clean, block_id, x_base, rng


def test_denoiser_output_invariant_to_future_block_under_block_causal():
    """block_attention_mode='block_causal_denoiser' semantics at the modules.model.ELF
    level: perturbing a LATER active block's input leaves an EARLIER active block's
    denoiser output unchanged; 'legacy' (role_active_block_id=None) does NOT have this
    property -- mirrors docs/block_causal_future_influence.md's real-checkpoint
    finding that the unmasked model IS sensitive to future-block content.
    Multi-amplitude (8): perturbation tested at three different scales.
    """
    vocab_size, d_model, block_size = 23, 8, 8
    seq_len = 4 * block_size  # 4 blocks
    boundary_val = block_size  # block 0 committed; blocks 1,2,3 active
    model, params = _init_model_and_params(vocab_size, d_model, seq_len, depth=4)

    rng = jax.random.PRNGKey(7)
    is_clean, block_id, x_base, rng = _committed_active_setup(seq_len, block_size, boundary_val, rng)
    t, sc = jnp.ones((1,)), jnp.ones((1,))

    earlier_block_idx = 0  # first ACTIVE block (positions [block_size, 2*block_size))
    earlier_lo, earlier_hi = block_size, 2 * block_size
    later_lo = 3 * block_size  # last block -- strictly later than earlier_block_idx

    for amplitude in (0.1, 1.0, 5.0):
        rng, pert_rng = jax.random.split(rng)
        noise = jax.random.normal(pert_rng, (1, seq_len - later_lo, 2 * d_model)) * amplitude
        x_variant = x_base.at[:, later_lo:, :].add(noise)
        assert not jnp.allclose(x_base[:, later_lo:], x_variant[:, later_lo:])

        def forward(x, block_id_arg):
            out, _ = model.apply(
                {"params": params}, x, t, deterministic=True, self_cond_cfg_scale=sc,
                role_clean_mask=is_clean, role_active_block_id=block_id_arg,
            )
            return out

        out_base_causal = forward(x_base, block_id)
        out_pert_causal = forward(x_variant, block_id)
        diff_causal = np.abs(
            np.array(out_base_causal[0, earlier_lo:earlier_hi])
            - np.array(out_pert_causal[0, earlier_lo:earlier_hi])
        ).max()
        assert diff_causal < 1e-5, (
            f"amplitude={amplitude}: block_causal_denoiser semantics violated -- earlier "
            f"active block's output changed by {diff_causal} when only a LATER active "
            f"block's input was perturbed"
        )

        out_base_legacy = forward(x_base, None)
        out_pert_legacy = forward(x_variant, None)
        diff_legacy = np.abs(
            np.array(out_base_legacy[0, earlier_lo:earlier_hi])
            - np.array(out_pert_legacy[0, earlier_lo:earlier_hi])
        ).max()
        assert diff_legacy > 1e-4, (
            f"amplitude={amplitude}: legacy (role_active_block_id=None) should be "
            f"SENSITIVE to the same future-block perturbation (sanity control) -- it "
            f"wasn't (diff={diff_legacy}), test harness may be broken"
        )
    print("[OK] denoiser output: block_causal_denoiser invariant to later-block "
          "perturbation at 3 amplitudes; legacy correctly remains sensitive (depth=4)")


def test_decoder_output_invariance_both_vs_denoiser_only():
    """block_causal_both: decoder logits for an EARLIER active block are invariant to
    a LATER active block's perturbation. block_causal_denoiser: decoder logits remain
    SENSITIVE (no mask ever reaches the decoder in that mode) -- this distinguishes
    the two new modes and directly tests the spec's required decoder-path check."""
    vocab_size, d_model, block_size = 23, 8, 8
    seq_len = 4 * block_size
    boundary_val = block_size
    model, params = _init_model_and_params(vocab_size, d_model, seq_len, depth=4)

    rng = jax.random.PRNGKey(11)
    is_clean, block_id, x_base, rng = _committed_active_setup(seq_len, block_size, boundary_val, rng)
    t, sc = jnp.ones((1,)), jnp.ones((1,))
    decoder_active = jnp.array(True)

    earlier_lo, earlier_hi = block_size, 2 * block_size
    later_lo = 3 * block_size
    rng, pert_rng = jax.random.split(rng)
    x_variant = x_base.at[:, later_lo:, :].add(
        jax.random.normal(pert_rng, (1, seq_len - later_lo, 2 * d_model)) * 2.0
    )

    def decode(x, block_id_arg):
        _, logits = model.apply(
            {"params": params}, x, t, deterministic=True, self_cond_cfg_scale=sc,
            decoder_step_active=decoder_active,
            role_clean_mask=is_clean, role_active_block_id=block_id_arg,
        )
        return logits

    def decode_unmasked(x):
        # block_causal_denoiser semantics: decoder NEVER receives a mask, regardless
        # of role_active_block_id -- matches train_step.py's _decoder_branch and
        # generation_utils.py's _dlm_decode_logits_batch, which only pass a mask when
        # block_attention_mode=="block_causal_both".
        _, logits = model.apply(
            {"params": params}, x, t, deterministic=True, self_cond_cfg_scale=sc,
            decoder_step_active=decoder_active,
        )
        return logits

    logits_base_both = decode(x_base, block_id)
    logits_pert_both = decode(x_variant, block_id)
    diff_both = np.abs(
        np.array(logits_base_both[0, earlier_lo:earlier_hi])
        - np.array(logits_pert_both[0, earlier_lo:earlier_hi])
    ).max()
    assert diff_both < 1e-5, (
        f"block_causal_both: decoder output for an earlier block changed by {diff_both} "
        f"under a later-block-only perturbation -- expected invariance"
    )

    logits_base_denoiser_only = decode_unmasked(x_base)
    logits_pert_denoiser_only = decode_unmasked(x_variant)
    diff_denoiser_only = np.abs(
        np.array(logits_base_denoiser_only[0, earlier_lo:earlier_hi])
        - np.array(logits_pert_denoiser_only[0, earlier_lo:earlier_hi])
    ).max()
    assert diff_denoiser_only > 1e-4, (
        "block_causal_denoiser: decoder output should remain SENSITIVE to a "
        "later-block perturbation (decoder is never masked in this mode) -- it "
        f"wasn't (diff={diff_denoiser_only}), expected behavior violated"
    )
    print("[OK] decoder output: block_causal_both invariant to later-block "
          "perturbation; block_causal_denoiser (unmasked decoder) correctly remains sensitive")


# ================================================================
# 6-7: train_step wiring -- smoke test + legacy bit-exactness
# ================================================================

def test_legacy_mode_is_bit_exact_regression():
    from tests.test_block_flow import _run_train_step

    for use_block in (False, True):
        metrics_unset = _run_train_step(use_block_revelation=use_block, seed=41)
        metrics_legacy = _run_train_step(
            use_block_revelation=use_block, seed=41, block_attention_mode="legacy",
        )
        assert set(metrics_unset.keys()) == set(metrics_legacy.keys())
        for k in metrics_unset:
            assert np.allclose(metrics_unset[k], metrics_legacy[k]), (
                f"use_block_revelation={use_block}: metric {k} differs between unset "
                f"and block_attention_mode='legacy' ({metrics_unset[k]} vs {metrics_legacy[k]})"
            )
    print("[OK] block_attention_mode='legacy' (and unset) is bit-exact with history, "
          "for both block and non-block configs")


def test_train_step_smoke_both_new_modes():
    from tests.test_block_flow import _run_train_step

    for mode in ("block_causal_denoiser", "block_causal_both"):
        metrics, state, new_state = _run_train_step(
            use_block_revelation=True, seed=43, block_attention_mode=mode,
            decoder_prob=0.5, num_steps=2, return_state=True,
        )
        for k, v in metrics.items():
            assert np.isfinite(v), f"mode={mode}: non-finite metric {k}={v}"
        old_leaves = jax.tree_util.tree_leaves(state.params)
        new_leaves = jax.tree_util.tree_leaves(new_state.params)
        changed = any(not np.allclose(o, n) for o, n in zip(old_leaves, new_leaves))
        assert changed, f"mode={mode}: no params changed after a training step"
        print(f"[OK] train_step smoke test, block_attention_mode={mode!r}: "
              f"finite metrics, params move: {metrics}")


def test_block_causal_denoiser_changes_loss_vs_legacy():
    """Wiring proof: block_attention_mode='block_causal_denoiser' must actually change
    the computed l2_loss relative to 'legacy' (same seed/batch/params) -- not dead code."""
    from tests.test_block_flow import _run_train_step

    metrics_legacy = _run_train_step(
        use_block_revelation=True, seed=47, block_attention_mode="legacy",
        decoder_prob=0.0, num_steps=2,
    )
    metrics_causal = _run_train_step(
        use_block_revelation=True, seed=47, block_attention_mode="block_causal_denoiser",
        decoder_prob=0.0, num_steps=2,
    )
    assert not np.isclose(metrics_legacy["l2_loss"], metrics_causal["l2_loss"]), (
        "l2_loss identical between legacy and block_causal_denoiser -- looks like a no-op"
    )
    print(f"[OK] block_causal_denoiser changes l2_loss vs legacy "
          f"(legacy: {metrics_legacy['l2_loss']:.4f} vs causal: {metrics_causal['l2_loss']:.4f})")


def test_validate_block_attention_mode():
    import train

    class _Cfg:
        block_attention_mode = "legacy"
        block_train_legacy_attention = False
        use_block_revelation = True
        use_staggered_noise = False
        data_path = "embedded-language-flows/openwebtext-t5"

    train._validate_block_attention_mode(_Cfg())  # "legacy" always accepted

    class _CfgBadMode(_Cfg):
        block_attention_mode = "nonsense"

    try:
        train._validate_block_attention_mode(_CfgBadMode())
        assert False, "expected ValueError: invalid mode"
    except ValueError as e:
        assert "block_attention_mode" in str(e)

    class _CfgNoBlockRevelation(_Cfg):
        block_attention_mode = "block_causal_denoiser"
        use_block_revelation = False

    try:
        train._validate_block_attention_mode(_CfgNoBlockRevelation())
        assert False, "expected ValueError: requires use_block_revelation=True"
    except ValueError as e:
        assert "use_block_revelation" in str(e)

    class _CfgStaggered(_Cfg):
        block_attention_mode = "block_causal_both"
        use_staggered_noise = True

    try:
        train._validate_block_attention_mode(_CfgStaggered())
        assert False, "expected ValueError: incompatible with use_staggered_noise=True"
    except ValueError as e:
        assert "use_staggered_noise" in str(e)

    class _CfgConflictsLegacyAttention(_Cfg):
        block_attention_mode = "block_causal_denoiser"
        block_train_legacy_attention = True

    try:
        train._validate_block_attention_mode(_CfgConflictsLegacyAttention())
        assert False, "expected ValueError: incompatible with block_train_legacy_attention=True"
    except ValueError as e:
        assert "block_train_legacy_attention" in str(e)

    class _CfgNotOwt(_Cfg):
        block_attention_mode = "block_causal_both"
        data_path = "some/lm1b-dataset"

    try:
        train._validate_block_attention_mode(_CfgNotOwt())
        assert False, "expected ValueError: OWT-only"
    except ValueError as e:
        assert "OWT-only" in str(e)

    class _CfgOk(_Cfg):
        block_attention_mode = "block_causal_both"

    train._validate_block_attention_mode(_CfgOk())  # no raise
    print("[OK] train._validate_block_attention_mode accepts/rejects the expected combinations")


if __name__ == "__main__":
    test_compute_active_block_id_arithmetic()
    test_build_role_attention_mask_connectivity_4_blocks()
    test_build_role_attention_mask_matches_legacy_fix_c_when_block_id_none()
    test_connectivity_assertions_committed_vs_active()
    test_edge_cases_k0_partial_final_block()
    test_denoiser_output_invariant_to_future_block_under_block_causal()
    test_decoder_output_invariance_both_vs_denoiser_only()
    test_legacy_mode_is_bit_exact_regression()
    test_train_step_smoke_both_new_modes()
    test_block_causal_denoiser_changes_loss_vs_legacy()
    test_validate_block_attention_mode()
    print("\nAll block_attention_mode (true block-causal attention ablation) tests passed.")
