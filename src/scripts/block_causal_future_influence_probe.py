#!/usr/bin/env python
"""P0-A: no-retraining future-latent dependency diagnostic (block_causal_attention task).

Measures, on FROZEN T1f@40k weights under the exact currently-deployed OWT inference
config (`role_aware_uncond_attention: false`, fully-unmasked denoiser/decoder
self-attention), how much the model's "next committed block" output actually depends
on the as-yet-unrevealed ACTIVE positions strictly beyond that next block -- i.e. the
future-block leakage the block_causal_attention task hypothesizes. This is a pure
measurement script: it does not apply any new mask, does not retrain anything, and
does not itself conclude that nonzero dependence causes repetition (see
docs/block_causal_attention_audit.md and the task spec for that caveat).

For each round k in --rounds (default 0,8,16,32,48) and --num_samples examples:
  1. Build a REAL, in-distribution committed prefix of length k*block_size by running
     this exact checkpoint's own `generate_block_uncond` logic for k real rounds (not
     synthetic/hand-written text) -- so the committed context the diagnostic probes is
     exactly the kind of context the model would actually have produced for itself.
  2. Single denoiser-forward test: one `_forward_sample` call (the same building block
     `_generate_samples_single_batch` uses internally) at a fixed mid-trajectory t,
     comparing next-block output (v, x) between a base z0 and a perturbed z0 that is
     IDENTICAL in [0, boundary+block_size) and freshly redrawn beyond it.
  3. Decoder-forward test: same idea, but applied directly to a fixed z_final (decoder
     logits via `_dlm_decode_logits_batch`), isolating the decoder head itself.
  4. Full-trajectory test: runs the REAL multi-step SDE sampler end-to-end, with a
     custom per-step function whose per-step Gaussian noise is shared in
     [0, boundary+block_size) and independently redrawn beyond it at every step, then
     decodes and compares final next-block token ids (argmax-changed fraction).
  5. Reproducibility check: re-running the base configuration bit-for-bit must
     reproduce identical outputs.
  6. Positive control: perturbing a PAST (already-committed) token id and repeating
     the single-denoiser-forward test must change the next-block output noticeably --
     a sanity check that the harness can detect real, intended dependence (so a
     near-zero result on the real tests isn't just a broken/insensitive harness).

Writes docs/block_causal_future_influence.md (human-readable) and a machine-readable
JSON (--out_json) with per-round, per-test numeric results.
"""
import argparse
import copy
import json
import logging
import os
import sys

import jax
try:
    jax.distributed.initialize()
except (RuntimeError, ValueError):
    pass

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import jax.numpy as jnp
import numpy as np
import optax
from transformers import AutoTokenizer

from modules.t5_encoder import get_encoder
from modules.model import ELF_models
from utils.logging_utils import log_for_0
from utils.checkpoint_utils import load_encoder_checkpoint, load_checkpoint
from utils.train_utils import TrainState, get_optimizer
from utils.data_utils import get_pad_token_id
from utils.encoder_utils import encode_text
from utils.block_utils import build_committed_context
from utils.sampling_utils import (
    restore_cond, _forward_sample, get_sampling_steps,
)
from utils.generation_utils import _dlm_decode_logits_batch
from configs.config import load_config_from_yaml, apply_config_overrides, load_sampling_configs

logging.basicConfig(
    format="%(levelname)s - %(name)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
    level=logging.INFO, force=True,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--config_override", action="append", default=[])
    p.add_argument("--checkpoint_path", type=str, required=True)
    p.add_argument("--rounds", type=str, default="0,8,16,32,48")
    p.add_argument("--num_samples", type=int, default=8)
    p.add_argument("--num_sampling_steps", type=int, default=None)
    p.add_argument("--self_cond_cfg_scale", type=float, default=None)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--out_json", type=str,
                    default="docs/block_causal_future_influence_results.json")
    p.add_argument("--out_md", type=str,
                    default="docs/block_causal_future_influence.md")
    return p.parse_args()


def build_committed_prefix(
    round_idx, state, encoder_params, encoder_apply_fn, config, sampling_config,
    batch_size, rng, pad_token_id,
):
    """Run `round_idx` REAL block-uncond generation rounds with this exact checkpoint
    (greedy decoder, legacy/unmasked attention -- i.e. exactly `generate_block_uncond`
    with `role_aware_uncond_attention` read from `config`, matching production
    OWT inference bit-for-bit) and return (committed_target_ids, committed_len,
    rng_after). Used as the IN-DISTRIBUTION committed context every round's diagnostic
    test conditions on -- not synthetic/hand-written text.
    """
    from utils.generation_utils import _generate_samples_single_batch, _dlm_decode_batch

    use_role_aware = (
        config.use_block_revelation
        and not config.use_staggered_noise
        and getattr(config, "role_aware_uncond_attention", True)
    )
    block_size = config.block_size
    canvas_length = config.max_length
    pos_tgt = jnp.arange(canvas_length)[None, :]
    is_source = jnp.zeros((batch_size, canvas_length), dtype=bool)

    committed_target_ids = jnp.full((batch_size, canvas_length), pad_token_id, dtype=jnp.int32)
    committed_len = jnp.zeros((batch_size,), dtype=jnp.int32)

    model_params = state.ema_params1
    model_apply_fn = state.apply_fn
    cfg_scale = sampling_config.cfgs[0]
    self_cond_cfg_scale = sampling_config.self_cond_cfg_scales[0]

    for _ in range(round_idx):
        is_committed = pos_tgt < committed_len[:, None]
        encoder_attn, _, clean_mask = build_committed_context(is_source, is_committed, is_committed)
        rng, enc_rng, noise_rng, t_rng = jax.random.split(rng, 4)
        cond_seq = encode_text(
            input_ids=committed_target_ids, attention_mask=encoder_attn,
            encoder_apply_fn=encoder_apply_fn, encoder_params=encoder_params,
            latent_mean=config.latent_mean, latent_std=config.latent_std,
        )
        d_model = cond_seq.shape[-1]
        z0 = jax.random.normal(noise_rng, (batch_size, canvas_length, d_model)) * config.denoiser_noise_scale
        t_steps = get_sampling_steps(
            t_rng, n_steps=sampling_config.num_sampling_steps[0],
            time_schedule=sampling_config.time_schedule,
            P_mean=config.denoiser_p_mean, P_std=config.denoiser_p_std,
        )
        extra_kwargs = {}
        if use_role_aware:
            extra_kwargs = dict(
                attention_mask=jnp.ones((batch_size, canvas_length), dtype=jnp.float32),
                role_clean_mask=clean_mask,
            )
        rng, gen_rng = jax.random.split(rng)
        z_final = _generate_samples_single_batch(
            model_params=model_params, model_apply_fn=model_apply_fn, rng=gen_rng,
            z=z0, t_steps=t_steps, cond_seq=cond_seq, cond_seq_mask=clean_mask,
            config=config, sampling_config=sampling_config,
            cfg_scale=cfg_scale, self_cond_cfg_scale=self_cond_cfg_scale,
            **extra_kwargs,
        )
        predicted_ids = _dlm_decode_batch(
            z=z_final, model_params=model_params, model_apply_fn=model_apply_fn,
            t_final_val=t_steps[-1], config=config, self_cond_cfg_scale=self_cond_cfg_scale,
        )
        commit_upto = jnp.minimum(committed_len + block_size, canvas_length)
        newly_committed = (pos_tgt >= committed_len[:, None]) & (pos_tgt < commit_upto[:, None])
        committed_target_ids = jnp.where(newly_committed, predicted_ids, committed_target_ids)
        committed_len = commit_upto

    return committed_target_ids, committed_len, rng


def l2_rms(diff):
    return float(jnp.sqrt(jnp.mean(diff.astype(jnp.float32) ** 2)))


def window_stats(base, pert, lo, hi):
    """Per-example L2/RMS diff and relative magnitude over the [lo:hi) position window."""
    b = base[:, lo:hi]
    p = pert[:, lo:hi]
    diff = b - p
    rms_diff = l2_rms(diff)
    rms_base = l2_rms(b)
    rel = rms_diff / max(rms_base, 1e-8)
    return rms_diff, rms_base, rel


def run_round(
    k, state, encoder_params, encoder_apply_fn, tokenizer, config, sampling_config,
    batch_size, rng, pad_token_id,
):
    block_size = config.block_size
    canvas_length = config.max_length
    model_params = state.ema_params1
    model_apply_fn = state.apply_fn
    cfg_scale = sampling_config.cfgs[0]
    self_cond_cfg_scale = sampling_config.self_cond_cfg_scales[0]
    # Exact deployed OWT inference config: role_aware_uncond_attention=false -> fully
    # unmasked denoiser self-attention, and the decoder path is never masked regardless
    # (see docs/block_causal_attention_audit.md section 2/3).
    use_role_aware = (
        config.use_block_revelation
        and not config.use_staggered_noise
        and getattr(config, "role_aware_uncond_attention", True)
    )
    assert not use_role_aware, (
        "This diagnostic is defined relative to the CURRENT deployed OWT inference "
        "config (role_aware_uncond_attention=false); got use_role_aware=True -- pass "
        "a config matching the actual T1f@40k inference setup."
    )

    results = {"round": k}

    rng, build_rng = jax.random.split(rng)
    committed_target_ids, committed_len, rng = build_committed_prefix(
        k, state, encoder_params, encoder_apply_fn, config, sampling_config,
        batch_size, build_rng, pad_token_id,
    )
    boundary = int(committed_len[0])  # identical across the batch (round-based, no EOS truncation yet)
    results["boundary"] = boundary
    next_block_lo, next_block_hi = boundary, min(boundary + block_size, canvas_length)
    future_lo = next_block_hi
    results["next_block_range"] = [next_block_lo, next_block_hi]
    results["future_range"] = [future_lo, canvas_length]

    pos_tgt = jnp.arange(canvas_length)[None, :]
    is_source = jnp.zeros((batch_size, canvas_length), dtype=bool)
    is_committed = pos_tgt < committed_len[:, None]
    encoder_attn, _, clean_mask = build_committed_context(is_source, is_committed, is_committed)
    cond_seq = encode_text(
        input_ids=committed_target_ids, attention_mask=encoder_attn,
        encoder_apply_fn=encoder_apply_fn, encoder_params=encoder_params,
        latent_mean=config.latent_mean, latent_std=config.latent_std,
    )
    d_model = cond_seq.shape[-1]

    rng, noise_rng_base, noise_rng_variant, t_rng = jax.random.split(rng, 4)
    z0_base = jax.random.normal(noise_rng_base, (batch_size, canvas_length, d_model)) * config.denoiser_noise_scale
    z0_variant_full = jax.random.normal(noise_rng_variant, (batch_size, canvas_length, d_model)) * config.denoiser_noise_scale
    future_col = (jnp.arange(canvas_length) >= future_lo)[None, :, None]
    z0_perturbed = jnp.where(future_col, z0_variant_full, z0_base)

    t_steps = get_sampling_steps(
        t_rng, n_steps=sampling_config.num_sampling_steps[0],
        time_schedule=sampling_config.time_schedule,
        P_mean=config.denoiser_p_mean, P_std=config.denoiser_p_std,
    )

    # ---- Test 1: single denoiser-forward call ----
    t_mid = t_steps[len(t_steps) // 2]
    t_batch = jnp.full((batch_size,), t_mid)

    def single_forward(z):
        v, x = _forward_sample(
            model_apply_fn=model_apply_fn, model_params=model_params,
            z=z, t_batch=t_batch, x_pred_prev=None, config=config,
            cfg_scale=cfg_scale, self_cond_cfg_scale=self_cond_cfg_scale,
            cond_seq=cond_seq, cond_seq_mask=clean_mask,
            attention_mask=None, role_clean_mask=None,
        )
        return v, x

    v_base, x_base = single_forward(z0_base)
    v_pert, x_pert = single_forward(z0_perturbed)
    v_rms_diff, v_rms_base, v_rel = window_stats(v_base, v_pert, next_block_lo, next_block_hi)
    x_rms_diff, x_rms_base, x_rel = window_stats(x_base, x_pert, next_block_lo, next_block_hi)
    results["denoiser_single_forward"] = {
        "t_mid": float(t_mid),
        "v_next_block_rms_diff": v_rms_diff, "v_next_block_rms_base": v_rms_base,
        "v_next_block_rel_change": v_rel,
        "x_next_block_rms_diff": x_rms_diff, "x_next_block_rms_base": x_rms_base,
        "x_next_block_rel_change": x_rel,
    }

    # ---- Reproducibility check: re-run base twice, must match bit-for-bit ----
    v_base2, x_base2 = single_forward(z0_base)
    repro_v = l2_rms(v_base - v_base2)
    repro_x = l2_rms(x_base - x_base2)
    results["reproducibility"] = {"v_rms_diff": repro_v, "x_rms_diff": repro_x}

    # ---- Positive control: perturb the LAST COMMITTED BLOCK's token ids ----
    # (a full block_size-wide random re-draw, not a single token, so the signal is a
    # clear, unambiguous nonzero effect rather than a possibly-diluted one-token tweak)
    if boundary > 0:
        flip_lo = max(boundary - block_size, 0)
        flip_hi = boundary
        rng, flip_rng = jax.random.split(rng)
        random_tokens = jax.random.randint(
            flip_rng, committed_target_ids.shape, 0, config.vocab_size,
            dtype=committed_target_ids.dtype,
        )
        flip_window = (jnp.arange(canvas_length) >= flip_lo)[None, :] & (jnp.arange(canvas_length) < flip_hi)[None, :]
        committed_ids_flipped = jnp.where(flip_window, random_tokens, committed_target_ids)
        encoder_attn_f, _, clean_mask_f = build_committed_context(is_source, is_committed, is_committed)
        cond_seq_flipped = encode_text(
            input_ids=committed_ids_flipped, attention_mask=encoder_attn_f,
            encoder_apply_fn=encoder_apply_fn, encoder_params=encoder_params,
            latent_mean=config.latent_mean, latent_std=config.latent_std,
        )
        v_ctrl, x_ctrl = _forward_sample(
            model_apply_fn=model_apply_fn, model_params=model_params,
            z=z0_base, t_batch=t_batch, x_pred_prev=None, config=config,
            cfg_scale=cfg_scale, self_cond_cfg_scale=self_cond_cfg_scale,
            cond_seq=cond_seq_flipped, cond_seq_mask=clean_mask_f,
            attention_mask=None, role_clean_mask=None,
        )
        ctrl_v_rms_diff, ctrl_v_rms_base, ctrl_v_rel = window_stats(v_base, v_ctrl, next_block_lo, next_block_hi)
        results["positive_control_past_block_flip"] = {
            "flip_range": [flip_lo, flip_hi],
            "v_next_block_rms_diff": ctrl_v_rms_diff, "v_next_block_rel_change": ctrl_v_rel,
        }
    else:
        results["positive_control_past_block_flip"] = None  # k=0: no committed block to flip

    # ---- Test 2: decoder-forward call, isolated ----
    # Build a single fixed z_final (base trajectory, run to completion) then splice in
    # an independently-redrawn tail beyond the next block -- isolates the DECODER head
    # from the solver trajectory entirely (spec: "keeping its next-block latent inputs
    # fixed").
    def run_full_sampler(z0, traj_rng):
        from utils.generation_utils import _generate_samples_single_batch
        return _generate_samples_single_batch(
            model_params=model_params, model_apply_fn=model_apply_fn, rng=traj_rng,
            z=z0, t_steps=t_steps, cond_seq=cond_seq, cond_seq_mask=clean_mask,
            config=config, sampling_config=sampling_config,
            cfg_scale=cfg_scale, self_cond_cfg_scale=self_cond_cfg_scale,
            attention_mask=None, role_clean_mask=None,
        )

    rng, traj_rng, tail_rng = jax.random.split(rng, 3)
    z_final_base = run_full_sampler(z0_base, traj_rng)
    z_final_tail_variant = jax.random.normal(tail_rng, z_final_base.shape) * config.denoiser_noise_scale
    z_final_decoder_pert = jnp.where(future_col, z_final_tail_variant, z_final_base)

    logits_base = _dlm_decode_logits_batch(
        z=z_final_base, model_params=model_params, model_apply_fn=model_apply_fn,
        t_final_val=t_steps[-1], config=config, self_cond_cfg_scale=self_cond_cfg_scale,
    )
    logits_pert = _dlm_decode_logits_batch(
        z=z_final_decoder_pert, model_params=model_params, model_apply_fn=model_apply_fn,
        t_final_val=t_steps[-1], config=config, self_cond_cfg_scale=self_cond_cfg_scale,
    )
    logp_base = jax.nn.log_softmax(logits_base[:, next_block_lo:next_block_hi, :], axis=-1)
    logp_pert = jax.nn.log_softmax(logits_pert[:, next_block_lo:next_block_hi, :], axis=-1)
    p_base = jnp.exp(logp_base)
    p_pert = jnp.exp(logp_pert)
    kl = jnp.sum(p_base * (logp_base - logp_pert), axis=-1)  # KL(base || pert), per position
    tv = 0.5 * jnp.sum(jnp.abs(p_base - p_pert), axis=-1)
    argmax_base = jnp.argmax(logits_base[:, next_block_lo:next_block_hi, :], axis=-1)
    argmax_pert = jnp.argmax(logits_pert[:, next_block_lo:next_block_hi, :], axis=-1)
    frac_changed = float(jnp.mean((argmax_base != argmax_pert).astype(jnp.float32)))
    results["decoder_forward_isolated"] = {
        "mean_kl_base_vs_pert": float(jnp.mean(kl)),
        "mean_tv": float(jnp.mean(tv)),
        "frac_argmax_changed": frac_changed,
    }

    # ---- Test 3: full trajectory, only future-active noise differs every step ----
    # Custom SDE loop (python, not lax.scan -- small step counts, clarity over speed):
    # shared per-step eps in [0, future_lo), independently redrawn per-step eps beyond.
    from utils.sampling_utils import _forward_sample as _fs, broadcast_t

    def custom_sde_trajectory(shared_seed, variant_seed, z0):
        method = sampling_config.sampling_method
        gamma = getattr(sampling_config, "sde_gamma", 0.0)
        z = restore_cond(z0, cond_seq, clean_mask)
        x_pred = restore_cond(jnp.zeros_like(z), cond_seq, clean_mask)
        n_steps = len(t_steps) - 1
        for step_idx in range(n_steps - 1):
            t, t_next = t_steps[step_idx], t_steps[step_idx + 1]
            h = t_next - t
            alpha = float(jnp.clip(1.0 - gamma * h, 0.0, 1.0))
            t_back = alpha * t
            if method == "sde":
                shared_eps = jax.random.normal(
                    jax.random.fold_in(shared_seed, step_idx), z.shape,
                ) * config.denoiser_noise_scale
                variant_eps = jax.random.normal(
                    jax.random.fold_in(variant_seed, step_idx), z.shape,
                ) * config.denoiser_noise_scale
                eps = jnp.where(future_col, variant_eps, shared_eps)
                z_back = restore_cond(alpha * z + (1.0 - alpha) * eps, cond_seq, clean_mask)
            else:
                z_back = z
                t_back = t
            t_batch_step = jnp.full((batch_size,), t_back)
            v_pred, x_pred = _fs(
                model_apply_fn=model_apply_fn, model_params=model_params,
                z=z_back, t_batch=t_batch_step, x_pred_prev=x_pred, config=config,
                cfg_scale=cfg_scale, self_cond_cfg_scale=self_cond_cfg_scale,
                cond_seq=cond_seq, cond_seq_mask=clean_mask,
                attention_mask=None, role_clean_mask=None,
            )
            z = z_back + (t_next - t_back) * v_pred
        # Last step always ODE (matches _generate_samples_single_batch)
        t_last, t_final = t_steps[-2], t_steps[-1]
        t_batch_last = jnp.full((batch_size,), t_last)
        v_pred, x_pred = _fs(
            model_apply_fn=model_apply_fn, model_params=model_params,
            z=z, t_batch=t_batch_last, x_pred_prev=x_pred, config=config,
            cfg_scale=cfg_scale, self_cond_cfg_scale=self_cond_cfg_scale,
            cond_seq=cond_seq, cond_seq_mask=clean_mask,
            attention_mask=None, role_clean_mask=None,
        )
        z = z + (t_final - t_last) * v_pred
        return z

    rng, shared_seed, variant_seed_a, variant_seed_b = jax.random.split(rng, 4)
    z_traj_a = custom_sde_trajectory(shared_seed, variant_seed_a, z0_base)
    z_traj_b = custom_sde_trajectory(shared_seed, variant_seed_b, z0_base)
    logits_traj_a = _dlm_decode_logits_batch(
        z=z_traj_a, model_params=model_params, model_apply_fn=model_apply_fn,
        t_final_val=t_steps[-1], config=config, self_cond_cfg_scale=self_cond_cfg_scale,
    )
    logits_traj_b = _dlm_decode_logits_batch(
        z=z_traj_b, model_params=model_params, model_apply_fn=model_apply_fn,
        t_final_val=t_steps[-1], config=config, self_cond_cfg_scale=self_cond_cfg_scale,
    )
    argmax_a = jnp.argmax(logits_traj_a[:, next_block_lo:next_block_hi, :], axis=-1)
    argmax_b = jnp.argmax(logits_traj_b[:, next_block_lo:next_block_hi, :], axis=-1)
    frac_changed_traj = float(jnp.mean((argmax_a != argmax_b).astype(jnp.float32)))
    v_rms_diff_traj, v_rms_base_traj, v_rel_traj = window_stats(
        z_traj_a, z_traj_b, next_block_lo, next_block_hi,
    )
    results["full_trajectory"] = {
        "n_sde_steps": sampling_config.num_sampling_steps[0],
        "z_final_next_block_rms_diff": v_rms_diff_traj,
        "z_final_next_block_rel_change": v_rel_traj,
        "frac_argmax_changed": frac_changed_traj,
    }

    return results, rng


def main():
    args = parse_args()
    config = load_config_from_yaml(args.config)
    if args.config_override:
        config = apply_config_overrides(config, args.config_override)
    if config.sampling_configs_path:
        config.sampling_configs = load_sampling_configs(config.sampling_configs_path)
    sampling_config = config.sampling_configs[0]
    if args.num_sampling_steps is not None:
        sampling_config.num_sampling_steps = [args.num_sampling_steps]
    if args.self_cond_cfg_scale is not None:
        sampling_config.self_cond_cfg_scales = [args.self_cond_cfg_scale]

    rounds = [int(x) for x in args.rounds.split(",") if x.strip() != ""]
    log_for_0(f"Checkpoint: {args.checkpoint_path}")
    log_for_0(f"rounds={rounds} num_samples={args.num_samples}")
    log_for_0(f"sampling_config={sampling_config}")
    log_for_0(f"role_aware_uncond_attention={getattr(config, 'role_aware_uncond_attention', True)}")

    tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_name or config.encoder_model_name)
    pad_token_id = get_pad_token_id(tokenizer, config.pad_token)

    encoder_config, encoder_model, _ = get_encoder(config.encoder_model_name, jnp.float32)
    encoder_params = load_encoder_checkpoint(config.encoder_checkpoint)

    rng = jax.random.PRNGKey(args.seed)
    rng, init_rng, dropout_rng = jax.random.split(rng, 3)

    vocab_size = len(tokenizer)
    config.vocab_size = vocab_size  # train.py does this too; needed for the positive-control random-token redraw
    model = ELF_models[config.model](
        text_encoder_dim=encoder_config.d_model, max_length=config.max_length,
        attn_drop=config.attn_dropout, proj_drop=config.proj_dropout,
        num_time_tokens=config.num_time_tokens, num_self_cond_cfg_tokens=config.num_self_cond_cfg_tokens,
        vocab_size=vocab_size, num_model_mode_tokens=config.num_model_mode_tokens,
        bottleneck_dim=config.bottleneck_dim,
    )
    input_dim = 2 * encoder_config.d_model if config.self_cond_prob > 0 else encoder_config.d_model
    dummy_x = jnp.ones((1, config.max_length, input_dim))
    dummy_self_cond_cfg_scale = jnp.ones((1,)) if config.num_self_cond_cfg_tokens > 0 else None
    elf_params = model.init(
        init_rng, x=dummy_x, t=jnp.ones((1,)), deterministic=True,
        self_cond_cfg_scale=dummy_self_cond_cfg_scale,
    )

    lr_schedule = optax.constant_schedule(1e-4)
    optimizer = get_optimizer(config, lr_schedule, grad_accum_steps=config.grad_accum_steps)
    state = TrainState.create(
        apply_fn=model.apply, params=elf_params["params"], tx=optimizer,
        dropout_rng=dropout_rng, ema_params1=copy.deepcopy(elf_params["params"]),
    )
    state, loaded_step = load_checkpoint(args.checkpoint_path, state)
    log_for_0(f"Loaded checkpoint at step {loaded_step}")

    all_results = []
    for k in rounds:
        log_for_0(f"=== round k={k} ===")
        rng, round_rng = jax.random.split(rng)
        res, rng = run_round(
            k, state, encoder_params, encoder_model.apply, tokenizer, config,
            sampling_config, args.num_samples, round_rng, pad_token_id,
        )
        log_for_0(json.dumps(res, indent=2))
        all_results.append(res)

    manifest = {
        "checkpoint_path": args.checkpoint_path, "loaded_step": loaded_step,
        "config_path": args.config, "config_override": args.config_override,
        "seed": args.seed, "num_samples": args.num_samples,
        "rounds": rounds, "block_size": config.block_size,
        "canvas_length": config.max_length,
        "sampling_method": sampling_config.sampling_method,
        "num_sampling_steps": sampling_config.num_sampling_steps,
        "cfgs": sampling_config.cfgs, "self_cond_cfg_scales": sampling_config.self_cond_cfg_scales,
        "sde_gamma": getattr(sampling_config, "sde_gamma", None),
        "time_schedule": sampling_config.time_schedule,
        "role_aware_uncond_attention": getattr(config, "role_aware_uncond_attention", True),
        "results": all_results,
    }
    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    log_for_0(f"Saved JSON results to {args.out_json}")

    write_markdown_report(manifest, args.out_md)
    log_for_0(f"Saved markdown report to {args.out_md}")


def write_markdown_report(manifest, out_md):
    lines = []
    lines.append("# Block-causal future-latent dependency diagnostic (P0-A)\n")
    lines.append(
        "No-retraining measurement on FROZEN weights, exact deployed OWT inference "
        "config (`role_aware_uncond_attention=false`). Does not apply any new mask; "
        "measures how much the CURRENT model's next-committed-block output depends on "
        "active positions strictly beyond that next block. Nonzero dependence measures "
        "the hypothesized leak; it does not by itself prove the leak causes "
        "repetition (see docs/block_causal_attention_audit.md).\n"
    )
    lines.append(f"- Checkpoint: `{manifest['checkpoint_path']}` (step {manifest['loaded_step']})")
    lines.append(f"- Config: `{manifest['config_path']}`")
    lines.append(f"- block_size={manifest['block_size']}, canvas_length={manifest['canvas_length']}")
    lines.append(
        f"- Sampling: {manifest['sampling_method']}, steps={manifest['num_sampling_steps']}, "
        f"cfg={manifest['cfgs']}, sde_gamma={manifest['sde_gamma']}, "
        f"self_cond_cfg_scale={manifest['self_cond_cfg_scales']}"
    )
    lines.append(f"- num_samples per round: {manifest['num_samples']}, seed={manifest['seed']}\n")

    lines.append(
        "| k | boundary | denoiser v rel-change | decoder mean KL | decoder frac argmax changed "
        "| full-traj frac argmax changed | repro (should be 0) | positive-control v rel-change |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    for res in manifest["results"]:
        d = res["denoiser_single_forward"]
        dec = res["decoder_forward_isolated"]
        traj = res["full_trajectory"]
        repro = res["reproducibility"]
        ctrl = res["positive_control_past_block_flip"]
        ctrl_str = f"{ctrl['v_next_block_rel_change']:.4g}" if ctrl is not None else "n/a (k=0)"
        lines.append(
            f"| {res['round']} | {res['boundary']} | {d['v_next_block_rel_change']:.4g} | "
            f"{dec['mean_kl_base_vs_pert']:.4g} | {dec['frac_argmax_changed']:.4g} | "
            f"{traj['frac_argmax_changed']:.4g} | "
            f"{max(repro['v_rms_diff'], repro['x_rms_diff']):.2e} | {ctrl_str} |"
        )
    lines.append("")
    lines.append(
        "Full numeric detail (TV distance, RMS magnitudes, exact position ranges) in "
        "the companion JSON file.\n"
    )
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
