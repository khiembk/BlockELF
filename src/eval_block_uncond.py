#!/usr/bin/env python
"""Evaluate a block-revelation checkpoint with unconditional block-to-block (Algorithm 2)
generation — the unconditional counterpart of eval_block.py (used for WMT14/XSum).

Drives generation through `utils.generation_utils.generate_block_uncond` — the same
fixed-b committed-context revelation loop the model was trained for (no source; the
full canvas starts out fully "active") — then scores the samples with the same
Gen. PPL / entropy metric `test_generation_uncond` uses for OWT. Single-device, eager
Python loop (no pmap): intended for checking in on a checkpoint's quality, not
high-throughput batch eval.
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

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import jax.numpy as jnp
import optax
from transformers import AutoTokenizer

from modules.t5_encoder import get_encoder
from modules.model import ELF_models
from utils.logging_utils import log_for_0
from utils.checkpoint_utils import load_encoder_checkpoint, load_checkpoint
from utils.train_utils import TrainState, get_optimizer
from utils.generation_utils import generate_block_uncond
from utils.metrics_utils import Metrics
from configs.config import load_config_from_yaml, apply_config_overrides, load_sampling_configs

logging.basicConfig(
    format="%(levelname)s - %(name)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
    level=logging.INFO, force=True,
)


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate ELF block-revelation checkpoint via unconditional block-to-block generation")
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--config_override", action="append", default=[])
    p.add_argument("--checkpoint_path", type=str, required=True,
                    help="Checkpoint file/dir (dir resolves to its latest checkpoint_N).")
    p.add_argument("--num_samples", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=20)
    p.add_argument("--num_sampling_steps", type=int, default=None,
                    help="Override sampling_config.num_sampling_steps[0] (faster eval with fewer steps).")
    p.add_argument("--self_cond_cfg_scale", type=float, default=None,
                    help="Override sampling_config.self_cond_cfg_scales[0]. NOTE: for configs with "
                         "num_self_cond_cfg_tokens > 0 (e.g. OWT), this is an in-context conditioning "
                         "VALUE fed to the model (trained range [self_cond_cfg_min, self_cond_cfg_max], "
                         "typically [0.5, 5.0]) -- NOT classifier-free-guidance interpolation. 1.0 is "
                         "not an 'unguided' baseline in that case; see sampling_utils.py's "
                         "_forward_sample_self_cond for the exact branch actually taken.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--print_examples", type=int, default=5)
    p.add_argument("--out_path", type=str, default=None,
                    help="Optional path to write generated samples as JSONL.")
    p.add_argument("--run_manifest_path", type=str, default=None,
                    help="Optional path to save this run's exact config (checkpoint, seed, sampling "
                         "config, decoder settings) as JSON, for reproducible ablation record-keeping.")
    p.add_argument("--owt_decoder_mode", type=str, default="greedy",
                    choices=["greedy", "categorical", "top_p"],
                    help="OWT-only opt-in decoder sampling ablation (see "
                         "utils.generation_utils._sample_decoder_tokens). Default 'greedy' is the "
                         "exact original argmax path, bit-for-bit, for every other config/task.")
    p.add_argument("--owt_decoder_temperature", type=float, default=1.0,
                    help="Softmax temperature for --owt_decoder_mode categorical/top_p. No effect in "
                         "greedy mode.")
    p.add_argument("--owt_decoder_top_p", type=float, default=1.0,
                    help="Nucleus mass threshold for --owt_decoder_mode top_p. No effect in "
                         "greedy/categorical mode.")
    return p.parse_args()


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

    log_for_0(f"Checkpoint: {args.checkpoint_path}")
    log_for_0(f"block_size={config.block_size}, use_block_revelation={config.use_block_revelation}")
    log_for_0(f"sampling_config={sampling_config}")
    log_for_0(f"role_aware_attention (auto): "
              f"{config.use_block_revelation and not config.use_staggered_noise and getattr(config, 'role_aware_uncond_attention', True)}")
    log_for_0(f"owt_decoder_mode={args.owt_decoder_mode} "
              f"temperature={args.owt_decoder_temperature} top_p={args.owt_decoder_top_p}")

    tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_name or config.encoder_model_name)

    encoder_config, encoder_model, _ = get_encoder(config.encoder_model_name, jnp.float32)
    encoder_params = load_encoder_checkpoint(config.encoder_checkpoint)

    rng = jax.random.PRNGKey(args.seed)
    rng, init_rng, dropout_rng = jax.random.split(rng, 3)

    vocab_size = len(tokenizer)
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
    init_kwargs = dict(x=dummy_x, t=jnp.ones((1,)), deterministic=True,
                        self_cond_cfg_scale=dummy_self_cond_cfg_scale)
    if config.use_block_revelation and config.use_staggered_noise:
        # Must trace the t_pos branch at init time so pos_t_embedder's params exist
        # for checkpoint restore to match a staggered-noise-trained checkpoint.
        init_kwargs["t_pos"] = jnp.ones((1, config.max_length))
    elf_params = model.init(init_rng, **init_kwargs)

    # Must match train.py's optimizer exactly (same `optimizer: muon/adamw` config) so
    # the opt_state pytree structure matches the checkpoint being restored.
    lr_schedule = optax.constant_schedule(1e-4)
    optimizer = get_optimizer(config, lr_schedule, grad_accum_steps=config.grad_accum_steps)
    state = TrainState.create(
        apply_fn=model.apply, params=elf_params["params"], tx=optimizer,
        dropout_rng=dropout_rng, ema_params1=copy.deepcopy(elf_params["params"]),
    )

    state, loaded_step = load_checkpoint(args.checkpoint_path, state)
    log_for_0(f"Loaded checkpoint at step {loaded_step}")

    ppl_metrics = Metrics(
        gen_ppl_eval_model_name_or_path=config.eval_ppl_model,
        eval_ppl_batch_size=config.eval_ppl_batch_size,
        eval_context_size=config.eval_ppl_max_length,
    )

    hypotheses, printed = [], 0
    samples_done = 0
    while samples_done < args.num_samples:
        cur_batch = min(args.batch_size, args.num_samples - samples_done)
        rng, gen_rng = jax.random.split(rng)
        texts = generate_block_uncond(
            state=state, encoder_params=encoder_params, encoder_apply_fn=encoder_model.apply,
            tokenizer=tokenizer, config=config, sampling_config=sampling_config,
            batch_size=cur_batch, rng=gen_rng,
            decoder_mode=args.owt_decoder_mode,
            decoder_temperature=args.owt_decoder_temperature,
            decoder_top_p=args.owt_decoder_top_p,
        )
        hypotheses.extend(texts)
        samples_done += len(texts)

        while printed < args.print_examples and printed < len(hypotheses):
            log_for_0(f"[{printed}] GEN: {hypotheses[printed]}")
            printed += 1

        log_for_0(f"Generated {samples_done}/{args.num_samples}...")

    empty_count = sum(1 for h in hypotheses if not h.strip())
    nonempty = [h for h in hypotheses if h.strip()]

    # Save generated text BEFORE computing PPL: PPL loads a separate GPT-2-large judge
    # model and can OOM on a contended/shared GPU (e.g. another process's training run)
    # even after generation itself succeeded -- saving first means that failure mode
    # doesn't also lose the (expensive-to-regenerate) samples themselves.
    if args.out_path:
        os.makedirs(os.path.dirname(args.out_path) or ".", exist_ok=True)
        with open(args.out_path, "w", encoding="utf-8") as f:
            for i, text in enumerate(hypotheses):
                f.write(json.dumps({"id": i, "generated": text}, ensure_ascii=False) + "\n")
        log_for_0(f"Saved {len(hypotheses)} generated texts to {args.out_path}")

    ppl_results = None
    if nonempty:
        ppl_results = ppl_metrics.record_generative_perplexity(
            text_samples=nonempty, max_length=config.eval_ppl_max_length, retokenize=True,
        )

    log_for_0("=" * 60)
    log_for_0(f"Checkpoint step: {loaded_step}")
    log_for_0(f"N samples: {len(hypotheses)}")
    log_for_0(f"Empty hypotheses: {empty_count}/{len(hypotheses)} ({100 * empty_count / len(hypotheses):.1f}%)")
    if ppl_results is not None:
        log_for_0(f"Gen. PPL: {ppl_results['ppl']:.4f}")
        log_for_0(f"Mean Entropy: {ppl_results['mean_entropy']:.4f}")
    else:
        log_for_0("Gen. PPL: skipped (all samples empty)")
    log_for_0("=" * 60)

    if args.run_manifest_path:
        manifest = {
            "checkpoint_path": args.checkpoint_path, "loaded_step": loaded_step,
            "config_path": args.config, "config_override": args.config_override,
            "seed": args.seed, "num_samples": args.num_samples, "batch_size": args.batch_size,
            "sampling_method": sampling_config.sampling_method,
            "num_sampling_steps": sampling_config.num_sampling_steps,
            "cfgs": sampling_config.cfgs, "self_cond_cfg_scales": sampling_config.self_cond_cfg_scales,
            "sde_gamma": getattr(sampling_config, "sde_gamma", None),
            "time_schedule": sampling_config.time_schedule,
            "owt_decoder_mode": args.owt_decoder_mode,
            "owt_decoder_temperature": args.owt_decoder_temperature,
            "owt_decoder_top_p": args.owt_decoder_top_p,
            "role_aware_uncond_attention": getattr(config, "role_aware_uncond_attention", True),
            "out_path": args.out_path,
            "n_hypotheses": len(hypotheses), "empty_count": empty_count,
            "gen_ppl": ppl_results["ppl"] if ppl_results is not None else None,
            "mean_entropy": ppl_results["mean_entropy"] if ppl_results is not None else None,
        }
        os.makedirs(os.path.dirname(args.run_manifest_path) or ".", exist_ok=True)
        with open(args.run_manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        log_for_0(f"Saved run manifest to {args.run_manifest_path}")


if __name__ == "__main__":
    main()
