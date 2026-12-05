#!/usr/bin/env python
"""Training script for the ELF."""

import argparse
import copy
import json
import yaml
import logging
import os
import subprocess
import sys
import time
from functools import partial

# Initialize JAX distributed BEFORE importing other JAX modules
import jax
try:
    jax.distributed.initialize()
except (RuntimeError, ValueError):
    pass  # Single-host run, or already initialized.

# Ensure repo root on sys.path so imports work when run as a script
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import jax.numpy as jnp
import numpy as np
from flax import jax_utils
from flax.training.common_utils import get_metrics, shard
from tqdm import tqdm
from transformers import AutoTokenizer
import wandb

from modules.t5_encoder import get_encoder
from utils.logging_utils import log_for_0
from utils.checkpoint_utils import (
    save_checkpoint, load_encoder_checkpoint, load_checkpoint,
    find_latest_checkpoint, resolve_auto_resume,
)
from utils.train_utils import (
    TrainState, prefetch_to_device, get_optimizer, create_learning_rate_fn,
    compute_effective_train_microsteps,
)
from generation import run_generation
from utils.generation_utils import _build_run_name
from configs.config import load_config_from_yaml, apply_config_overrides, load_sampling_configs, SamplingConfig
from modules.model import ELF_models
from utils.data_utils import get_dataloader, prepare_batch, load_dataset, get_pad_token_id, compute_block_round_counts
from train_step import train_step


# Logging: no timestamps; suppress noisy checkpoint loggers; unbuffered stdout
logging.basicConfig(
    format="%(levelname)s - %(name)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
    level=logging.INFO, force=True,
)
logger = logging.getLogger(__name__)
for _name in ("absl", "orbax", "tensorstore", "flax.training.checkpoints"):
    logging.getLogger(_name).setLevel(logging.ERROR)
sys.stdout.reconfigure(line_buffering=True)


MIN_PLAUSIBLE_ENTROPY = 3.0  # see _is_plausible


def _is_plausible(ppl, entropy):
    """GPT2-based Gen. PPL is easily fooled by degenerate/trivial output (e.g. a
    mostly-untrained or collapsed checkpoint emitting near-empty, very short, or
    repetitive generations) into reporting an artificially LOW (spuriously "great")
    score -- confirmed repeatedly in this project's own history (e.g. OWT step ~4k-6k
    readings of PPL≈1.7-1.9 from pure word-salad repetition). A fixed PPL floor
    (previously 10.0) is NOT a reliable filter once the model genuinely improves past
    it -- confirmed checkpoints at step 136k-156k score PPL≈8-9.7 with NO degeneration
    (zero empty outputs at 1000-sample scale, entropy~4.4-4.5). Mean token entropy is
    the more robust signal: degenerate/repetitive output collapses entropy to ~0.3-1.8,
    while every genuinely healthy checkpoint observed so far (even the best ones) stays
    >=4.4. Require entropy > MIN_PLAUSIBLE_ENTROPY instead of a PPL floor.
    """
    return ppl is not None and entropy is not None and entropy > MIN_PLAUSIBLE_ENTROPY


def _seed_best_ppl(config):
    """Best-so-far Gen. PPL (lower is better) from `sampling_configs[0]`'s existing
    `metrics.jsonl`, so resuming/continuing training doesn't treat a prior run's
    already-strong checkpoints as if they never happened (best_ppl starting at +inf
    would make the very next eval round trivially "best" otherwise). Returns +inf if
    not applicable (no block mode, no prior history, or online_eval off). Filters out
    implausibly-low (degenerate-output) readings -- see _is_plausible -- so the real
    training-progress history (not a collapse artifact) sets the bar `_maybe_save_best`
    must beat.
    """
    if not (config.use_block_revelation and config.online_eval and config.sampling_configs):
        return float("inf")
    sc = config.sampling_configs[0]
    name = _build_run_name(
        sc.sampling_method, sc.num_sampling_steps[0], sc.cfgs[0],
        sc.self_cond_cfg_scales[0], sc.time_schedule, getattr(sc, "sde_gamma", 0.0),
        suffix="block_uncond" if config.eval_data_path is None else "block_cond",
    )
    metrics_path = os.path.join(config.output_dir, name, "metrics.jsonl")
    if not os.path.isfile(metrics_path):
        return float("inf")
    best = float("inf")
    with open(metrics_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                entry = json.loads(line)
            except Exception:
                continue
            if not (isinstance(entry, dict) and "ppl" in entry and "mean_entropy" in entry):
                continue
            if not _is_plausible(entry["ppl"], entry["mean_entropy"]):
                continue
            best = min(best, float(entry["ppl"]))
    return best


def _seed_best_bleu(config):
    """Best-so-far score (higher is better) from `sampling_configs[0]`'s existing
    `metrics.jsonl`, for conditional (reference-available) tasks -- the counterpart of
    `_seed_best_ppl`. Which metric field is read is config.eval_primary_metric-driven
    ("bleu" by default, matching WMT14's existing behavior; "rougeL" etc. for
    summarization tasks like XSum, where BLEU is not the standard metric). Unlike Gen.
    PPL, these are directly scored against ground-truth references, so degenerate/empty
    output can't score artificially high (it scores ~0) -- no plausibility filter is
    needed here. Returns -inf if not applicable (no block mode, no prior history,
    online_eval off, or the configured metric field was never recorded -- i.e. this is
    an unconditional task).
    """
    if not (config.use_block_revelation and config.online_eval and config.sampling_configs):
        return float("-inf")
    metric_key = getattr(config, "eval_primary_metric", "bleu")
    sc = config.sampling_configs[0]
    name = _build_run_name(
        sc.sampling_method, sc.num_sampling_steps[0], sc.cfgs[0],
        sc.self_cond_cfg_scales[0], sc.time_schedule, getattr(sc, "sde_gamma", 0.0),
        suffix="block_uncond" if config.eval_data_path is None else "block_cond",
    )
    metrics_path = os.path.join(config.output_dir, name, "metrics.jsonl")
    if not os.path.isfile(metrics_path):
        return float("-inf")
    best = float("-inf")
    with open(metrics_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                entry = json.loads(line)
            except Exception:
                continue
            if not (isinstance(entry, dict) and metric_key in entry):
                continue
            best = max(best, float(entry[metric_key]))
    return best


def _log_reproducibility_header(config):
    """Phase 0 reproducibility logging (docs/owt_collapse_root_cause_findings.md's
    follow-up spec): git SHA + dirty status, effective config (as loaded, including any
    --config_override applied), and the PRNG seed, all logged BEFORE any training
    happens so a run's exact code+config state is reconstructible from its log alone.
    Read-only (git status/diff, no mutation); never raises -- a git failure (e.g. this
    checkout isn't a repo, or git isn't installed) degrades to a logged warning, not a
    crashed training run.
    """
    log_for_0("=" * 60)
    log_for_0("Reproducibility header")
    log_for_0("=" * 60)
    try:
        repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True, stderr=subprocess.DEVNULL,
        ).strip()
        dirty_files = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=repo_dir, text=True, stderr=subprocess.DEVNULL,
        ).strip()
        log_for_0(f"Git SHA: {sha}")
        if dirty_files:
            log_for_0(f"Git status: DIRTY ({len(dirty_files.splitlines())} changed paths):")
            for line in dirty_files.splitlines():
                log_for_0(f"  {line}")
        else:
            log_for_0("Git status: clean")
    except Exception as e:
        log_for_0(f"Git reproducibility info unavailable ({type(e).__name__}: {e})")

    log_for_0(f"PRNG seed: {config.seed}")
    log_for_0(f"Resume path: {config.resume}")
    log_for_0(f"Warm-start checkpoint: {config.warm_start_checkpoint}")
    effective_config = {k: getattr(config, k) for k in dir(config) if not k.startswith("_")}
    # yaml.dump chokes on non-primitive values (e.g. SamplingConfig objects); stringify
    # anything it can't represent natively rather than dropping fields silently.
    def _safe(v):
        if isinstance(v, (int, float, str, bool, type(None))):
            return v
        if isinstance(v, (list, tuple)):
            return [_safe(x) for x in v]
        if isinstance(v, dict):
            return {str(k): _safe(x) for k, x in v.items()}
        return str(v)
    effective_config = {k: _safe(v) for k, v in effective_config.items()}
    log_for_0("Effective config (as loaded, overrides applied):")
    log_for_0(yaml.dump(effective_config, default_flow_style=False, sort_keys=True))
    log_for_0("=" * 60)


def _validate_block_next_loss_weight(config):
    """Reject misconfigurations of the OWT-only opt-in next-committed-block-weighted
    flow loss (config.block_next_loss_weight) before training starts, rather than
    letting train_step.py silently no-op or crash deep in a pmap trace. A 0.0 value
    (the default, every existing config) is always accepted without restriction --
    this validation only engages once a run actually opts in.
    """
    lam = float(getattr(config, "block_next_loss_weight", 0.0))
    if lam == 0.0:
        return
    if not (0.0 <= lam < 1.0):
        raise ValueError(f"block_next_loss_weight must be in [0, 1), got {lam}")
    if not config.use_block_revelation:
        raise ValueError(
            "block_next_loss_weight > 0 requires use_block_revelation=True "
            "(no committed/active round boundary exists otherwise)"
        )
    if config.use_staggered_noise:
        raise ValueError(
            "block_next_loss_weight > 0 is incompatible with use_staggered_noise=True "
            "(no discrete per-round committed/active boundary exists in that path)"
        )
    is_owt = "openwebtext" in (config.data_path or "").lower()
    if not is_owt:
        raise ValueError(
            "block_next_loss_weight > 0 is OWT-only (data_path must contain "
            f"'openwebtext'); got data_path={config.data_path!r}. This guard exists so "
            "LM1B/WMT14/XSum configs can never accidentally pick up this option."
        )


def _validate_prefix_corrupt_prob(config):
    """Reject misconfigurations of the OWT-only opt-in committed-prefix corruption
    (config.prefix_corrupt_prob) and its target-isolation fix
    (config.prefix_corrupt_preserve_active_targets) before training starts. A 0.0
    prefix_corrupt_prob (the default, every existing config) is always accepted
    without restriction.
    """
    prob = float(getattr(config, "prefix_corrupt_prob", 0.0))
    preserve_active_targets = bool(getattr(config, "prefix_corrupt_preserve_active_targets", False))
    if prob == 0.0:
        if preserve_active_targets:
            raise ValueError(
                "prefix_corrupt_preserve_active_targets=True has no effect (and is "
                "rejected rather than silently ignored) when prefix_corrupt_prob is "
                "0.0 -- there is no committed-prefix corruption to isolate targets from."
            )
        return
    if not (0.0 <= prob <= 1.0):
        raise ValueError(f"prefix_corrupt_prob must be in [0, 1], got {prob}")
    if not config.use_block_revelation:
        raise ValueError(
            "prefix_corrupt_prob > 0 requires use_block_revelation=True "
            "(no committed target prefix exists otherwise)"
        )
    if config.use_staggered_noise:
        raise ValueError(
            "prefix_corrupt_prob > 0 is incompatible with use_staggered_noise=True "
            "(no discrete per-round committed/active boundary exists in that path)"
        )
    is_owt = "openwebtext" in (config.data_path or "").lower()
    if not is_owt:
        raise ValueError(
            "prefix_corrupt_prob > 0 is OWT-only (data_path must contain "
            f"'openwebtext'); got data_path={config.data_path!r}."
        )


def _validate_block_train_legacy_attention(config):
    """Reject misconfigurations of the OWT-only opt-in training-attention ablation
    (config.block_train_legacy_attention) before training starts. False (the default,
    every existing config) is always accepted without restriction -- this validation
    only engages once a run actually opts in. Mirrors the same preconditions already
    enforced for block_next_loss_weight/prefix_corrupt_prob (both OWT-only, both
    requiring use_block_revelation=True and not use_staggered_noise), since this flag
    touches the exact same role_clean_mask mechanism those features' validators guard.
    """
    if not bool(getattr(config, "block_train_legacy_attention", False)):
        return
    if not config.use_block_revelation:
        raise ValueError(
            "block_train_legacy_attention=True requires use_block_revelation=True "
            "(no committed/active role split -- Fix C -- exists otherwise)"
        )
    if config.use_staggered_noise:
        raise ValueError(
            "block_train_legacy_attention=True is incompatible with "
            "use_staggered_noise=True (no discrete per-round committed/active role "
            "split exists in that path -- role_clean_mask is already always None there)"
        )
    is_owt = "openwebtext" in (config.data_path or "").lower()
    if not is_owt:
        raise ValueError(
            "block_train_legacy_attention=True is OWT-only (data_path must contain "
            f"'openwebtext'); got data_path={config.data_path!r}. This guard exists so "
            "LM1B/WMT14/XSum configs can never accidentally pick up this option."
        )


def _validate_lr_schedule_horizon(config):
    """Reject misconfigurations of the opt-in LR-schedule horizon fix
    (config.lr_schedule_respect_max_train_steps) before training starts. False (the
    default, every existing config) is always accepted without restriction -- this
    validation only engages once a run actually opts in.
    """
    if not bool(getattr(config, "lr_schedule_respect_max_train_steps", False)):
        return
    if config.max_train_steps is None:
        raise ValueError(
            "lr_schedule_respect_max_train_steps=True has no effect (and is rejected "
            "rather than silently ignored) when max_train_steps is unset -- there is "
            "no explicit horizon to respect."
        )
    if config.max_train_steps <= 0:
        raise ValueError(f"max_train_steps must be > 0, got {config.max_train_steps}")


def _validate_block_attention_mode(config):
    """Reject misconfigurations of the OWT-only opt-in true block-causal attention
    ablation (config.block_attention_mode) before training starts. "legacy" (the
    default, every existing config) is always accepted without restriction -- this
    validation only engages once a run actually opts in. See
    docs/block_causal_attention_audit.md and configs/config.py's docstring.
    """
    mode = getattr(config, "block_attention_mode", "legacy")
    valid_modes = ("legacy", "block_causal_denoiser", "block_causal_both")
    if mode not in valid_modes:
        raise ValueError(f"block_attention_mode must be one of {valid_modes}, got {mode!r}")
    if mode == "legacy":
        return
    if not config.use_block_revelation:
        raise ValueError(
            f"block_attention_mode={mode!r} requires use_block_revelation=True "
            "(no committed/active split -- Fix C -- exists otherwise)"
        )
    if config.use_staggered_noise:
        raise ValueError(
            f"block_attention_mode={mode!r} is incompatible with use_staggered_noise=True "
            "(no discrete per-round committed/active role split exists in that path)"
        )
    if bool(getattr(config, "block_train_legacy_attention", False)):
        raise ValueError(
            f"block_attention_mode={mode!r} is incompatible with "
            "block_train_legacy_attention=True -- block-causal masking is a refinement "
            "on top of Fix C's clean/active role mask, which that flag disables entirely."
        )
    is_owt = "openwebtext" in (config.data_path or "").lower()
    if not is_owt:
        raise ValueError(
            f"block_attention_mode={mode!r} is OWT-only (data_path must contain "
            f"'openwebtext'); got data_path={config.data_path!r}. This guard exists so "
            "LM1B/WMT14/XSum configs can never accidentally pick up this option."
        )


def parse_args():
    parser = argparse.ArgumentParser(description="Train ELF Diffusion Model (JAX).")
    parser.add_argument("--config", type=str, default=None, help="Path to a YAML config file to override defaults.")
    parser.add_argument(
        "--config_override", action="append", default=[],
        help="Override config values (field_name=value). Can be specified multiple times.",
    )
    return parser.parse_args()


# ============================================
# Main Training Loop
# ============================================
def run_training(config):
    _validate_block_next_loss_weight(config)
    _validate_prefix_corrupt_prob(config)
    _validate_block_train_legacy_attention(config)
    _validate_block_attention_mode(config)
    _validate_lr_schedule_horizon(config)
    _log_reproducibility_header(config)

    # Print configuration
    log_for_0("=" * 60)
    log_for_0("ELF Diffusion Model Training (JAX/Flax)")
    log_for_0("=" * 60)
    log_for_0(f"Model: {config.model}")
    log_for_0(f"Encoder Model: {config.encoder_model_name}")
    log_for_0(f"Encoder Checkpoint: {config.encoder_checkpoint}")
    log_for_0(f"Data: {config.data_path}")
    log_for_0(f"Max sequence length: {config.max_length}")
    log_for_0(f"Output dir: {config.output_dir}")
    log_for_0(f"HF Repo ID: {config.hf_repo_id}")
    log_for_0(f"Batch size per device: {config.batch_size}")
    log_for_0(f"Number of epochs: {config.epochs}")
    log_for_0(f"JAX devices: {jax.device_count()}")
    log_for_0(f"JAX backend: {jax.default_backend()}")
    log_for_0("=" * 60)

    # Initialize wandb
    if config.use_wandb and jax.process_index() == 0:
        wandb_config = {k: getattr(config, k) for k in dir(config) if not k.startswith("_")}
        wandb_tags = config.wandb_tag.split(",") if config.wandb_tag else None
        wandb.init(
            project=config.wandb_project, entity=config.wandb_entity,
            name=config.wandb_run_name, id=config.wandb_run_name, resume=config.wandb_resume,
            tags=wandb_tags, config=wandb_config, dir="/tmp",
            settings=wandb.Settings(start_method="thread"),
        )
        resume_suffix = f" (resume={config.wandb_resume}, id={config.wandb_run_name})"
        log_for_0(f"Wandb initialized: {wandb.run.url}{resume_suffix}")

    rng = jax.random.PRNGKey(config.seed)

    log_for_0("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_name or config.encoder_model_name)
    pad_token_id = get_pad_token_id(tokenizer, config.pad_token)
    log_for_0(f"Using {'EOS' if config.pad_token == 'eos' else 'PAD'} token for padding: {pad_token_id}")

    train_dataset, eval_dataset = load_dataset(config)

    # ============================================
    # Load frozen encoder
    # ============================================
    # Always instantiate the model to get d_model (architecture) and model.apply (static arg).
    log_for_0(f"Loading Encoder config: {config.encoder_model_name}...")
    encoder_config, encoder_model, _ = get_encoder(config.encoder_model_name, jnp.float32)

    encoder_params = load_encoder_checkpoint(config.encoder_checkpoint)
    log_for_0("Encoder weights loaded.")
    encoder_params = jax_utils.replicate(encoder_params)
    log_for_0(f"Encoder d_model: {encoder_config.d_model}")

    # ============================================
    # Create ELF Model
    # ============================================
    log_for_0(f"Creating {config.model} model...")
    model_fn = ELF_models[config.model]
    rng, init_rng, dropout_rng = jax.random.split(rng, 3)

    # Dummy inputs for initialization (2x dim if self_cond_prob > 0 to init self_cond_proj layer)
    max_length = config.max_length
    input_dim = 2 * encoder_config.d_model if config.self_cond_prob > 0 else encoder_config.d_model
    dummy_x = jnp.ones((1, max_length, input_dim))
    dummy_t = jnp.ones((1,))
    dummy_self_cond_cfg_scale = jnp.ones((1,)) if config.num_self_cond_cfg_tokens > 0 else None
    log_for_0(f"Dummy shapes: x={dummy_x.shape}, t={dummy_t.shape}")

    # Use the full tokenizer length for CE heads; tokenizer.vocab_size can exclude
    # added special tokens that still appear in tokenized Qwen targets.
    try:
        vocab_size = len(tokenizer)
    except TypeError:
        vocab_size = tokenizer.vocab_size
    log_for_0(f"Tokenizer vocab: CE head={vocab_size}")
    config.vocab_size = vocab_size
    model = model_fn(
        text_encoder_dim=encoder_config.d_model, max_length=max_length,
        attn_drop=config.attn_dropout, proj_drop=config.proj_dropout,
        num_time_tokens=config.num_time_tokens,
        num_self_cond_cfg_tokens=config.num_self_cond_cfg_tokens,
        vocab_size=vocab_size,
        num_model_mode_tokens=config.num_model_mode_tokens,
        bottleneck_dim=config.bottleneck_dim,
    )

    log_for_0("Initializing ELF model...")
    init_args = dict(
        x=dummy_x, t=dummy_t, deterministic=True,
        self_cond_cfg_scale=dummy_self_cond_cfg_scale,
    )
    if config.use_block_revelation and config.use_staggered_noise:
        # Must trace the t_pos branch at init time so pos_t_embedder's params exist
        # before train_step's apply_fn calls pass a real t_pos (see modules/model.py).
        init_args["t_pos"] = jnp.ones((1, max_length))
    elf_params = model.init(init_rng, **init_args)
    log_for_0("\n" + model.tabulate(init_rng, **init_args))
    total_params = sum(x.size for x in jax.tree_util.tree_leaves(elf_params))
    log_for_0(f"ELF parameters: {total_params:,}")

    num_devices = jax.device_count()
    num_local_devices = jax.local_device_count()
    num_hosts = jax.process_count()

    if config.global_batch_size is not None:
        log_for_0(f"Using global batch size: {config.global_batch_size}")
        total_batch_size = config.global_batch_size
        local_batch_size = total_batch_size // num_hosts
        config.batch_size = local_batch_size
    elif config.batch_size is not None:
        log_for_0(f"Using batch size per device: {config.batch_size}")
        total_batch_size = config.batch_size * num_devices
        local_batch_size = config.batch_size * num_local_devices
        config.global_batch_size = total_batch_size
    else:
        raise ValueError("Either global_batch_size or batch_size must be specified")

    steps_per_epoch = len(train_dataset) // total_batch_size
    num_train_steps = compute_effective_train_microsteps(
        steps_per_epoch, config.epochs, config.max_train_steps,
        respect_max_train_steps=getattr(config, "lr_schedule_respect_max_train_steps", False),
    )
    if config.warmup_steps >= 0:
        num_warmup_steps = config.warmup_steps
    elif config.warmup_epochs is not None:
        num_warmup_steps = int(config.warmup_epochs * steps_per_epoch)
    else:
        num_warmup_steps = 0

    # Gradient accumulation: LR schedule is parameterized in optimizer steps
    grad_accum_steps = config.grad_accum_steps
    num_optimizer_steps = num_train_steps // grad_accum_steps
    num_warmup_optimizer_steps = num_warmup_steps // grad_accum_steps

    # Effective learning rate (scaled with effective batch size, including grad accum)
    if config.lr is None or config.lr <= 0:
        if config.lr is not None:
            log_for_0(f"Configured lr={config.lr} is non-positive; recomputing from blr={config.blr}")
        config.lr = config.blr * (total_batch_size * grad_accum_steps) / 256

    log_for_0(
        f"Hosts={num_hosts}, local_devices={num_local_devices}, total_devices={num_devices} | "
        f"batch local={local_batch_size}, total={total_batch_size} | "
        f"steps/epoch={steps_per_epoch}, total_train={num_train_steps}, warmup={num_warmup_steps}, lr={config.lr:.2e}"
    )
    if grad_accum_steps > 1:
        log_for_0(
            f"Grad accum={grad_accum_steps}, effective batch={total_batch_size * grad_accum_steps}, "
            f"optimizer steps={num_optimizer_steps}"
        )

    lr_schedule = create_learning_rate_fn(
        num_train_steps=num_optimizer_steps, num_warmup_steps=num_warmup_optimizer_steps,
        learning_rate=config.lr, schedule=config.lr_schedule, min_lr=config.min_lr,
    )
    optimizer = get_optimizer(config, lr_schedule, grad_accum_steps=grad_accum_steps)
    state = TrainState.create(
        apply_fn=model.apply, params=elf_params["params"], tx=optimizer,
        dropout_rng=dropout_rng, ema_params1=copy.deepcopy(elf_params["params"]),
    )
    total_trainable = sum(x.size for x in jax.tree_util.tree_leaves(state.params))
    log_for_0(f"Total trainable parameters: {total_trainable:,}")

    # Auto-resume: if no explicit resume path, check output_dir for existing checkpoints
    # (see utils.checkpoint_utils.resolve_auto_resume -- a genuinely new/unique
    # output_dir, which every ablation config in this project uses, never auto-resumes;
    # this only engages when continuing a run whose output_dir already has checkpoints).
    config.resume, auto_ckpt = resolve_auto_resume(config.resume, config.output_dir)
    if auto_ckpt:
        log_for_0(f"Auto-resuming from {auto_ckpt}")

    # Warm-start: seed params/ema_params1 from a pretrained checkpoint (different
    # objective/run) as INITIALIZATION only -- step/epoch/opt_state stay fresh. Only
    # applies when this run hasn't started yet (no resume found above); once a
    # checkpoint exists in output_dir, auto-resume takes over and this is skipped.
    if config.warm_start_checkpoint and not config.resume:
        try:
            warm_state, _ = load_checkpoint(config.warm_start_checkpoint, state)
            state = state.replace(
                params=warm_state.params, ema_params1=warm_state.ema_params1,
            )
            log_for_0(f"Warm-started params/ema_params1 from {config.warm_start_checkpoint}")
        except Exception as e:
            log_for_0(f"Error loading warm-start checkpoint: {e}")
            log_for_0("Continuing training from random initialization")

    start_epoch, resume_step = 0, 0
    resume_epoch_fractional = 0.0  # Fractional epoch for save-point tracking
    if config.resume:
        try:
            ckpt_path = config.resume
            if "checkpoint_" not in ckpt_path:
                ckpt_path = find_latest_checkpoint(ckpt_path) or ckpt_path
            state, resume_step = load_checkpoint(ckpt_path, state)
            resume_epoch_fractional = float(state.epoch)
            start_epoch = int(state.epoch)
            log_for_0(f"Resumed from step {resume_step} (epoch {resume_epoch_fractional:.2f})")
        except Exception as e:
            log_for_0(f"Error loading checkpoint: {e}")
            log_for_0("Continuing training from scratch")

    log_for_0(
        "Checkpoint/optimizer-state provenance: "
        f"starting_step={resume_step}, "
        f"params/ema_source={'resume:' + config.resume if config.resume else ('warm_start:' + str(config.warm_start_checkpoint) if config.warm_start_checkpoint else 'random_init')}, "
        f"opt_state={'resumed' if config.resume else 'fresh (warm-start never carries opt_state)'}"
    )

    state = jax_utils.replicate(state)
    p_train_step = jax.pmap(
        partial(train_step, encoder_apply_fn=encoder_model.apply, config=config),
        axis_name="batch", donate_argnums=(0,),
    )

    os.makedirs(config.output_dir, exist_ok=True)

    config_dict = {
        k: ([vars(sc) for sc in v] if isinstance(v, list) and v and isinstance(v[0], SamplingConfig) else v)
        for k, v in vars(config).items()
    }
    config_path = os.path.join(config.output_dir, 'config.yml')
    with open(config_path, 'w') as f:
        yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)
    log_for_0(f"Config saved to {config_path}")

    # Block-revelation training samples one random round k~Uniform(0,K_i) per example
    # (utils.block_utils.sample_block_round), which over-represents round 0 from short
    # examples (small K_i) when examples are otherwise drawn uniformly. Oversampling
    # examples proportional to K_i here exactly cancels that bias (see
    # compute_block_round_counts's docstring).
    sample_weights = None
    if config.use_block_revelation:
        round_counts = compute_block_round_counts(
            train_dataset, config.block_size, config.max_length, config.max_input_length,
        )
        sample_weights = round_counts.astype(np.float64)
        log_for_0(
            f"Block-round reweighting enabled: mean K_i={round_counts.mean():.2f}, "
            f"max K_i={round_counts.max()}"
        )

    train_dataloader = get_dataloader(
        train_dataset, batch_size=local_batch_size, shuffle=True,
        num_workers=config.num_workers, drop_last=True,
        max_seq_length=config.max_length, pad_token_id=pad_token_id,
        max_input_seq_length=config.max_input_length,
        sample_weights=sample_weights,
    )

    # ============================================
    # Checkpoint and Evaluation Schedule (Epoch-based)
    # ============================================
    log_for_0("\n" + "=" * 60)
    log_for_0("Checkpoint and Evaluation Schedule")
    log_for_0("=" * 60)
    log_for_0(
        f"Steps/epoch={steps_per_epoch}, epochs={config.epochs}, total={steps_per_epoch * config.epochs} | "
        f"save every {config.save_freq} epoch(s), eval every {config.eval_freq} epoch(s)"
    )

    if config.sampling_configs_path:
        config.sampling_configs = load_sampling_configs(config.sampling_configs_path)
    log_for_0(f"Sampling configs: {len(config.sampling_configs)} config(s)")

    # ============================================
    # Training Loop
    # ============================================
    log_for_0("\n" + "=" * 60)
    log_for_0("Starting Training")
    log_for_0("=" * 60)

    if resume_step > 0:
        global_step = resume_step
        # Skip already-processed batches within the current epoch on resume
        steps_to_skip_in_epoch = resume_step - start_epoch * steps_per_epoch
    else:
        global_step = start_epoch * steps_per_epoch
        steps_to_skip_in_epoch = 0

    last_log_step = global_step
    train_metrics = []
    last_log_time = time.time()

    # Track last save point for fractional save_freq; use fractional epoch from
    # checkpoint to avoid re-saving immediately after resume.
    last_save_epoch = resume_epoch_fractional if resume_step > 0 else float(start_epoch)
    # Fix D (bonus finding): eval_freq had no fractional/intra-epoch branch at all --
    # only the end-of-epoch `eval_freq >= 1` check below existed, so every LM1B config
    # in this project (which all use a fractional eval_freq like 0.021124, meaning
    # "every ~10000 steps") silently NEVER triggered periodic in-training generation,
    # since `current_epoch % eval_freq` with eval_freq < 1 never satisfies `>= 1`. Mirror
    # save_freq's existing fractional handling so fractional eval_freq actually fires.
    last_eval_epoch = resume_epoch_fractional if resume_step > 0 else float(start_epoch)
    # Best-checkpoint tracking: seeded from this output_dir's existing periodic-eval
    # history (if any), not +inf, so continuing/resuming training doesn't treat a
    # prior run's already-strong checkpoints as beaten by the first new eval round.
    best_ppl = _seed_best_ppl(config)
    if best_ppl < float("inf"):
        log_for_0(f"Best-checkpoint tracking seeded from existing history: best_ppl={best_ppl:.4f}")
    eval_primary_metric = getattr(config, "eval_primary_metric", "bleu")
    best_bleu = _seed_best_bleu(config)
    if best_bleu > float("-inf"):
        log_for_0(
            f"Best-checkpoint tracking seeded from existing history: "
            f"best_{eval_primary_metric}={best_bleu:.4f}"
        )

    def _maybe_save_best(state, step, ppl, entropy, bleu=None):
        nonlocal best_ppl, best_bleu
        # Conditional tasks (BLEU or ROUGE, per config.eval_primary_metric): higher is
        # better, no plausibility filter needed -- degenerate/empty output can't score
        # artificially high against ground-truth references (unlike GPT2 Gen. PPL on
        # unconditional tasks).
        if bleu is not None:
            if bleu <= best_bleu:
                return
            best_bleu = bleu
            save_checkpoint(
                state, os.path.join(config.output_dir, "best"), step,
                hf_repo_id=config.hf_repo_id, keep=1,
            )
            log_for_0(f"New best checkpoint at step {step}: {eval_primary_metric}={bleu:.4f}")
            return
        if not _is_plausible(ppl, entropy) or ppl >= best_ppl:
            return
        best_ppl = ppl
        save_checkpoint(
            state, os.path.join(config.output_dir, "best"), step,
            hf_repo_id=config.hf_repo_id, keep=1,
        )
        log_for_0(f"New best checkpoint at step {step}: ppl={ppl:.4f}")

    for epoch in range(start_epoch, config.epochs):
        log_for_0(f"\nEpoch {epoch + 1}/{config.epochs}")

        # Free device buffers from previous epoch before allocating new ones, to avoid
        # transient OOM at epoch boundaries.
        if epoch > start_epoch:
            del train_loader, train_iterator
            train_metrics = []
            jax.clear_caches()

        if hasattr(train_dataloader.sampler, "set_epoch"):
            train_dataloader.sampler.set_epoch(epoch)
        train_iterator = iter(train_dataloader)
        train_loader = prefetch_to_device(train_iterator, size=4)

        initial_pbar = (resume_step - start_epoch * steps_per_epoch) if (epoch == start_epoch and resume_step > 0) else 0
        epoch_pbar = tqdm(
            total=steps_per_epoch, desc=f"Epoch {epoch + 1}", initial=initial_pbar,
            mininterval=1.0, disable=jax.process_index() != 0,
        )

        for step_in_epoch, batch in enumerate(train_loader):
            is_first_step = step_in_epoch == 0 and epoch == start_epoch
            if is_first_step:
                log_for_0("Performing initial training step, this may take longer...")
            # Skip already-processed batches when resuming mid-epoch
            if epoch == start_epoch and step_in_epoch < steps_to_skip_in_epoch:
                continue
            rng, batch_rng = jax.random.split(rng, 2)
            batch = prepare_batch(batch, config, rng=batch_rng)
            batch = {k: v for k, v in batch.items() if isinstance(v, (np.ndarray, jnp.ndarray))}
            batch = shard(batch)
            state, metrics = p_train_step(state, encoder_params, batch=batch)

            # Sync only on first step to measure XLA compilation time;
            # float() on the loss below already forces a device-to-host sync.
            if is_first_step:
                jax.tree_util.tree_map(lambda x: x.block_until_ready(), metrics)
                log_for_0("First training step (XLA compilation + execution) completed...")

            train_metrics.append(metrics)
            global_step += 1
            epoch_pbar.update(1)

            hit_max_train_steps = (
                config.max_train_steps is not None and global_step >= config.max_train_steps
            )
            if hit_max_train_steps:
                log_for_0(f"Reached max_train_steps={config.max_train_steps} at step {global_step} "
                          f"-- stopping cleanly (short pilot run).")
                break

            if global_step % config.log_freq == 0:
                jax.tree_util.tree_map(lambda x: x.block_until_ready(), state.params)
                gathered = get_metrics(train_metrics)
                avg_loss = float(jnp.mean(gathered["loss"]))
                avg_l2_loss = float(jnp.mean(gathered["l2_loss"]))
                avg_ce_loss = float(jnp.mean(gathered["ce_loss"]))
                now = time.time()
                steps_per_sec = (global_step - last_log_step) / max(now - last_log_time, 1e-8)
                current_lr = lr_schedule((global_step - 1) // grad_accum_steps)

                postfix_dict = {
                    "step": f"{global_step}", "loss": f"{avg_loss:.4f}",
                    "l2": f"{avg_l2_loss:.4f}", "ce": f"{avg_ce_loss:.4f}",
                    "sps": f"{steps_per_sec:.1f}", "lr": f"{current_lr:.2e}",
                }
                log_for_0(postfix_dict)
                epoch_pbar.set_postfix(**postfix_dict)

                if jax.process_index() == 0:
                    tqdm.write(
                        f"INFO - engine - Step {global_step}: loss={avg_loss:.4f}, "
                        f"l2={avg_l2_loss:.4f}, ce={avg_ce_loss:.4f}, "
                        f"lr={current_lr:.2e}, steps/sec={steps_per_sec:.2f}"
                    )
                    if config.use_wandb:
                        current_epoch_progress = epoch + (step_in_epoch + 1) / steps_per_epoch
                        try:
                            wandb.log({
                                "train_loss": avg_loss, "train_l2_loss": avg_l2_loss,
                                "train_ce_loss": avg_ce_loss, "lr": current_lr,
                                "epoch": current_epoch_progress, "step": global_step,
                            }, step=global_step)
                        except Exception:
                            pass

                train_metrics = []
                last_log_step = global_step
                last_log_time = now

            # Intra-epoch checkpoint saving (fractional save_freq, e.g., 0.1 epoch)
            if 0 < config.save_freq < 1:
                progress = epoch + (global_step - epoch * steps_per_epoch) / steps_per_epoch
                if progress - last_save_epoch >= config.save_freq:
                    save_checkpoint(
                        state, config.output_dir, global_step, hf_repo_id=config.hf_repo_id,
                        keep=getattr(config, "checkpoint_keep", 10),
                    )
                    log_for_0(f"Saved checkpoint at epoch {progress:.2f} (step {global_step})")
                    last_save_epoch = progress

            # Intra-epoch generation/eval (fractional eval_freq, e.g., 0.021124 epoch
            # == "every ~10000 steps") -- mirrors save_freq's handling above; see the
            # Fix D note at last_eval_epoch's initialization for why this is needed.
            if 0 < config.eval_freq < 1:
                progress = epoch + (global_step - epoch * steps_per_epoch) / steps_per_epoch
                if progress - last_eval_epoch >= config.eval_freq:
                    rng, eval_ppl, eval_entropy, eval_bleu = run_generation(
                        state=state, encoder_params=encoder_params, encoder_apply_fn=encoder_model.apply,
                        eval_dataset=eval_dataset, tokenizer=tokenizer, config=config,
                        rng=rng, local_batch_size=local_batch_size,
                    )
                    last_eval_epoch = progress
                    _maybe_save_best(state, global_step, eval_ppl, eval_entropy, eval_bleu)

        epoch_pbar.close()

        if hit_max_train_steps:
            # Short pilot run stopping early mid-epoch: skip the "epoch completed"
            # bookkeeping below (which would incorrectly mark a partial epoch as done)
            # and fall straight through to the unconditional final save after this loop.
            break

        current_epoch = epoch + 1

        state = jax_utils.replicate(jax_utils.unreplicate(state).replace(epoch=current_epoch))

        if config.save_freq >= 1 and current_epoch % config.save_freq == 0:
            save_checkpoint(
                state, config.output_dir, global_step, hf_repo_id=config.hf_repo_id,
                keep=getattr(config, "checkpoint_keep", 10),
            )
            log_for_0(f"Saved checkpoint at epoch {current_epoch} (step {global_step})")

        if config.eval_freq >= 1 and current_epoch % config.eval_freq == 0:
            rng, eval_ppl, eval_entropy, eval_bleu = run_generation(
                state=state, encoder_params=encoder_params, encoder_apply_fn=encoder_model.apply,
                eval_dataset=eval_dataset, tokenizer=tokenizer, config=config,
                rng=rng, local_batch_size=local_batch_size,
            )
            _maybe_save_best(state, global_step, eval_ppl, eval_entropy, eval_bleu)
            last_log_step = global_step
            last_log_time = time.time()

    log_for_0("\n" + "=" * 60)
    log_for_0("Final Generation")
    log_for_0("=" * 60)
    save_checkpoint(
        state, config.output_dir, global_step, hf_repo_id=config.hf_repo_id,
        keep=getattr(config, "checkpoint_keep", 10),
    )
    log_for_0(f"Final checkpoint saved to {config.output_dir}")
    if config.use_wandb and jax.process_index() == 0:
        wandb.finish()


def main():
    """CLI entry point: parse args, load config, then run training."""
    args = parse_args()
    config = load_config_from_yaml(args.config)
    if args.config_override:
        config = apply_config_overrides(config, args.config_override)
        log_for_0(f"Applied {len(args.config_override)} config override(s)")
    run_training(config)


if __name__ == "__main__":
    main()
