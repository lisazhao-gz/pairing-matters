#!/usr/bin/env python3
"""Compute KV-cache memory and the max context a given VRAM budget can hold.

This reads the model's actual config.json (local path or HF id) so you don't
rely on remembered architecture numbers. It answers two questions:
  1. How many bytes of KV cache does one token cost?
  2. Given N GPUs of M GB each (minus weights + overhead), what's the longest
     single-sequence context the KV pool can hold? And how many concurrent
     sequences at the full model length?

NOTE: this is a *sanity-check estimate*. The ground truth is what vLLM prints
at startup: "GPU KV cache size: <X> tokens" and "Maximum concurrency for
<max_model_len> tokens per request: <C>x". Always trust the vLLM log over this.

Usage:
  python scripts/kv_cache_calc.py --model Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8 \
      --gpus 8 --gpu-gb 80 --weight-gb-total 32 --kv-dtype fp16 --reserve-frac 0.10
"""
from __future__ import annotations

import argparse
import json
import os
import sys

DTYPE_BYTES = {"fp16": 2, "bf16": 2, "fp8": 1, "int8": 1, "fp32": 4}


def load_config(model: str) -> dict:
    # local dir?
    p = os.path.join(model, "config.json")
    if os.path.isfile(p):
        return json.load(open(p))
    if os.path.isfile(model):
        return json.load(open(model))
    try:
        from huggingface_hub import hf_hub_download
        cfg = hf_hub_download(repo_id=model, filename="config.json")
        return json.load(open(cfg))
    except Exception as e:  # noqa: BLE001
        sys.exit(f"Could not load config for {model}: {e}\n"
                 "Pass a local model directory containing config.json instead.")


def arch(cfg: dict) -> dict:
    # MoE configs nest the text config sometimes; handle a couple of shapes.
    c = cfg.get("text_config", cfg)
    num_layers = c.get("num_hidden_layers")
    # Hybrid-attention models (Qwen3-Next/3.6 lineage) allocate paged KV only
    # for the full-attention layers; linear/mamba layers keep a small
    # per-sequence constant state instead. Counting all layers overestimates
    # KV ~4x on these checkpoints.
    layer_types = c.get("layer_types")
    if layer_types:
        full = sum(1 for t in layer_types if t == "full_attention")
        if 0 < full < num_layers:
            print(f"  [hybrid] {full}/{num_layers} full-attention layers; "
                  "KV sized for those only (linear-attn state not modeled)")
            num_layers = full
    num_kv_heads = c.get("num_key_value_heads", c.get("num_attention_heads"))
    head_dim = c.get("head_dim")
    if head_dim is None:
        head_dim = c["hidden_size"] // c["num_attention_heads"]
    # MLA (DeepSeek/GLM-4.7-Flash lineage): the cache holds ONE compressed
    # latent per layer (kv_lora_rank + rope dims), not per-head K/V pairs.
    # Model it as kv_mult=1, one "head" of that latent width.
    kv_mult = 2
    if c.get("kv_lora_rank"):
        print(f"  [mla] kv_lora_rank={c['kv_lora_rank']} "
              f"rope_dim={c.get('qk_rope_head_dim', 0)}; latent cache, no K/V pair")
        kv_mult = 1
        num_kv_heads = 1
        head_dim = c["kv_lora_rank"] + (c.get("qk_rope_head_dim") or 0)
    max_pos = c.get("max_position_embeddings")
    return {
        "num_layers": num_layers,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "kv_mult": kv_mult,
        "max_position_embeddings": max_pos,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--gpus", type=int, default=8)
    ap.add_argument("--gpu-gb", type=float, default=80.0, help="VRAM per GPU (A100-80G = 80)")
    ap.add_argument("--gpu-mem-util", type=float, default=0.90,
                    help="vLLM --gpu-memory-utilization")
    ap.add_argument("--weight-gb-total", type=float, required=True,
                    help="total weight bytes across all GPUs (FP8 ~= params GB; BF16 ~= 2x params)")
    ap.add_argument("--activation-gb-per-gpu", type=float, default=2.0,
                    help="rough non-KV working memory reserve per GPU")
    ap.add_argument("--kv-dtype", choices=list(DTYPE_BYTES), default="fp16")
    ap.add_argument("--cpu-offload-gb-per-gpu", type=float, default=0.0,
                    help="weights pushed to CPU via --cpu-offload-gb (frees VRAM for KV)")
    args = ap.parse_args()

    cfg = load_config(args.model)
    a = arch(cfg)
    if not all(a[k] for k in ("num_layers", "num_kv_heads", "head_dim")):
        sys.exit(f"Incomplete arch from config: {a}")

    kv_bytes_per_token = (
        a.get("kv_mult", 2) * a["num_layers"] * a["num_kv_heads"] * a["head_dim"]
        * DTYPE_BYTES[args.kv_dtype]
    )

    total_vram = args.gpus * args.gpu_gb * args.gpu_mem_util
    # weights resident on GPU after offload
    weights_on_gpu = max(args.weight_gb_total - args.cpu_offload_gb_per_gpu * args.gpus, 0)
    activations = args.activation_gb_per_gpu * args.gpus
    kv_pool_gb = total_vram - weights_on_gpu - activations
    kv_pool_bytes = kv_pool_gb * (1024 ** 3)

    if kv_pool_bytes <= 0:
        sys.exit(f"No room for KV cache: pool = {kv_pool_gb:.1f} GB. "
                 "Offload more weights or add GPUs.")

    total_tokens = int(kv_pool_bytes // kv_bytes_per_token)
    native_max = a["max_position_embeddings"] or 0

    print(f"model: {args.model}")
    print(f"  layers={a['num_layers']}  kv_heads={a['num_kv_heads']}  "
          f"head_dim={a['head_dim']}  native_max_pos={native_max}")
    print(f"  KV bytes/token ({args.kv_dtype}) = {kv_bytes_per_token:,} "
          f"({kv_bytes_per_token/1024:.1f} KiB)")
    print(f"  usable VRAM (util {args.gpu_mem_util}) = {total_vram:.1f} GB across {args.gpus} GPU(s)")
    print(f"  weights on GPU = {weights_on_gpu:.1f} GB,  activation reserve = {activations:.1f} GB")
    print(f"  => KV pool = {kv_pool_gb:.1f} GB  ->  {total_tokens:,} cached tokens total")
    if native_max:
        conc = total_tokens // native_max
        print(f"  at full context ({native_max:,} tok): "
              f"{'CANNOT fit even one sequence' if conc == 0 else f'~{conc} concurrent sequence(s)'}")
        if conc == 0:
            need = native_max * kv_bytes_per_token / (1024 ** 3)
            print(f"     one full-length sequence needs {need:.1f} GB of KV cache alone")
    print("\nReminder: trust vLLM's startup log ('GPU KV cache size: N tokens') over this estimate.")


if __name__ == "__main__":
    main()
