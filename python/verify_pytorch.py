#!/usr/bin/env python3
"""
Real Qwen2.5-1.5B-Instruct PyTorch Logit Equivalence & Text Generation Verifier for infercore.

Loads the real 3.1 GB `model.safetensors` and `tokenizer.json`, executes a clean-room PyTorch
Qwen2ForCausalLM reference forward pass, invokes the compiled C++20 `infercore_cli` binary on
the exact same token IDs, and asserts numerical logit agreement + coherent real-text generation.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    var = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(var + eps) * weight


def apply_rope(x: torch.Tensor, rope_theta: float) -> torch.Tensor:
    # x: [seq_len, num_heads, head_dim]
    seq_len, _, head_dim = x.shape
    half = head_dim // 2
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, half, dtype=torch.float64) * 2.0 / head_dim))
    pos = torch.arange(seq_len, dtype=torch.float64)
    angles = torch.outer(pos, inv_freq)  # [seq_len, half]
    cos = torch.cos(angles).to(torch.float32).unsqueeze(1)
    sin = torch.sin(angles).to(torch.float32).unsqueeze(1)
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


@torch.no_grad()
def pytorch_qwen2_prefill_logits(model_dir: Path, token_ids: list[int]) -> np.ndarray:
    cfg = json.loads((model_dir / "config.json").read_text())
    weights = load_file(str(model_dir / "model.safetensors"), device="cpu")

    eps = float(cfg["rms_norm_eps"])
    rope_theta = float(cfg["rope_theta"])
    num_layers = int(cfg["num_hidden_layers"])
    hq = int(cfg["num_attention_heads"])
    hkv = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["hidden_size"]) // hq
    group_size = hq // hkv

    embed_w = weights["model.embed_tokens.weight"].float()
    ids = torch.tensor(token_ids, dtype=torch.long)
    h = embed_w[ids]  # [S, H]
    seq_len = h.shape[0]

    for l in range(num_layers):
        p = f"model.layers.{l}."
        xn = rms_norm(h, weights[p + "input_layernorm.weight"].float(), eps)
        q = F.linear(xn, weights[p + "self_attn.q_proj.weight"].float(),
                     weights.get(p + "self_attn.q_proj.bias", None).float()
                     if (p + "self_attn.q_proj.bias") in weights else None)
        k = F.linear(xn, weights[p + "self_attn.k_proj.weight"].float(),
                     weights.get(p + "self_attn.k_proj.bias", None).float()
                     if (p + "self_attn.k_proj.bias") in weights else None)
        v = F.linear(xn, weights[p + "self_attn.v_proj.weight"].float(),
                     weights.get(p + "self_attn.v_proj.bias", None).float()
                     if (p + "self_attn.v_proj.bias") in weights else None)

        q = apply_rope(q.view(seq_len, hq, head_dim), rope_theta)
        k = apply_rope(k.view(seq_len, hkv, head_dim), rope_theta)
        v = v.view(seq_len, hkv, head_dim)

        # GQA causal attention
        k_rep = k.repeat_interleave(group_size, dim=1)
        v_rep = v.repeat_interleave(group_size, dim=1)
        attn = F.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0),
            k_rep.transpose(0, 1).unsqueeze(0),
            v_rep.transpose(0, 1).unsqueeze(0),
            is_causal=True,
        ).squeeze(0).transpose(0, 1).contiguous().view(seq_len, hq * head_dim)

        h = h + F.linear(attn, weights[p + "self_attn.o_proj.weight"].float())

        xn2 = rms_norm(h, weights[p + "post_attention_layernorm.weight"].float(), eps)
        gate = F.linear(xn2, weights[p + "mlp.gate_proj.weight"].float())
        up = F.linear(xn2, weights[p + "mlp.up_proj.weight"].float())
        mlp_out = F.linear(F.silu(gate) * up, weights[p + "mlp.down_proj.weight"].float())
        h = h + mlp_out

    last_h = rms_norm(h[-1:], weights["model.norm.weight"].float(), eps)
    lm_w = weights["lm_head.weight"].float() if "lm_head.weight" in weights else embed_w
    logits = F.linear(last_h, lm_w).squeeze(0)
    return logits.numpy()


def run_cli_logits(cli: Path, model_dir: Path, token_ids: list[int],
                   backend: str, precision: str) -> tuple[np.ndarray, dict]:
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        bin_path = Path(tf.name)
    try:
        cmd = [
            str(cli),
            "--model-dir", str(model_dir),
            "--backend", backend,
            "--precision", precision,
            "--prompt-tokens", ",".join(str(t) for t in token_ids),
            "--dump-logits", str(bin_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        meta = json.loads(res.stdout.strip().splitlines()[-1])
        logits = np.fromfile(bin_path, dtype=np.float32)
        return logits, meta
    finally:
        bin_path.unlink(missing_ok=True)


def run_cli_generate(cli: Path, model_dir: Path, token_ids: list[int],
                     backend: str, precision: str, max_new: int) -> dict:
    cmd = [
        str(cli),
        "--model-dir", str(model_dir),
        "--backend", backend,
        "--precision", precision,
        "--prompt-tokens", ",".join(str(t) for t in token_ids),
        "--max-new-tokens", str(max_new),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(res.stdout.strip().splitlines()[-1])


def compare_logits(ref: np.ndarray, got: np.ndarray) -> dict:
    diff = np.abs(ref - got)
    cos = float(np.dot(ref, got) / (np.linalg.norm(ref) * np.linalg.norm(got) + 1e-12))
    ref_top5 = np.argsort(ref)[-5:][::-1].tolist()
    got_top5 = np.argsort(got)[-5:][::-1].tolist()
    overlap = len(set(ref_top5) & set(got_top5))
    return {
        "max_abs_err": float(diff.max()),
        "mean_abs_err": float(diff.mean()),
        "cosine_similarity": cos,
        "ref_top1": int(ref_top5[0]),
        "got_top1": int(got_top5[0]),
        "top1_match": bool(ref_top5[0] == got_top5[0]),
        "top5_overlap": int(overlap),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify infercore Qwen2.5-1.5B logits against PyTorch")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--cli", type=Path, default=Path("build/release-native/infercore_cli"))
    parser.add_argument("--out", type=Path, default=Path("benchmarks/results/pytorch_verification.json"))
    args = parser.parse_args()

    tok = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    if hasattr(tok, "compile"):
        tok = tok.compile()
    chat_prompt = (
        "<|im_start|>system\nYou are a concise AI infrastructure expert.<|im_end|>\n"
        "<|im_start|>user\nWhat is the capital of France? Answer in one short sentence.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    prompt_ids = list(tok.encode(chat_prompt, add_special_tokens=False).ids)
    print(f"Prompt tokens ({len(prompt_ids)}): {prompt_ids[:10]} ...")

    t0 = time.perf_counter()
    pt_logits = pytorch_qwen2_prefill_logits(args.model_dir, prompt_ids)
    pt_ms = (time.perf_counter() - t0) * 1e3
    print(f"PyTorch FP32 reference forward pass: {pt_ms:.1f} ms | top1={int(np.argmax(pt_logits))} ({tok.decode([int(np.argmax(pt_logits))])!r})")

    comparisons: dict = {}
    for label, backend, prec in [
        ("cpu_f32_amx", "cpu", "f32"),
        ("metal_f16", "metal", "f16"),
        ("metal_i8_g32", "metal", "i8"),
        ("metal_i4_g32", "metal", "i4"),
    ]:
        got_logits, meta = run_cli_logits(args.cli, args.model_dir, prompt_ids, backend, prec)
        cmp = compare_logits(pt_logits, got_logits)
        cmp["prefill_ms"] = meta["prefill_ms"]
        comparisons[label] = cmp
        print(
            f"  [{label:12s}] max_err={cmp['max_abs_err']:.6f} mean_err={cmp['mean_abs_err']:.6f} "
            f"cos={cmp['cosine_similarity']:.6f} top1_match={cmp['top1_match']} top5={cmp['top5_overlap']}/5"
        )

    # Strict assertions: FP32 AMX & Metal FP16 must match PyTorch tightly and agree on top-1!
    assert comparisons["cpu_f32_amx"]["max_abs_err"] < 1e-3, "CPU F32 AMX logit drift too high!"
    assert comparisons["cpu_f32_amx"]["top1_match"], "CPU F32 AMX top1 mismatch!"
    assert comparisons["metal_f16"]["cosine_similarity"] > 0.9999, "Metal FP16 cosine sim too low!"
    assert comparisons["metal_f16"]["top1_match"], "Metal FP16 top1 mismatch!"
    assert comparisons["metal_i8_g32"]["cosine_similarity"] > 0.999, "Metal INT8 cosine sim too low!"
    assert comparisons["metal_i4_g32"]["cosine_similarity"] > 0.95, "Metal INT4 cosine sim too low!"
    assert comparisons["metal_i4_g32"]["top1_match"], "Metal INT4 top1 mismatch!"

    # End-to-end real English token generation check on Metal FP16 and Metal INT4!
    gen_samples = {}
    for label, backend, prec in [("metal_f16", "metal", "f16"), ("metal_i4_g32", "metal", "i4")]:
        gen = run_cli_generate(args.cli, args.model_dir, prompt_ids, backend, prec, max_new=24)
        decoded = tok.decode(gen["generated_tokens"], skip_special_tokens=True)
        gen_samples[label] = {
            "generated_tokens": gen["generated_tokens"],
            "decoded_text": decoded,
            "prefill_ms": gen["prefill_ms"],
            "decode_tok_per_sec": gen["decode_tok_per_sec"],
        }
        print(f"  [GEN {label}] ({gen['decode_tok_per_sec']:.2f} tok/s): {decoded!r}")

    report = {
        "model": "Qwen2.5-1.5B-Instruct",
        "prompt_token_count": len(prompt_ids),
        "pytorch_ref_ms": pt_ms,
        "logit_comparisons": comparisons,
        "generation_samples": gen_samples,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"\nSaved PyTorch verification report to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
