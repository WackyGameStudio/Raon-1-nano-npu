"""Generate PyTorch reference oracle layer dumps and greedy sanity output for KRAFTON/Raon-1-nano."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def tensor_stats(arr: np.ndarray) -> dict[str, Any]:
    finite = bool(np.isfinite(arr).all())
    return {
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "finite": finite,
        "min": float(np.min(arr)) if finite else None,
        "max": float(np.max(arr)) if finite else None,
        "mean": float(np.mean(arr)) if finite else None,
        "rms": float(np.sqrt(np.mean(arr.astype(np.float64) ** 2))) if finite else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=Path("models/Raon-1-nano"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/oracle"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--skip-generate", action="store_true")
    args = parser.parse_args()

    model_dir = args.model_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    torch_dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16
    if args.device == "cuda" and not torch.cuda.is_available():
        print("ERROR: --device cuda requested but CUDA is unavailable", file=sys.stderr)
        return 1

    print(f"Loading model from {model_dir} (device={args.device}, dtype={args.dtype})...")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        dtype=torch_dtype,
        trust_remote_code=True,
    )
    model.eval()
    if args.device == "cuda":
        model.to("cuda")

    messages = [
        {
            "role": "user",
            "content": "AMD Ryzen AI NPU에서 소형 언어 모델을 실행할 때의 장점 두 가지를 간단히 설명해 주세요.",
        }
    ]
    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    inputs = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
    input_ids = inputs["input_ids"].to(model.device)
    print(f"Prompt tokens: {input_ids.shape[1]}")

    captured: dict[str, np.ndarray] = {}

    def save_hook(name: str):
        def _hook(_mod, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            captured[name] = t.detach().float().cpu().numpy()

        return _hook

    hooks = [
        model.model.embed_tokens.register_forward_hook(save_hook("embed_tokens")),
        model.model.per_layer_inputs.register_forward_hook(save_hook("per_layer_inputs")),
        model.model.layers[0].register_forward_hook(save_hook("layer_0_rda")),
        model.model.layers[3].register_forward_hook(save_hook("layer_3_mla")),
        model.model.layers[11].register_forward_hook(save_hook("layer_11_mla")),
        model.model.layers[23].register_forward_hook(save_hook("layer_23_mla")),
        model.model.norm.register_forward_hook(save_hook("final_norm")),
    ]

    with torch.no_grad():
        outputs = model(input_ids=input_ids, use_cache=False)

    for h in hooks:
        h.remove()

    last_logits = outputs.logits[0, -1].detach().float().cpu().numpy()
    top_vals, top_ids = torch.topk(outputs.logits[0, -1].float(), k=16)
    top_tokens = [
        {
            "id": int(tid),
            "token": tokenizer.decode([int(tid)]),
            "logit": float(val),
        }
        for tid, val in zip(top_ids.tolist(), top_vals.tolist())
    ]

    npz_path = out_dir / f"oracle_{args.dtype}.npz"
    np.savez(
        npz_path,
        input_ids=input_ids.cpu().numpy(),
        last_logits=last_logits,
        **captured,
    )

    generated_text = None
    generated_ids: list[int] = []
    if not args.skip_generate and args.max_new_tokens > 0:
        print(f"Running explicit-cache greedy sanity generation (max_new_tokens={args.max_new_tokens})...")
        eos_ids = set(
            model.config.eos_token_id
            if isinstance(model.config.eos_token_id, list)
            else [model.config.eos_token_id]
        )
        with torch.no_grad():
            # Pass past_key_values explicitly to avoid transformers>=5.20 GenerationMixin cache kwarg drift.
            step_out = model(input_ids=input_ids, use_cache=True)
            past_kv = step_out.past_key_values
            next_id = int(torch.argmax(step_out.logits[0, -1].float()).item())
            generated_ids.append(next_id)
            for _ in range(args.max_new_tokens - 1):
                if next_id in eos_ids:
                    break
                cur_input = torch.tensor([[next_id]], dtype=torch.long, device=model.device)
                step_out = model(input_ids=cur_input, past_key_values=past_kv, use_cache=True)
                past_kv = step_out.past_key_values
                next_id = int(torch.argmax(step_out.logits[0, -1].float()).item())
                generated_ids.append(next_id)
        generated_text = tokenizer.decode(generated_ids, skip_special_tokens=False)
        print(f"Generated ({len(generated_ids)} tokens): {generated_text!r}")

    summary = {
        "device": args.device,
        "dtype": args.dtype,
        "prompt_text": prompt_text,
        "prompt_token_count": int(input_ids.shape[1]),
        "input_ids": input_ids[0].tolist(),
        "layers": {k: tensor_stats(v) for k, v in captured.items()},
        "last_logits_stats": tensor_stats(last_logits),
        "top_16_next_tokens": top_tokens,
        "greedy_generated_ids": generated_ids,
        "greedy_generated_text": generated_text,
    }
    summary_path = out_dir / f"summary_{args.dtype}.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    all_finite = all(v["finite"] for v in summary["layers"].values()) and summary["last_logits_stats"]["finite"]
    print(f"Saved {npz_path} and {summary_path} (all_finite={all_finite})")
    return 0 if all_finite else 2


if __name__ == "__main__":
    raise SystemExit(main())
