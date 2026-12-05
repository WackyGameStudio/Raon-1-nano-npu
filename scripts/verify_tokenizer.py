"""Verify 100% token ID parity between direct tokenizers (Rust/tokenizers-cpp)
and HuggingFace AutoTokenizer for KRAFTON/Raon-1-nano.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tokenizers import Tokenizer
from transformers import AutoTokenizer


def build_test_cases(hf_tok) -> list[tuple[str, str]]:
    cases: list[tuple[str, str]] = [
        (
            "korean_prose",
            "안녕하세요. 크래프톤 라온-1-나노 모델을 AMD Ryzen AI NPU에 포팅하고 있습니다. "
            "한국어 조사와 띄어쓰기, 쉼표(,) 및 마침표(.) 처리가 정확해야 합니다.",
        ),
        (
            "mixed_ko_en_tech",
            "Raon Delta Attention(RDA)은 16헤드 head_dim=128 구조이며, "
            "NoPE Gated MLA는 6.75 KiB/토큰 잠재 KV 캐시를 사용합니다. "
            "4-스트림 Raon-mHC와 PLE(256차원)를 검증합니다.",
        ),
        (
            "code_and_numbers",
            "def route(x: float) -> int:\n"
            "    # 1234567890 -> 0xFF, 3.141592\n"
            "    return int(x * 16.0) if x >= -5.0 else 0\n",
        ),
        (
            "special_tokens_inline",
            "<|im_start|>user\n테스트<|im_end|>\n<|im_start|>assistant\n<think>\n생각 중\n</think>\n\n답변<|im_end|>",
        ),
        (
            "tool_call_xml",
            "<tool_call>\n<function=get_weather>\n<parameter=city>\n서울\n</parameter>\n</function>\n</tool_call>",
        ),
    ]

    messages = [
        {"role": "system", "content": "You are a helpful AI assistant."},
        {"role": "user", "content": "Ryzen AI NPU의 장점을 2가지 설명하고 필요하면 도구를 호출하세요."},
    ]
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup_npu_spec",
                "description": "Look up AMD Ryzen AI NPU specifications.",
                "parameters": {
                    "type": "object",
                    "properties": {"chip": {"type": "string"}},
                    "required": ["chip"],
                },
            },
        }
    ]

    rendered_think = hf_tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    rendered_nothink = hf_tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    rendered_tools = hf_tok.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    cases.append(("chat_template_think", rendered_think))
    cases.append(("chat_template_nothink", rendered_nothink))
    cases.append(("chat_template_tools", rendered_tools))
    return cases


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=Path("models/Raon-1-nano"))
    args = parser.parse_args()

    model_dir = args.model_dir.resolve()
    tokenizer_json = model_dir / "tokenizer.json"
    gen_cfg_path = model_dir / "generation_config.json"
    if not tokenizer_json.exists():
        print(f"ERROR: Missing {tokenizer_json}", file=sys.stderr)
        return 1

    raw_tok = Tokenizer.from_file(str(tokenizer_json))
    hf_tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)

    print(f"Loaded tokenizer from: {model_dir}")
    print(f"Vocab size (raw tokenizers): {raw_tok.get_vocab_size()}")
    print(f"Vocab size (HF AutoTokenizer): {len(hf_tok)}")

    special_checks = {
        "<|im_start|>": hf_tok.convert_tokens_to_ids("<|im_start|>"),
        "<|im_end|>": hf_tok.convert_tokens_to_ids("<|im_end|>"),
        "<think>": hf_tok.convert_tokens_to_ids("<think>"),
        "</think>": hf_tok.convert_tokens_to_ids("</think>"),
        "<tool_call>": hf_tok.convert_tokens_to_ids("<tool_call>"),
        "</tool_call>": hf_tok.convert_tokens_to_ids("</tool_call>"),
    }
    print("Special token IDs:")
    for tok_str, hf_id in special_checks.items():
        raw_id = raw_tok.token_to_id(tok_str)
        status = "OK" if raw_id == hf_id else f"MISMATCH (raw={raw_id}, hf={hf_id})"
        print(f"  {tok_str:<16} -> id={hf_id} [{status}]")
        if raw_id != hf_id:
            return 2

    if gen_cfg_path.exists():
        gen_cfg = json.loads(gen_cfg_path.read_text(encoding="utf-8"))
        print(
            f"generation_config.json -> eos_token_id={gen_cfg.get('eos_token_id')}, "
            f"pad_token_id={gen_cfg.get('pad_token_id')}, "
            f"temperature={gen_cfg.get('temperature')}, "
            f"presence_penalty={gen_cfg.get('presence_penalty')}"
        )

    failures = 0
    for name, text in build_test_cases(hf_tok):
        raw_ids = raw_tok.encode(text, add_special_tokens=False).ids
        hf_ids = hf_tok.encode(text, add_special_tokens=False)
        raw_dec = raw_tok.decode(raw_ids, skip_special_tokens=False)
        hf_dec = hf_tok.decode(hf_ids, skip_special_tokens=False)
        if raw_ids != hf_ids:
            failures += 1
            print(f"[FAIL] {name}: len(raw)={len(raw_ids)} vs len(hf)={len(hf_ids)}")
        elif raw_dec != hf_dec:
            failures += 1
            print(f"[FAIL] {name}: decoded text mismatch")
        else:
            print(f"[PASS] {name}: {len(raw_ids)} tokens, 100% ID & decode parity")

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
