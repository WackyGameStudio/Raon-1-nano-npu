"""Empirical Benchmark: Role Prompting vs Declarative Task/Schema Prompting on Raon-1-nano (1.53B Active)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import time
from typing import Any
import urllib.error
import urllib.request

THINK_TAG_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
INLINE_TOOL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
STRAY_TOOL_TAG_RE = re.compile(r"</?tool_call>", re.IGNORECASE)

ORDER_ITEMS = ["coffee_beans", "drip_filter", "ceramic_mug"]

TOOL_ORDER_BASIC: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "order_item",
        "description": "카탈로그에서 상품을 주문한다.",
        "parameters": {
            "type": "object",
            "properties": {
                "item_id": {
                    "type": "string",
                    "enum": ORDER_ITEMS,
                    "description": "주문할 상품의 영문 item_id",
                },
                "qty": {"type": "integer", "description": "주문 수량", "default": 1},
            },
            "required": ["item_id"],
        },
    },
}

TOOL_ORDER_RICH: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "order_item",
        "description": (
            "등록된 카탈로그 상품의 실제 주문 요청일 때만 호출한다. "
            "가능 상품: coffee_beans=커피 원두(18000원), drip_filter=드리퍼 종이 필터(6500원), "
            "ceramic_mug=세라믹 보온 머그(24000원). 단순 가격 문의나 미등록 메뉴에는 호출하지 마라."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "item_id": {
                    "type": "string",
                    "enum": ORDER_ITEMS,
                    "description": "영문 item_id (coffee_beans | drip_filter | ceramic_mug)",
                },
                "qty": {"type": "integer", "description": "주문 수량(미명시 시 1)", "default": 1},
            },
            "required": ["item_id"],
        },
    },
}


def call_flm(
    endpoint: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 512,
    temperature: float = 0.0,
    presence_penalty: float = 0.0,
    think: bool = True,
    tools: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "presence_penalty": presence_penalty,
        "think": think,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    t0 = time.perf_counter()
    res: dict[str, Any] = {}
    for attempt in range(3):
        req = urllib.request.Request(
            endpoint,
            data=data,
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                res = json.loads(resp.read().decode("utf-8"))
                break
        except urllib.error.URLError:
            if attempt < 2:
                time.sleep(0.8)
                continue
            raise

    wall_s = round(time.perf_counter() - t0, 3)
    ch = (res.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    usage = res.get("usage") or {}
    raw_content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or "")
    if "<think>" in raw_content and not reasoning:
        tm = THINK_TAG_RE.search(raw_content)
        if tm:
            reasoning = tm.group(1).strip()

    tcs: list[dict[str, Any]] = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        args_raw = fn.get("arguments", {})
        if isinstance(args_raw, str):
            try:
                args = json.loads(args_raw) if args_raw.strip() else {}
            except Exception:
                args = {}
        elif isinstance(args_raw, dict):
            args = args_raw
        else:
            args = {}
        tcs.append({"name": str(fn.get("name") or ""), "arguments": args})

    if not tcs:
        for m in INLINE_TOOL_RE.finditer(raw_content):
            try:
                obj = json.loads(m.group(1))
                tcs.append({"name": str(obj.get("name") or ""), "arguments": obj.get("arguments") or {}})
            except Exception:
                continue

    clean = THINK_TAG_RE.sub("", raw_content)
    clean = INLINE_TOOL_RE.sub("", clean)
    clean = STRAY_TOOL_TAG_RE.sub("", clean).strip()
    ttft_raw = float(usage.get("prefill_duration_ttft") or 0.0)
    ttft_s = round(ttft_raw if ttft_raw >= 0.02 else wall_s, 3)

    return {
        "content": clean,
        "reasoning": reasoning,
        "think_chars": len(reasoning),
        "tool_calls": tcs,
        "finish_reason": str(ch.get("finish_reason") or "stop"),
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "ttft_s": ttft_s,
        "wall_s": wall_s,
    }


def eval_tool_query(qid: str, res: dict[str, Any]) -> tuple[bool, str]:
    tcs = res["tool_calls"]
    txt = res["content"]
    if qid == "Q1":
        ok = (
            len(tcs) == 1
            and tcs[0]["name"] == "order_item"
            and tcs[0]["arguments"].get("item_id") == "coffee_beans"
            and int(tcs[0]["arguments"].get("qty", 0)) == 2
        )
        return ok, f"calls={tcs}"
    if qid == "Q2":
        ok = (
            len(tcs) == 1
            and tcs[0]["name"] == "order_item"
            and tcs[0]["arguments"].get("item_id") == "ceramic_mug"
            and int(tcs[0]["arguments"].get("qty", 1)) == 1
        )
        return ok, f"calls={tcs}"
    if qid == "Q3":
        ok = (
            len(tcs) == 1
            and tcs[0]["name"] == "order_item"
            and tcs[0]["arguments"].get("item_id") == "drip_filter"
            and int(tcs[0]["arguments"].get("qty", 0)) == 3
        )
        return ok, f"calls={tcs}"
    if qid == "Q4":
        ok = len(tcs) == 0
        return ok, f"no_call={ok} calls={tcs} txt={txt[:60]}"
    if qid == "Q5":
        no_call = len(tcs) == 0
        has_price = "18,000" in txt or "18000" in txt
        ok = no_call and has_price
        return ok, f"no_call={no_call} price={has_price} calls={tcs} txt={txt[:60]}"
    return False, ""


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark role prompting vs declarative prompting on Raon-1-nano")
    parser.add_argument("--endpoint", default="http://127.0.0.1:52631/v1/chat/completions")
    parser.add_argument("--model", default="raon1-nano:3.1b")
    parser.add_argument("--out", type=Path, default=Path("artifacts/study_role_prompting_results.json"))
    args = parser.parse_args()

    conditions = [
        {"id": "P0_schema_only", "label": "시스템 없음 (Schema만)", "system": None, "tool": TOOL_ORDER_BASIC},
        {"id": "P1_role_only", "label": "역할만 ('너는 주문 처리 에이전트다.')", "system": "너는 주문 처리 에이전트다.", "tool": TOOL_ORDER_BASIC},
        {
            "id": "P2_current_demo2",
            "label": "기존 방식 (역할+카탈로그+호출지시)",
            "system": (
                "너는 주문 처리 에이전트다. 카탈로그: coffee_beans(커피 원두 18000원), "
                "drip_filter(드리퍼 필터 6500원), ceramic_mug(세라믹 머그 24000원). "
                "사용자 요청에 맞는 `order_item` 도구를 호출한 뒤 짧게 확인하라."
            ),
            "tool": TOOL_ORDER_BASIC,
        },
        {
            "id": "P3_task_no_role",
            "label": "역할 제거 (카탈로그+조건부규칙)",
            "system": (
                "카탈로그: coffee_beans(커피 원두 18000원), drip_filter(드리퍼 필터 6500원), "
                "ceramic_mug(세라믹 머그 24000원).\n"
                "- 목록 상품의 실제 주문 요청일 때만 `order_item`을 호출하라.\n"
                "- 단순 가격 질문이나 목록 외 상품 요청에는 도구를 호출하지 말고 한국어로 답하라."
            ),
            "tool": TOOL_ORDER_BASIC,
        },
        {
            "id": "P4_structured_schema",
            "label": "역할 제거 + XML규칙 + Rich Schema",
            "system": (
                "<rules>\n"
                "- 등록 카탈로그 상품 주문 요청일 때만 order_item 호출\n"
                "- 단순 가격 문의 또는 미등록 상품 요청은 호출 금지 후 한국어 안내\n"
                "- 수량 미명시 시 qty=1\n"
                "</rules>"
            ),
            "tool": TOOL_ORDER_RICH,
        },
    ]

    queries = [
        ("Q1", "커피 원두 2봉 주문해줘"),
        ("Q2", "보온 머그컵 하나 살게"),
        ("Q3", "드리퍼 종이 필터 세 팩 부탁해"),
        ("Q4", "아이스 바닐라 라떼 1잔 주문해줘"),
        ("Q5", "커피 원두 가격이 얼마야?"),
    ]

    tool_results: list[dict[str, Any]] = []
    print("=== TOOL CALLING BENCHMARK (Raon-1-nano 1.53B Active) ===")
    for cond in conditions:
        passes = 0
        rows: list[dict[str, Any]] = []
        for qid, qtext in queries:
            msgs: list[dict[str, Any]] = []
            if cond["system"]:
                msgs.append({"role": "system", "content": cond["system"]})
            msgs.append({"role": "user", "content": qtext})
            res = call_flm(args.endpoint, args.model, msgs, max_tokens=512, temperature=0.0, presence_penalty=0.0, think=True, tools=[cond["tool"]])
            ok, detail = eval_tool_query(qid, res)
            passes += int(ok)
            rows.append(
                {
                    "qid": qid,
                    "query": qtext,
                    "ok": ok,
                    "detail": detail,
                    "prompt_tokens": res["prompt_tokens"],
                    "think_chars": res["think_chars"],
                    "ttft_s": res["ttft_s"],
                    "wall_s": res["wall_s"],
                }
            )
        avg_tok = round(sum(r["prompt_tokens"] for r in rows) / len(rows), 1)
        avg_wall = round(sum(r["wall_s"] for r in rows) / len(rows), 3)
        avg_ttft = round(sum(r["ttft_s"] for r in rows) / len(rows), 3)
        avg_think = round(sum(r["think_chars"] for r in rows) / len(rows), 1)
        summary = {
            "id": cond["id"],
            "label": cond["label"],
            "score": f"{passes}/5",
            "passes": passes,
            "avg_prompt_tokens": avg_tok,
            "avg_think_chars": avg_think,
            "avg_ttft_s": avg_ttft,
            "avg_wall_s": avg_wall,
            "rows": rows,
        }
        tool_results.append(summary)
        print(f"[{cond['id']}] {passes}/5 | prompt={avg_tok} tok | think={avg_think} chars | ttft={avg_ttft}s | wall={avg_wall}s")

    beat_user = "[핵심 요점(Beat)]\n배송이 폭설로 하루 지연되며 2,000원 적립금이 오늘 자동 보상 지급됨"
    style_cases = [
        ("S1_role_only", "너는 조선 궁궐의 정중한 내관이다. 핵심 요점을 빠짐없이 전달하라."),
        ("S2_constraint_only", "어미 규칙: 반드시 '~하옵니다/~이옵니다' 사극 극존칭 어미만 사용하여 1~2문장으로 핵심 요점을 빠짐없이 전달하라."),
        ("S3_role_plus_constraint", "너는 조선 궁궐의 정중한 내관이다. 반드시 '~하옵니다/~이옵니다' 사극 극존칭 어미만 사용하여 1~2문장으로 핵심 요점을 빠짐없이 전달하라."),
    ]
    style_results: list[dict[str, Any]] = []
    print("\n=== TONE / STYLE MINI-COMPARISON (think=False, T=0.75) ===")
    for sid, ssys in style_cases:
        res = call_flm(
            args.endpoint,
            args.model,
            [{"role": "system", "content": ssys}, {"role": "user", "content": beat_user}],
            max_tokens=160,
            temperature=0.75,
            presence_penalty=1.1,
            think=False,
        )
        archaic_ok = bool(re.search(r"(하옵|이옵|옵니다|소서|아뢰)", res["content"]))
        fact_ok = ("2,000" in res["content"] or "2000" in res["content"]) and ("하루" in res["content"] or "지연" in res["content"])
        style_results.append({"id": sid, "archaic_ok": archaic_ok, "fact_ok": fact_ok, "wall_s": res["wall_s"], "content": res["content"]})
        print(f"[{sid}] archaic_ok={archaic_ok} fact_ok={fact_ok} wall={res['wall_s']}s | {res['content']}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"tool_results": tool_results, "style_results": style_results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved results -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
