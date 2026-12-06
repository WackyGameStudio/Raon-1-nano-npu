"""Evaluate local NPU Raon-1-nano (Q4NX via FLM) on non-Judge public benchmarks."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import re
import sys
import time
from typing import Any
import urllib.error
import urllib.request

OFFICIAL_BF16_SCORES: dict[str, dict[str, Any]] = {
    "haerae": {"name": "HAE-RAE 1.1 (ko)", "bf16": 44.2, "metric": "accuracy"},
    "click": {"name": "CLIcK (ko)", "bf16": 65.2, "metric": "accuracy"},
    "kmmlu_redux": {"name": "KMMLU-Redux (ko)", "bf16": 50.9, "metric": "accuracy"},
    "mmlu_redux": {"name": "MMLU-Redux (en)", "bf16": 81.1, "metric": "accuracy"},
    "ifbench": {"name": "IFBench (en)", "bf16": 75.9, "metric": "prompt_strict_acc"},
}

LETTERS = "ABCDE"
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


@dataclass
class EvalItem:
    item_id: str
    benchmark: str
    category: str
    prompt: str
    gold: str | None = None
    valid_letters: str = "ABCD"
    ifbench_prompt: str | None = None
    instruction_id_list: list[str] | None = None
    kwargs: list[dict[str, Any]] | None = None


def stratified_sample(
    items: list[EvalItem], limit: int, seed: int
) -> list[EvalItem]:
    """Deterministic proportional stratified sample across categories."""
    if limit <= 0 or limit >= len(items):
        return items

    rng = random.Random(seed)
    by_cat: dict[str, list[EvalItem]] = defaultdict(list)
    for item in items:
        by_cat[item.category].append(item)

    cats = sorted(by_cat.keys())
    for cat in cats:
        rng.shuffle(by_cat[cat])

    total = len(items)
    quotas: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    assigned = 0
    for cat in cats:
        exact = limit * len(by_cat[cat]) / total
        q = int(exact)
        if q == 0 and len(by_cat[cat]) > 0 and limit >= len(cats):
            q = 1
        quotas[cat] = min(q, len(by_cat[cat]))
        assigned += quotas[cat]
        remainders.append((exact - quotas[cat], cat))

    while assigned > limit:
        for _, cat in sorted(remainders):
            if assigned <= limit:
                break
            if quotas[cat] > 0:
                quotas[cat] -= 1
                assigned -= 1

    while assigned < limit:
        progressed = False
        for _, cat in sorted(remainders, reverse=True):
            if assigned >= limit:
                break
            if quotas[cat] < len(by_cat[cat]):
                quotas[cat] += 1
                assigned += 1
                progressed = True
        if not progressed:
            break

    sampled: list[EvalItem] = []
    for cat in cats:
        sampled.extend(by_cat[cat][: quotas[cat]])
    rng.shuffle(sampled)
    return sampled


def load_haerae(limit: int, seed: int) -> list[EvalItem]:
    from datasets import get_dataset_config_names, load_dataset
    from datasets.utils.logging import set_verbosity_error

    set_verbosity_error()

    # 11 multiple-choice subsets (exclude generative word-unscrambling denoising sets)
    mc_configs = [
        cfg
        for cfg in sorted(get_dataset_config_names("HAERAE-HUB/HAE_RAE_BENCH_1.1"))
        if cfg not in ("lyrics_denoising", "proverbs_denoising")
    ]
    items: list[EvalItem] = []
    suffix = "\n\n가장 적절한 선택지의 기호 하나를 마지막 줄에 \\boxed{A} 형식으로 답하세요."

    for cfg in mc_configs:
        ds = load_dataset("HAERAE-HUB/HAE_RAE_BENCH_1.1", cfg, split="test")
        for idx, row in enumerate(ds):
            query = str(row["query"]).strip()
            if query.endswith("### 정답:"):
                query = query[: -len("### 정답:")].strip()
            gold = str(row["answer"]).strip().strip("()").upper()
            if gold not in LETTERS:
                raise ValueError(f"HAE-RAE unexpected answer {row['answer']!r} in {cfg}[{idx}]")
            items.append(
                EvalItem(
                    item_id=f"haerae:{cfg}:{idx}",
                    benchmark="haerae",
                    category=cfg,
                    prompt=query + suffix,
                    gold=gold,
                    valid_letters=LETTERS,
                )
            )
    return stratified_sample(items, limit, seed)


def load_click(limit: int, seed: int) -> list[EvalItem]:
    from datasets import load_dataset

    ds = load_dataset("EunsuKim/CLIcK", split="train")
    items: list[EvalItem] = []
    suffix = "\n\n가장 적절한 선택지의 기호 하나를 마지막 줄에 \\boxed{A} 형식으로 답하세요."

    for idx, row in enumerate(ds):
        choices = [str(c) for c in row["choices"]]
        ans = str(row["answer"])
        if ans in choices:
            gold_idx = choices.index(ans)
        else:
            stripped = [c.strip() for c in choices]
            if ans.strip() not in stripped:
                raise ValueError(f"CLIcK answer {ans!r} not in choices {choices!r} at {idx}")
            gold_idx = stripped.index(ans.strip())

        valid = LETTERS[: len(choices)]
        gold = LETTERS[gold_idx]
        item_id = str(row.get("id", f"click_{idx}"))
        cat = item_id.rsplit("_", 1)[0] if "_" in item_id else "click"

        parts: list[str] = []
        para = str(row.get("paragraph") or "").strip()
        if para:
            parts.append(f"[지문]\n{para}")
        parts.append(str(row["question"]).strip())
        opts_lines = "\n".join(f"({LETTERS[i]}) {c}" for i, c in enumerate(choices))
        parts.append(f"선택지:\n{opts_lines}")

        items.append(
            EvalItem(
                item_id=f"click:{item_id}:{idx}",
                benchmark="click",
                category=cat,
                prompt="\n\n".join(parts) + suffix,
                gold=gold,
                valid_letters=valid,
            )
        )
    return stratified_sample(items, limit, seed)


def load_kmmlu_redux(limit: int, seed: int) -> list[EvalItem]:
    from datasets import load_dataset

    ds = load_dataset("gsjang/KMMLU_Redux_MC", "all", split="test")
    items: list[EvalItem] = []
    suffix = "\n\n가장 적절한 선택지의 기호 하나를 마지막 줄에 \\boxed{A} 형식으로 답하세요."

    for idx, row in enumerate(ds):
        ans_num = int(row["answer"])
        if ans_num not in (1, 2, 3, 4):
            raise ValueError(f"KMMLU-Redux expected 1..4 answer, got {ans_num!r} at {idx}")
        gold = LETTERS[ans_num - 1]
        q = str(row["question"]).strip()
        opts = "\n".join(f"({letter}) {row[letter]}" for letter in "ABCD")
        items.append(
            EvalItem(
                item_id=f"kmmlu_redux:{idx}",
                benchmark="kmmlu_redux",
                category="all",
                prompt=f"{q}\n\n{opts}{suffix}",
                gold=gold,
                valid_letters="ABCD",
            )
        )

    if limit > 0 and limit < len(items):
        rng = random.Random(seed)
        shuffled = list(items)
        rng.shuffle(shuffled)
        return shuffled[:limit]
    return items


def load_mmlu_redux(limit: int, seed: int) -> list[EvalItem]:
    from datasets import get_dataset_config_names, load_dataset
    from datasets.utils.logging import set_verbosity_error

    set_verbosity_error()

    configs = sorted(get_dataset_config_names("edinburgh-dawg/mmlu-redux-2.0"))
    items: list[EvalItem] = []
    suffix = "\n\nChoose the single best option and write only its letter in \\boxed{A} format on the last line."

    for cfg in configs:
        ds = load_dataset("edinburgh-dawg/mmlu-redux-2.0", cfg, split="test")
        for idx, row in enumerate(ds):
            err_type = str(row.get("error_type", "ok")).strip()
            if err_type == "ok":
                gold_idx = int(row["answer"])
                if gold_idx not in (0, 1, 2, 3):
                    continue
                gold = LETTERS[gold_idx]
            elif err_type == "wrong_groundtruth":
                ca = str(row.get("correct_answer", "")).strip().upper()
                if ca in ("0", "1", "2", "3"):
                    gold = LETTERS[int(ca)]
                elif ca in ("A", "B", "C", "D"):
                    gold = ca
                else:
                    continue
            else:
                continue

            choices = [str(c) for c in row["choices"]]
            if len(choices) != 4:
                continue
            opts = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(choices))
            q = str(row["question"]).strip()
            items.append(
                EvalItem(
                    item_id=f"mmlu_redux:{cfg}:{idx}",
                    benchmark="mmlu_redux",
                    category=cfg,
                    prompt=f"{q}\n\n{opts}{suffix}",
                    gold=gold,
                    valid_letters="ABCD",
                )
            )
    return stratified_sample(items, limit, seed)


def load_ifbench(limit: int, ifbench_repo: Path) -> list[EvalItem]:
    import ifbench

    repo_str = str(ifbench_repo.resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    import evaluation_lib

    inputs = evaluation_lib.read_prompt_list(ifbench.data_path())
    items: list[EvalItem] = []
    for inp in inputs:
        cleaned_kwargs = [
            {k: v for k, v in kw.items() if v is not None}
            for kw in inp.kwargs
        ]
        items.append(
            EvalItem(
                item_id=f"ifbench:{inp.key}",
                benchmark="ifbench",
                category="ifbench",
                prompt=inp.prompt,
                ifbench_prompt=inp.prompt,
                instruction_id_list=list(inp.instruction_id_list),
                kwargs=cleaned_kwargs,
            )
        )
    if limit > 0 and limit < len(items):
        return items[:limit]
    return items


def strip_think_tags(text: str) -> str:
    return THINK_BLOCK_RE.sub("", text).strip()


def extract_mcq_answer(
    content: str, reasoning: str, valid_letters: str
) -> tuple[str | None, str]:
    """Extract A..E option letter cleanly from final answer (reasoning only if empty)."""
    letter_cls = f"[{valid_letters}]"
    clean_content = strip_think_tags(content or "")

    def _search_text(text: str, prefix: str) -> tuple[str | None, str]:
        boxed = re.findall(rf"\\boxed\{{\s*\(?({letter_cls})\)?\s*\}}", text, re.IGNORECASE)
        if boxed:
            return boxed[-1].upper(), f"{prefix}_boxed"

        explicit = re.findall(
            rf"(?:정답|최종\s*답|답|Final\s*Answer|Answer)\s*(?:은|는|이|:|：)?\s*[\*\`\s]*\(?\s*({letter_cls})\s*\)?[\*\`\s\.\)]*",
            text,
            re.IGNORECASE,
        )
        if explicit:
            return explicit[-1].upper(), f"{prefix}_explicit"

        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        for ln in reversed(lines[-3:]):
            m = re.match(rf"^[\*\`\s]*\(?({letter_cls})\)?[\.\)\*\`\s]*$", ln, re.IGNORECASE)
            if m:
                return m.group(1).upper(), f"{prefix}_standalone"
            m2 = re.search(rf"\(({letter_cls})\)\s*[\.\*]*$", ln, re.IGNORECASE)
            if m2:
                return m2.group(1).upper(), f"{prefix}_tail_paren"
        return None, "unparsed"

    if clean_content:
        pred, src = _search_text(clean_content, "content")
        if pred is not None:
            return pred, src
        lines = [ln.strip() for ln in clean_content.splitlines() if ln.strip()]
        if lines:
            m = re.search(rf"\b({letter_cls})\b[\.\)]?\s*$", lines[-1], re.IGNORECASE)
            if m:
                return m.group(1).upper(), "content_last_token"
        return None, "unparsed"

    if reasoning:
        pred, src = _search_text(reasoning, "reasoning_fallback")
        if pred is not None:
            return pred, src
    return None, "empty_content"


def wilson_ci_95(correct: int, total: int) -> tuple[float, float]:
    """Return 95% Wilson confidence interval in percentage points."""
    if total <= 0:
        return 0.0, 0.0
    z = 1.959963984540054
    p = correct / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0)


def call_flm_chat(
    endpoint: str,
    model: str,
    prompt: str | None = None,
    max_tokens: int = 2048,
    temperature: float = 0.1,
    presence_penalty: float | None = None,
    timeout: float = 300.0,
    repeat_last_n: int | None = None,
    think: bool | None = None,
    messages: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    msg_list = messages if messages is not None else [{"role": "user", "content": prompt or ""}]
    payload: dict[str, Any] = {
        "model": model,
        "messages": msg_list,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if presence_penalty is not None:
        payload["presence_penalty"] = presence_penalty
    if repeat_last_n is not None:
        payload["repeat_last_n"] = repeat_last_n
    if think is not None:
        payload["think"] = think

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )

    last_err: Exception | None = None
    for attempt in range(3):
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                elapsed = time.perf_counter() - t0
                data = json.loads(resp.read().decode("utf-8"))
                data["_elapsed_s"] = elapsed
                return data
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_err = exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"FLM request failed after 3 attempts: {last_err}")


def load_existing_records(jsonl_path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if not jsonl_path.is_file():
        return records
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            records[rec["id"]] = rec
    return records


def score_ifbench(
    items: list[EvalItem],
    records_by_id: dict[str, dict[str, Any]],
    out_dir: Path,
    ifbench_repo: Path,
) -> dict[str, Any]:
    repo_str = str(ifbench_repo.resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    import evaluation_lib

    resp_jsonl = out_dir / "ifbench_responses.jsonl"
    prompt_to_response: dict[str, str] = {}
    with resp_jsonl.open("w", encoding="utf-8") as f:
        for item in items:
            rec = records_by_id[item.item_id]
            resp_text = strip_think_tags(str(rec.get("content") or ""))
            prompt_text = item.ifbench_prompt or item.prompt
            prompt_to_response[prompt_text] = resp_text
            stripped = prompt_text.strip()
            if stripped != prompt_text:
                prompt_to_response[stripped] = resp_text
            f.write(
                json.dumps(
                    {"prompt": prompt_text, "response": resp_text},
                    ensure_ascii=False,
                )
                + "\n"
            )

    inputs = [
        evaluation_lib.InputExample(
            key=int(item.item_id.split(":", 1)[1]),
            instruction_id_list=list(item.instruction_id_list or []),
            prompt=item.ifbench_prompt or item.prompt,
            kwargs=[dict(kw) for kw in (item.kwargs or [])],
        )
        for item in items
    ]

    strict_outputs = [
        evaluation_lib.test_instruction_following_strict(inp, prompt_to_response)
        for inp in inputs
    ]
    loose_outputs = [
        evaluation_lib.test_instruction_following_loose(inp, prompt_to_response)
        for inp in inputs
    ]

    evaluation_lib.write_outputs(str(out_dir / "ifbench_eval_strict.jsonl"), strict_outputs)
    evaluation_lib.write_outputs(str(out_dir / "ifbench_eval_loose.jsonl"), loose_outputs)

    def _agg(outputs: list[Any]) -> dict[str, Any]:
        p_ok = sum(1 for o in outputs if o.follow_all_instructions)
        p_tot = len(outputs)
        i_ok = sum(sum(o.follow_instruction_list) for o in outputs)
        i_tot = sum(len(o.follow_instruction_list) for o in outputs)
        return {
            "prompt_correct": p_ok,
            "prompt_total": p_tot,
            "prompt_acc": round(100.0 * p_ok / p_tot, 2) if p_tot else 0.0,
            "inst_correct": i_ok,
            "inst_total": i_tot,
            "inst_acc": round(100.0 * i_ok / i_tot, 2) if i_tot else 0.0,
        }

    return {
        "strict": _agg(strict_outputs),
        "loose": _agg(loose_outputs),
    }


def write_summary_and_report(
    out_dir: Path,
    bench_summaries: dict[str, dict[str, Any]],
    title: str = "Raon-1-nano NPU (Q4NX v3.0.0) Local Benchmark Report",
) -> None:
    summary_path = out_dir / "summary.json"
    merged: dict[str, Any] = {}
    if summary_path.is_file():
        try:
            merged = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            merged = {}
    merged.update(bench_summaries)
    summary_path.write_text(
        json.dumps(merged, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    lines = [
        f"# {title}",
        "",
        "| Benchmark | N | Q4NX NPU (Budget-Forced) | Turn-1 Strict | Official BF16 | Delta (pp) | 95% Wilson CI | Parse Fail | Budget Forced | Avg Decode (tok/s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key in ["haerae", "click", "kmmlu_redux", "mmlu_redux", "ifbench"]:
        if key not in merged:
            continue
        s = merged[key]
        bf16 = s["official_bf16"]
        score = s["score"]
        t1_score = s.get("turn1_strict_score", score)
        delta = score - bf16
        ci_str = (
            f"[{s['ci95_low']:.1f}, {s['ci95_high']:.1f}]"
            if "ci95_low" in s
            else "full set"
        )
        bf_cnt = s.get("budget_forced_count", s.get("truncated", 0))
        lines.append(
            f"| {s['name']} | {s['total']} | **{score:.2f}** | {t1_score:.2f} | {bf16:.1f} | {delta:+.2f} | "
            f"{ci_str} | {s.get('parse_fail', 0)} | {bf_cnt} | {s['avg_decode_tps']:.2f} |"
        )
        if key == "ifbench" and "ifbench_detail" in s:
            d = s["ifbench_detail"]
            lines.append(
                f"| ↳ IFBench Loose / Inst | {s['total']} | "
                f"P-loose {d['loose']['prompt_acc']:.2f} / I-strict {d['strict']['inst_acc']:.2f} / I-loose {d['loose']['inst_acc']:.2f} | "
                f"- | - | - | full set | - | - | - |"
            )

    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_benchmark_items_cached(
    bench_key: str,
    args: argparse.Namespace,
    out_dir: Path,
) -> list[EvalItem]:
    limit = args.ifbench_limit if bench_key == "ifbench" else args.mcq_limit
    cache_path = out_dir / f"_cache_{bench_key}_lim{limit}_seed{args.seed}.json"
    if cache_path.is_file():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        return [EvalItem(**row) for row in raw]

    if bench_key == "haerae":
        items = load_haerae(args.mcq_limit, args.seed)
    elif bench_key == "click":
        items = load_click(args.mcq_limit, args.seed)
    elif bench_key == "kmmlu_redux":
        items = load_kmmlu_redux(args.mcq_limit, args.seed)
    elif bench_key == "mmlu_redux":
        items = load_mmlu_redux(args.mcq_limit, args.seed)
    elif bench_key == "ifbench":
        items = load_ifbench(args.ifbench_limit, args.ifbench_repo)
    else:
        raise ValueError(f"Unknown benchmark: {bench_key}")

    cache_path.write_text(
        json.dumps([asdict(it) for it in items], ensure_ascii=False),
        encoding="utf-8",
    )
    return items


def run_benchmark(
    bench_key: str,
    args: argparse.Namespace,
    out_dir: Path,
) -> dict[str, Any]:
    items = load_benchmark_items_cached(bench_key, args, out_dir)
    if bench_key == "ifbench":
        temp, penalty = 0.1, 1.5
        t1_max_tokens = args.ifbench_max_tokens
    else:
        temp, penalty = args.knowledge_temp, args.knowledge_presence_penalty
        t1_max_tokens = args.max_tokens
    rep_window = -1 if penalty is not None else None

    print(
        f"[{bench_key}] Loaded {len(items)} items (temp={temp}, presence_penalty={penalty}, "
        f"repeat_last_n={rep_window}, max_tokens={t1_max_tokens})",
        flush=True,
    )
    if args.dry_run:
        return {"dry_run": len(items)}

    jsonl_path = out_dir / f"{bench_key}.jsonl"
    existing = load_existing_records(jsonl_path)
    if existing:
        print(
            f"[{bench_key}] Resuming: {sum(1 for it in items if it.item_id in existing)}/{len(items)} cached",
            flush=True,
        )

    t_start = time.perf_counter()
    done_new = 0
    with jsonl_path.open("a", encoding="utf-8") as log_f:
        for idx, item in enumerate(items, start=1):
            if item.item_id in existing:
                continue

            resp = call_flm_chat(
                endpoint=args.endpoint,
                model=args.model,
                prompt=item.prompt,
                max_tokens=t1_max_tokens,
                temperature=temp,
                presence_penalty=penalty,
                timeout=args.timeout,
                repeat_last_n=rep_window,
            )
            choice = resp["choices"][0]
            msg = choice["message"]
            content = str(msg.get("content") or "")
            reasoning = str(msg.get("reasoning_content") or "")
            finish_reason = str(choice.get("finish_reason") or "")
            usage = resp.get("usage", {})

            rec: dict[str, Any] = {
                "id": item.item_id,
                "benchmark": bench_key,
                "category": item.category,
                "finish_reason": finish_reason,
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "prefill_tps": float(usage.get("prefill_speed_tps", 0.0)),
                "decode_tps": float(usage.get("decoding_speed_tps", 0.0)),
                "elapsed_s": round(float(resp.get("_elapsed_s", 0.0)), 3),
                "content": content,
                "reasoning_content": reasoning,
                "budget_forced": False,
            }

            if bench_key != "ifbench":
                t1_pred, t1_src = extract_mcq_answer(content, reasoning, item.valid_letters)
                rec["turn1_pred"] = t1_pred
                rec["turn1_correct"] = t1_pred == item.gold
                rec["turn1_parse_source"] = t1_src
                final_pred, final_src = t1_pred, t1_src

                if finish_reason == "length" and not strip_think_tags(content):
                    t2_instruction = (
                        "Thinking budget reached. Without explanation, output only the single best option letter in \\boxed{A} format."
                        if bench_key == "mmlu_redux"
                        else "시간 제한으로 추론을 종료합니다. 설명 없이 최종 정답 선택지 기호 하나만 \\boxed{A} 형식으로 출력하세요."
                    )
                    t2_messages = [
                        {"role": "user", "content": item.prompt},
                        {"role": "assistant", "content": f"추론 요약:\n{reasoning[-4000:]}"},
                        {"role": "user", "content": t2_instruction},
                    ]
                    t2_resp = call_flm_chat(
                        endpoint=args.endpoint,
                        model=args.model,
                        max_tokens=256,
                        temperature=0.0,
                        presence_penalty=None,
                        timeout=args.timeout,
                        think=False,
                        messages=t2_messages,
                    )
                    t2_content = str(t2_resp["choices"][0]["message"].get("content") or "")
                    t2_pred, t2_src = extract_mcq_answer(t2_content, "", item.valid_letters)
                    rec["budget_forced"] = True
                    rec["turn2_content"] = t2_content
                    rec["turn2_elapsed_s"] = round(float(t2_resp.get("_elapsed_s", 0.0)), 3)
                    if t2_pred is not None:
                        final_pred, final_src = t2_pred, f"turn2_{t2_src}"

                rec["gold"] = item.gold
                rec["pred"] = final_pred
                rec["correct"] = final_pred == item.gold
                rec["parse_source"] = final_src
            else:
                if finish_reason == "length" and not strip_think_tags(content):
                    t2_messages = [
                        {"role": "user", "content": item.prompt},
                        {"role": "assistant", "content": f"Draft notes:\n{reasoning[-4000:]}"},
                        {
                            "role": "user",
                            "content": "Now output ONLY your final response to the original prompt, strictly following every instruction and constraint.",
                        },
                    ]
                    t2_resp = call_flm_chat(
                        endpoint=args.endpoint,
                        model=args.model,
                        max_tokens=1536,
                        temperature=0.1,
                        presence_penalty=1.5,
                        repeat_last_n=-1,
                        timeout=args.timeout,
                        think=False,
                        messages=t2_messages,
                    )
                    t2_content = str(t2_resp["choices"][0]["message"].get("content") or "")
                    rec["budget_forced"] = True
                    rec["turn1_truncated"] = True
                    rec["turn2_elapsed_s"] = round(float(t2_resp.get("_elapsed_s", 0.0)), 3)
                    if strip_think_tags(t2_content):
                        rec["content"] = t2_content

            log_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log_f.flush()
            existing[item.item_id] = rec
            done_new += 1

            if idx % 10 == 0 or idx == len(items):
                done_items = [existing[it.item_id] for it in items if it.item_id in existing]
                avg_dec = sum(r["decode_tps"] for r in done_items) / len(done_items)
                avg_el = (time.perf_counter() - t_start) / max(done_new, 1)
                rem_min = avg_el * (len(items) - len(done_items)) / 60.0
                bf_cnt = sum(1 for r in done_items if r.get("budget_forced"))
                if bench_key != "ifbench":
                    c = sum(1 for r in done_items if r.get("correct"))
                    c1 = sum(1 for r in done_items if r.get("turn1_correct", r.get("correct")))
                    pf = sum(1 for r in done_items if r.get("pred") is None)
                    print(
                        f"[{bench_key} {len(done_items)}/{len(items)}] "
                        f"acc={100.0*c/len(done_items):.2f}% ({c}/{len(done_items)}) "
                        f"t1={100.0*c1/len(done_items):.2f}% parse_fail={pf} bf={bf_cnt} "
                        f"avg_decode={avg_dec:.2f} tok/s eta={rem_min:.1f}m",
                        flush=True,
                    )
                else:
                    tr = sum(1 for r in done_items if r.get("finish_reason") == "length")
                    print(
                        f"[{bench_key} {len(done_items)}/{len(items)}] "
                        f"t1_trunc={tr} bf={bf_cnt} avg_decode={avg_dec:.2f} tok/s eta={rem_min:.1f}m",
                        flush=True,
                    )

    records = [existing[it.item_id] for it in items]
    n = len(records)
    avg_pre = sum(float(r.get("prefill_tps", 0.0)) for r in records) / n
    avg_dec = sum(float(r.get("decode_tps", 0.0)) for r in records) / n
    truncated = sum(1 for r in records if r.get("finish_reason") == "length")
    bf_total = sum(1 for r in records if r.get("budget_forced"))
    meta = OFFICIAL_BF16_SCORES[bench_key]

    summary: dict[str, Any] = {
        "name": meta["name"],
        "total": n,
        "official_bf16": meta["bf16"],
        "truncated": truncated,
        "budget_forced_count": bf_total,
        "avg_prefill_tps": round(avg_pre, 2),
        "avg_decode_tps": round(avg_dec, 2),
    }

    if bench_key != "ifbench":
        correct = sum(1 for r in records if r.get("correct"))
        t1_correct = sum(1 for r in records if r.get("turn1_correct", r.get("correct")))
        parse_fail = sum(1 for r in records if r.get("pred") is None)
        acc = round(100.0 * correct / n, 2)
        t1_acc = round(100.0 * t1_correct / n, 2)
        ci_low, ci_high = wilson_ci_95(correct, n)
        summary.update(
            {
                "correct": correct,
                "score": acc,
                "turn1_correct": t1_correct,
                "turn1_strict_score": t1_acc,
                "parse_fail": parse_fail,
                "ci95_low": round(ci_low, 2),
                "ci95_high": round(ci_high, 2),
            }
        )
        print(
            f"=== {meta['name']}: {acc:.2f}% ({correct}/{n}) | Turn-1={t1_acc:.2f}% | "
            f"95% CI [{ci_low:.1f}, {ci_high:.1f}] | "
            f"Official BF16={meta['bf16']} | delta={acc - meta['bf16']:+.2f} pp | "
            f"parse_fail={parse_fail} | bf={bf_total} | avg_decode={avg_dec:.2f} tok/s ===",
            flush=True,
        )
    else:
        detail = score_ifbench(items, existing, out_dir, args.ifbench_repo)
        strict_p = detail["strict"]["prompt_acc"]
        summary.update(
            {
                "score": strict_p,
                "turn1_strict_score": strict_p,
                "parse_fail": 0,
                "ifbench_detail": detail,
            }
        )
        print(
            f"=== {meta['name']}: prompt_strict={strict_p:.2f}% "
            f"({detail['strict']['prompt_correct']}/{n}) | "
            f"prompt_loose={detail['loose']['prompt_acc']:.2f}% | "
            f"inst_strict={detail['strict']['inst_acc']:.2f}% | "
            f"inst_loose={detail['loose']['inst_acc']:.2f}% | "
            f"Official BF16={meta['bf16']} | delta={strict_p - meta['bf16']:+.2f} pp | "
            f"truncated={truncated} (bf={bf_total}) | avg_decode={avg_dec:.2f} tok/s ===",
            flush=True,
        )

    write_summary_and_report(out_dir, {bench_key: summary}, title=args.report_title)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run non-LLM-Judge official benchmarks locally on FLM NPU server."
    )
    parser.add_argument(
        "--endpoint",
        default="http://127.0.0.1:52631/v1/chat/completions",
    )
    parser.add_argument("--model", default="raon1-nano:3.1b")
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        choices=["haerae", "click", "kmmlu_redux", "mmlu_redux", "ifbench"],
        default=["haerae", "click", "kmmlu_redux", "mmlu_redux", "ifbench"],
    )
    parser.add_argument("--mcq-limit", type=int, default=100)
    parser.add_argument("--ifbench-limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--ifbench-max-tokens", type=int, default=3072)
    parser.add_argument("--knowledge-temp", type=float, default=0.1)
    parser.add_argument("--knowledge-presence-penalty", type=float, default=1.5)
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/eval_v202"))
    parser.add_argument(
        "--report-title",
        default="Raon-1-nano NPU (Q4NX v3.0.0) Local Benchmark Report",
    )
    parser.add_argument("--ifbench-repo", type=Path, default=Path("refs/IFBench"))
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for bench_key in args.benchmarks:
        run_benchmark(bench_key, args, args.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
