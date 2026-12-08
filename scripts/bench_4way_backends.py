"""4-Way Live Server Benchmark Harness: CPU-only, Radeon 860M iGPU, NPU Default, NPU GameMode."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any
import urllib.request

try:
    import psutil  # type: ignore
except ImportError:
    psutil = None


TOOLS_DEF = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "지정된 도시의 현재 날씨와 기온을 조회합니다.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "조회할 도시 이름 (예: 서울, 부산)"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city"],
            },
        },
    }
]


def make_ctx3k_prompt() -> str:
    unit = (
        "은빛 성채 북부 관문의 마력 순환 장치는 300년 전 대균열 당시 남긴 고대 룬 문자로 유지되며, "
        "매일 자정마다 서기관과 수호 기사가 각 구역의 공명 수치를 기록해야 합니다. "
        "제1탑의 출력은 420마나로 안정적이며, 제2탑은 동쪽 성벽 수리 작업으로 인해 예비 회로로 전환되었습니다. "
    )
    # Deterministic ~3,000-token context across both FLM and llama.cpp tokenizers.
    return (unit * 48) + "\n위 기록에서 제1탑과 제2탑의 상태를 한국어로 두 문장으로 요약하세요."


WORKLOADS: list[dict[str, Any]] = [
    {
        "name": "short_ko",
        "prompt": "대한민국의 수도는 어디이며 어떤 강이 도심을 가로지르나요? 한 문장으로 답하세요.",
        "max_tokens": 64,
        "tools": None,
    },
    {
        "name": "gen256_ko",
        "prompt": (
            "로컬 온디바이스 AI 추론에서 NPU와 CPU, iGPU가 각각 어떤 연산에 유리한지 "
            "프리필(Prefill), 디코드(Decode), 메모리 대역폭, 전력 효율 관점에서 4개 항목으로 자세히 설명하세요."
        ),
        "max_tokens": 256,
        "tools": None,
    },
    {
        "name": "ctx3k_ko",
        "prompt": make_ctx3k_prompt(),
        "max_tokens": 128,
        "tools": None,
    },
    {
        "name": "tool_call",
        "prompt": "지금 서울 날씨를 섭씨 기준으로 확인해줘.",
        "max_tokens": 128,
        "tools": TOOLS_DEF,
    },
]


def wait_server(base_url: str, timeout_s: float = 60.0) -> None:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/models", timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.3)
    raise RuntimeError(f"Server at {base_url} did not become ready within {timeout_s:.1f}s")


def resolve_model_id(base_url: str, preferred: str) -> str:
    if preferred and preferred != "auto":
        return preferred
    with urllib.request.urlopen(f"{base_url}/models", timeout=5.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    models = data.get("data") or []
    if not models:
        raise RuntimeError("No models returned by /v1/models")
    return str(models[0]["id"])


def build_payload(
    kind: str,
    model_id: str,
    workload: dict[str, Any],
    stream: bool,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": [{"role": "user", "content": workload["prompt"]}],
        "max_tokens": workload["max_tokens"],
        "temperature": 0.0,
        "stream": stream,
    }
    if workload.get("tools"):
        payload["tools"] = workload["tools"]
        payload["tool_choice"] = "auto"

    if kind == "flm":
        payload["think"] = False
        payload["presence_penalty"] = 0.0
    else:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
        if stream:
            payload["stream_options"] = {"include_usage": True}
    return payload


def run_sse_request(
    base_url: str,
    kind: str,
    model_id: str,
    workload: dict[str, Any],
    timeout_s: float = 240.0,
) -> dict[str, Any]:
    payload = build_payload(kind, model_id, workload, stream=True)
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_token_t: float | None = None
    chunks_count = 0
    content_parts: list[str] = []
    tool_parts: list[str] = []
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}

    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                evt = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            if "usage" in evt and evt["usage"]:
                usage = evt["usage"]
            if "timings" in evt and evt["timings"]:
                timings = evt["timings"]

            choices = evt.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            txt = delta.get("content") or delta.get("reasoning_content") or ""
            tc = delta.get("tool_calls")
            if tc:
                tool_parts.append(json.dumps(tc, ensure_ascii=False))
            if txt or tc:
                if first_token_t is None:
                    first_token_t = time.perf_counter()
                chunks_count += 1
                if txt:
                    content_parts.append(txt)

    t_end = time.perf_counter()
    wall_ms = (t_end - t0) * 1000.0
    ttft_ms = ((first_token_t - t0) * 1000.0) if first_token_t is not None else wall_ms
    gen_ms = max(1e-3, wall_ms - ttft_ms)

    prompt_tokens = int(usage.get("prompt_tokens") or timings.get("prompt_n") or 0)
    completion_tokens = int(usage.get("completion_tokens") or timings.get("predicted_n") or chunks_count)

    decode_tps_wall = (
        ((completion_tokens - 1) * 1000.0 / gen_ms)
        if (completion_tokens > 1 and gen_ms > 0.5)
        else 0.0
    )
    e2e_tps = (completion_tokens * 1000.0 / wall_ms) if wall_ms > 0.0 else 0.0

    server_decode_tps = float(
        usage.get("decoding_speed_tps")
        or timings.get("predicted_per_second")
        or 0.0
    )
    server_prefill_tps = float(
        usage.get("prefill_speed_tps")
        or timings.get("prompt_per_second")
        or 0.0
    )

    out_preview = "".join(content_parts).strip()
    if tool_parts:
        out_preview = f"[tool_calls] {' '.join(tool_parts)} {out_preview}".strip()

    return {
        "workload": workload["name"],
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "wall_ms": round(wall_ms, 2),
        "ttft_ms": round(ttft_ms, 2),
        "gen_ms": round(gen_ms, 2),
        "decode_tps_wall": round(decode_tps_wall, 2),
        "e2e_tps": round(e2e_tps, 2),
        "server_decode_tps": round(server_decode_tps, 2),
        "server_prefill_tps": round(server_prefill_tps, 2),
        "sse_chunks": chunks_count,
        "preview": out_preview[:240],
    }


def sample_proc(pid: int | None) -> dict[str, Any] | None:
    if pid is None or psutil is None:
        return None
    try:
        proc = psutil.Process(pid)
        with proc.oneshot():
            mem = proc.memory_info()
            cpu = proc.cpu_times()
            return {
                "rss_mb": round(mem.rss / (1024.0 * 1024.0), 1),
                "private_mb": round(getattr(mem, "private", mem.rss) / (1024.0 * 1024.0), 1),
                "cpu_s": round(cpu.user + cpu.system, 3),
            }
    except Exception:
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Live OpenAI-compatible 4-way backend benchmark.")
    parser.add_argument("--name", required=True, help="Backend label (e.g. cpu_llama, igpu_860m, npu_default, npu_gamemode)")
    parser.add_argument("--kind", choices=["flm", "llama"], required=True)
    parser.add_argument("--base-url", required=True, help="Base URL ending in /v1")
    parser.add_argument("--model", default="auto")
    parser.add_argument("--pid", type=int, default=None, help="Optional server PID for RSS/CPU telemetry")
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    wait_server(args.base_url)
    model_id = resolve_model_id(args.base_url, args.model)

    # Warmup (short call) so cold shader / JIT setup does not skew workload 1.
    _ = run_sse_request(
        args.base_url,
        args.kind,
        model_id,
        {"name": "warmup", "prompt": "준비되었나요? 네라고만 답하세요.", "max_tokens": 16, "tools": None},
    )

    stat_before = sample_proc(args.pid)
    t_suite0 = time.perf_counter()
    runs: list[dict[str, Any]] = []
    peak_rss_mb = stat_before["rss_mb"] if stat_before else 0.0

    for wl in WORKLOADS:
        res = run_sse_request(args.base_url, args.kind, model_id, wl)
        # Follow with a non-streaming call so backends that omit `usage` in SSE
        # (e.g. FastFlowLM) still report exact server token counts & decode/prefill tps.
        ns_payload = build_payload(args.kind, model_id, wl, stream=False)
        ns_req = urllib.request.Request(
            f"{args.base_url}/chat/completions",
            data=json.dumps(ns_payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
        t_ns0 = time.perf_counter()
        with urllib.request.urlopen(ns_req, timeout=240.0) as ns_resp:
            ns_data = json.loads(ns_resp.read().decode("utf-8"))
        ns_wall_ms = (time.perf_counter() - t_ns0) * 1000.0
        ns_u = ns_data.get("usage") or {}
        ns_t = ns_data.get("timings") or {}
        res["nonstream_wall_ms"] = round(ns_wall_ms, 2)
        if ns_u.get("prompt_tokens") and not res["prompt_tokens"]:
            res["prompt_tokens"] = int(ns_u["prompt_tokens"])
        if ns_u.get("completion_tokens"):
            ns_c = int(ns_u["completion_tokens"])
            res["nonstream_completion_tokens"] = ns_c
            if wl["name"] == "tool_call" or res["completion_tokens"] < ns_c:
                res["completion_tokens"] = ns_c
        srv_pre = float(ns_u.get("prefill_speed_tps") or ns_t.get("prompt_per_second") or 0.0)
        srv_dec = float(ns_u.get("decoding_speed_tps") or ns_t.get("predicted_per_second") or 0.0)
        if srv_pre > 0.0:
            res["server_prefill_tps"] = round(srv_pre, 2)
        if srv_dec > 0.0:
            res["server_decode_tps"] = round(srv_dec, 2)
        runs.append(res)
        st = sample_proc(args.pid)
        if st and st["rss_mb"] > peak_rss_mb:
            peak_rss_mb = st["rss_mb"]
        print(
            f"[{args.name}] {wl['name']:10s} | p={res['prompt_tokens']:4d} c={res['completion_tokens']:3d} "
            f"| ttft={res['ttft_ms']:7.1f} ms | wall={res['wall_ms']:7.1f} ms "
            f"| dec_wall={res['decode_tps_wall']:5.2f} srv_dec={res['server_decode_tps']:5.2f} srv_pre={res['server_prefill_tps']:6.2f} tok/s",
            flush=True,
        )

    t_suite1 = time.perf_counter()
    stat_after = sample_proc(args.pid)
    proc_summary: dict[str, Any] = {}
    if stat_before and stat_after:
        wall_suite_s = max(1e-3, t_suite1 - t_suite0)
        cpu_delta_s = max(0.0, stat_after["cpu_s"] - stat_before["cpu_s"])
        proc_summary = {
            "peak_rss_mb": round(peak_rss_mb, 1),
            "after_private_mb": stat_after["private_mb"],
            "cpu_delta_s": round(cpu_delta_s, 3),
            "suite_wall_s": round(wall_suite_s, 3),
            "avg_cpu_cores_used": round(cpu_delta_s / wall_suite_s, 2),
        }

    out_obj = {
        "backend": args.name,
        "kind": args.kind,
        "model_id": model_id,
        "process": proc_summary,
        "runs": runs,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
