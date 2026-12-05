"""M6B Profiler: Sweep NPU offload thresholds, Sampler overhead, and sustained decode."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any
import urllib.request


def wait_server(base_url: str, timeout_s: float = 30.0) -> None:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/models", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.3)
    raise RuntimeError(f"Server at {base_url} did not become ready within {timeout_s}s")


def call_chat(
    base_url: str,
    prompt: str,
    max_tokens: int,
    temperature: float = 0.1,
    presence_penalty: float | None = 1.5,
    repeat_last_n: int | None = -1,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": "raon1-nano:3.1b",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "think": False,
    }
    if presence_penalty is not None:
        payload["presence_penalty"] = presence_penalty
    if repeat_last_n is not None:
        payload["repeat_last_n"] = repeat_last_n
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as r:
        data = json.loads(r.read().decode("utf-8"))
    data["_elapsed_s"] = time.perf_counter() - t0
    return data


def make_prompt(target_tokens: int) -> str:
    # Deterministic ~512 / ~2048 / ~4100 token filler prompt
    unit = (
        "은빛 성채 북부 관문의 마력 순환 장치는 300년 전 대균열 당시 남긴 고대 룬 문자로 유지되며, "
        "매일 자정마다 서기관과 수호 기사가 각 구역의 공명 수치를 기록해야 합니다. "
    )
    # Roughly 1 unit ~ 45 tokens
    reps = max(1, target_tokens // 45)
    return (unit * reps) + "\n위 기록을 바탕으로 현재 상태를 간단히 설명해 주세요."


def start_flm(
    flm_exe: str,
    ext_json: str,
    model_home: str,
    port: int,
    env_overrides: dict[str, str],
) -> subprocess.Popen[bytes]:
    env = os.environ.copy()
    env["FLM_MODEL_PATH"] = model_home
    for k in ["RAON_GAME_MODE", "RAON_DECODE_NPU_MIN_MB", "RAON_MLA_DECODE_NPU_MIN_KV"]:
        env.pop(k, None)
    env.update(env_overrides)
    proc = subprocess.Popen(
        [
            flm_exe,
            "--model-extension",
            ext_json,
            "serve",
            "raon1-nano:3.1b",
            "--ctx-len",
            "16384",
            "--port",
            str(port),
            "--host",
            "127.0.0.1",
        ],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    wait_server(f"http://127.0.0.1:{port}/v1")
    return proc


def main() -> int:
    parser = argparse.ArgumentParser(description="M6B threshold sweep & sampler overhead profiler.")
    parser.add_argument("--flm-exe", default=r"C:\Program Files\flm\flm.exe")
    parser.add_argument("--ext-json", default="build/bundle/extension.json")
    parser.add_argument("--model-home", default="artifacts/flm_home_q4k")
    parser.add_argument("--port", type=int, default=52633)
    parser.add_argument("--out-json", type=Path, default=Path("artifacts/eval_m6b/profile.json"))
    args = parser.parse_args()

    base_url = f"http://127.0.0.1:{args.port}/v1"
    prompts = {
        "ctx_512": make_prompt(480),
        "ctx_2500": make_prompt(2450),
        "ctx_4200": make_prompt(4150),
    }

    configs = [
        ("default_mb3_kv32k", {"RAON_DECODE_NPU_MIN_MB": "3", "RAON_MLA_DECODE_NPU_MIN_KV": "32768"}),
        ("default_mb0_kv32k", {"RAON_DECODE_NPU_MIN_MB": "0", "RAON_MLA_DECODE_NPU_MIN_KV": "32768"}),
        ("default_mb0_kv2k", {"RAON_DECODE_NPU_MIN_MB": "0", "RAON_MLA_DECODE_NPU_MIN_KV": "2048"}),
        ("default_mb0_kv1k", {"RAON_DECODE_NPU_MIN_MB": "0", "RAON_MLA_DECODE_NPU_MIN_KV": "1024"}),
        ("default_mb1.5_kv2k", {"RAON_DECODE_NPU_MIN_MB": "1.5", "RAON_MLA_DECODE_NPU_MIN_KV": "2048"}),
        ("gamemode_mb0_kv4k", {"RAON_GAME_MODE": "1"}),
        ("gamemode_mb0_kv2k", {"RAON_GAME_MODE": "1", "RAON_MLA_DECODE_NPU_MIN_KV": "2048"}),
    ]

    results: dict[str, Any] = {"configs": [], "sampler": [], "sustained": []}

    print("=== [1/3] Offload Threshold Sweep (Q4_K lm_head, 128 gen tok) ===", flush=True)
    for cname, env_ov in configs:
        proc = start_flm(args.flm_exe, args.ext_json, args.model_home, args.port, env_ov)
        try:
            # Warmup
            call_chat(base_url, "준비.", 16, presence_penalty=0.0, repeat_last_n=64)
            row: dict[str, Any] = {"name": cname, "env": env_ov}
            for tag, p in prompts.items():
                r = call_chat(base_url, p, 128, presence_penalty=1.5, repeat_last_n=-1)
                u = r.get("usage", {})
                row[tag] = {
                    "prompt_tokens": u.get("prompt_tokens", 0),
                    "completion_tokens": u.get("completion_tokens", 0),
                    "prefill_tps": round(float(u.get("prefill_speed_tps", 0.0)), 2),
                    "decode_tps": round(float(u.get("decoding_speed_tps", 0.0)), 2),
                }
            results["configs"].append(row)
            print(
                f"  {cname:20s} | ctx512={row['ctx_512']['decode_tps']:5.2f} "
                f"ctx2500={row['ctx_2500']['decode_tps']:5.2f} "
                f"ctx4200={row['ctx_4200']['decode_tps']:5.2f} tok/s",
                flush=True,
            )
        finally:
            proc.terminate()
            proc.wait(timeout=10)

    print("\n=== [2/3] Host Sampler Overhead @ ctx~1500 (192 gen tok) ===", flush=True)
    proc = start_flm(
        args.flm_exe,
        args.ext_json,
        args.model_home,
        args.port,
        {"RAON_DECODE_NPU_MIN_MB": "3", "RAON_MLA_DECODE_NPU_MIN_KV": "32768"},
    )
    try:
        p1500 = make_prompt(1500)
        call_chat(base_url, "준비.", 16, presence_penalty=0.0, repeat_last_n=64)
        for sname, pp, rln in [
            ("pp=0.0_rln=64", 0.0, 64),
            ("pp=1.5_rln=64", 1.5, 64),
            ("pp=1.5_rln=-1", 1.5, -1),
        ]:
            r = call_chat(base_url, p1500, 192, presence_penalty=pp, repeat_last_n=rln)
            u = r.get("usage", {})
            srow = {
                "name": sname,
                "prompt_tokens": u.get("prompt_tokens", 0),
                "completion_tokens": u.get("completion_tokens", 0),
                "decode_tps": round(float(u.get("decoding_speed_tps", 0.0)), 2),
                "decode_ms_per_tok": round(
                    1000.0 / max(float(u.get("decoding_speed_tps", 1.0)), 1.0), 2
                ),
            }
            results["sampler"].append(srow)
            print(
                f"  {sname:16s} | {srow['decode_tps']:5.2f} tok/s ({srow['decode_ms_per_tok']:5.2f} ms/tok)",
                flush=True,
            )
    finally:
        proc.terminate()
        proc.wait(timeout=10)

    print("\n=== [3/3] Sustained 6-Turn Run @ ctx~2500 (256 gen tok/turn) ===", flush=True)
    for cname, env_ov in [
        ("default_mb3_kv32k", {"RAON_DECODE_NPU_MIN_MB": "3", "RAON_MLA_DECODE_NPU_MIN_KV": "32768"}),
        ("npu_heavy_mb0_kv2k", {"RAON_DECODE_NPU_MIN_MB": "0", "RAON_MLA_DECODE_NPU_MIN_KV": "2048"}),
        ("gamemode_kv2k", {"RAON_GAME_MODE": "1", "RAON_MLA_DECODE_NPU_MIN_KV": "2048"}),
    ]:
        proc = start_flm(args.flm_exe, args.ext_json, args.model_home, args.port, env_ov)
        try:
            speeds = []
            for t in range(6):
                r = call_chat(base_url, prompts["ctx_2500"] + f" (턴 {t})", 256, presence_penalty=1.5, repeat_last_n=-1)
                speeds.append(float(r["usage"]["decoding_speed_tps"]))
            avg_s = sum(speeds) / len(speeds)
            srow = {
                "name": cname,
                "per_turn_tps": [round(x, 2) for x in speeds],
                "avg_tps": round(avg_s, 2),
            }
            results["sustained"].append(srow)
            print(f"  {cname:20s} | avg={avg_s:5.2f} tok/s | turns={srow['per_turn_tps']}", flush=True)
        finally:
            proc.terminate()
            proc.wait(timeout=10)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
