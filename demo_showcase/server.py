"""Zero-dependency HTTP server for Demo 2: Raon-1-nano NPU Capability & Fit Studio."""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import sys
from typing import Any
from urllib.parse import parse_qs, urlparse

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from demo_showcase.studio_engine import StudioEngine

STATIC_DIR = (Path(__file__).resolve().parent / "static").resolve()


def make_handler(engine: StudioEngine):
    class StudioHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/api/studio/meta":
                self._send_json(HTTPStatus.OK, engine.get_metadata())
                return
            if parsed.path == "/api/studio/history":
                self._send_json(HTTPStatus.OK, {"runs": engine.get_history()})
                return
            if parsed.path == "/api/studio/export":
                qs = parse_qs(parsed.query)
                fmt = (qs.get("format") or ["md"])[0]
                fname, ctype, data = engine.export_report(fmt)
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            rel = "index.html" if parsed.path in ("/", "/index.html") else parsed.path.lstrip("/")
            if rel.startswith("static/"):
                rel = rel[len("static/") :]
            target = (STATIC_DIR / rel).resolve()
            if not str(target).startswith(str(STATIC_DIR)) or not target.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return

            ctype, _ = mimetypes.guess_type(str(target))
            data = target.read_bytes()
            self.send_response(HTTPStatus.OK)
            if str(ctype).startswith("text/") or str(ctype) == "application/javascript":
                self.send_header("Content-Type", f"{ctype}; charset=utf-8")
            else:
                self.send_header("Content-Type", ctype or "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self) -> None:
            try:
                body = self._read_json()
                path = urlparse(self.path).path
                if path == "/api/studio/ws1":
                    seeds_raw = body.get("seeds")
                    seeds = [int(s) for s in seeds_raw] if isinstance(seeds_raw, list) and seeds_raw else None
                    res = engine.run_ws1_microcopy(
                        situation=str(body.get("situation") or ""),
                        tone=str(body.get("tone") or "코치 격려체"),
                        seeds=seeds,
                    )
                    self._send_json(HTTPStatus.OK, res)
                elif path == "/api/studio/ws2":
                    tones_raw = body.get("tones")
                    tones = [str(t) for t in tones_raw] if isinstance(tones_raw, list) and tones_raw else None
                    res = engine.run_ws2_beat_rewriter(
                        beat=str(body.get("beat") or ""),
                        emotion=str(body.get("emotion") or "명확한 안내"),
                        tones=tones,
                    )
                    self._send_json(HTTPStatus.OK, res)
                elif path == "/api/studio/ws3":
                    res = engine.run_ws3_mini_rag(
                        document=str(body.get("document") or ""),
                        query=str(body.get("query") or ""),
                        mode=str(body.get("mode") or "qa"),
                    )
                    self._send_json(HTTPStatus.OK, res)
                elif path == "/api/studio/ws4":
                    res = engine.run_ws4_scoped_tools(
                        command=str(body.get("command") or ""),
                        scenario_mode=str(body.get("scenario_mode") or "read_gate_safety"),
                        noisy_prompt=bool(body.get("noisy_prompt", False)),
                        confirm_action=bool(body.get("confirm_action", False)),
                    )
                    self._send_json(HTTPStatus.OK, res)
                elif path == "/api/studio/ws5":
                    res = engine.run_ws5_intent_json(
                        utterance=str(body.get("utterance") or ""),
                        expected_10=body.get("expected_10"),
                        expected_4=body.get("expected_4"),
                    )
                    self._send_json(HTTPStatus.OK, res)
                elif path == "/api/studio/ws6":
                    res = engine.run_ws6_limits_ab(
                        user_prompt=str(body.get("user_prompt") or ""),
                        mode=str(body.get("mode") or "bloat_think"),
                    )
                    self._send_json(HTTPStatus.OK, res)
                elif path == "/api/studio/advisor":
                    res = engine.run_advisor(
                        input_type=str(body.get("input_type") or "structured_event"),
                        output_goal=str(body.get("output_goal") or "tone_rewrite"),
                        latency_budget=str(body.get("latency_budget") or "fast"),
                    )
                    self._send_json(HTTPStatus.OK, res)
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})
            except json.JSONDecodeError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    return StudioHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Raon-1-nano NPU Capability & Fit Studio Server (Demo 2)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8092)
    parser.add_argument("--flm-endpoint", default="http://127.0.0.1:52631/v1/chat/completions")
    parser.add_argument("--model", default="raon1-nano:3.1b")
    args = parser.parse_args()

    engine = StudioEngine(flm_endpoint=args.flm_endpoint, model=args.model)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(f"[demo_showcase] Serving UI at http://{args.host}:{args.port} -> FLM {args.flm_endpoint}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
