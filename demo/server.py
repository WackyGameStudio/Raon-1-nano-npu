"""Zero-dependency HTTP server for the interactive Raon-1-nano RPG Sandbox & Verification Workbench."""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from demo.engine import GameWorldEngine

STATIC_DIR = Path(__file__).resolve().parent / "static"
STRESS_JSON_PATH = REPO_ROOT / "artifacts" / "demo_stress" / "results.json"


def make_handler(engine: GameWorldEngine, lock: threading.Lock, stress_json_path: Path):
    class DemoHandler(BaseHTTPRequestHandler):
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
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                html = (STATIC_DIR / "index.html").read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return
            if self.path == "/api/state":
                with lock:
                    self._send_json(HTTPStatus.OK, engine.snapshot_dict())
                return
            if self.path == "/api/stress_report":
                if stress_json_path.is_file():
                    self._send_json(HTTPStatus.OK, json.loads(stress_json_path.read_text(encoding="utf-8")))
                else:
                    self._send_json(HTTPStatus.OK, {"missing": True})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self) -> None:
            try:
                body = self._read_json()
                with lock:
                    if self.path == "/api/reset":
                        scale = str(body.get("scale", engine.scale))
                        engine.reset_world(scale=scale)
                        self._send_json(HTTPStatus.OK, {"ok": True, "state": engine.snapshot_dict()})
                    elif self.path == "/api/prewarm":
                        zone_id = body.get("zone_id")
                        npc_ids = body.get("npc_ids")
                        res = engine.prewarm_zone(zone_id=zone_id, npc_ids=npc_ids)
                        self._send_json(HTTPStatus.OK, {"prewarm": res, "state": engine.snapshot_dict()})
                    elif self.path == "/api/chat":
                        npc_id = str(body["npc_id"])
                        msg = str(body["message"])
                        mode = str(body.get("mode", "dialogue"))
                        max_tok = body.get("max_tokens")
                        res = engine.chat(
                            npc_id,
                            msg,
                            mode=mode,
                            max_tokens=int(max_tok) if max_tok else None,
                        )
                        self._send_json(
                            HTTPStatus.OK,
                            {
                                "turn": res.__dict__,
                                "state": engine.snapshot_dict(),
                            },
                        )
                    elif self.path == "/api/gossip":
                        src = str(body["source_npc_id"])
                        targets = [str(t) for t in body["target_npc_ids"]]
                        event_txt = str(body["event_text"])
                        gossip_out = engine.propagate_gossip(src, targets, event_txt)
                        self._send_json(
                            HTTPStatus.OK,
                            {"gossip": gossip_out, "state": engine.snapshot_dict()},
                        )
                    elif self.path == "/api/compact":
                        npc_id = str(body["npc_id"])
                        keep = int(body.get("keep_recent_turns", 0))
                        comp = engine.compact_npc_memory(npc_id, keep_recent_turns=keep)
                        self._send_json(
                            HTTPStatus.OK,
                            {"compaction": comp, "state": engine.snapshot_dict()},
                        )
                    else:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "unknown route"})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    return DemoHandler


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Raon-1-nano RPG Sandbox Web Server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--flm-endpoint", default="http://127.0.0.1:52631/v1/chat/completions")
    parser.add_argument("--scale", default="8k", choices=["4k", "8k", "12k"])
    parser.add_argument("--stress-json", type=Path, default=STRESS_JSON_PATH)
    args = parser.parse_args()

    engine = GameWorldEngine(endpoint=args.flm_endpoint, scale=args.scale)
    lock = threading.Lock()
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(engine, lock, args.stress_json))
    print(f"[raon-rpg-demo] Serving UI at http://{args.host}:{args.port} (FLM={args.flm_endpoint}, scale={args.scale})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
