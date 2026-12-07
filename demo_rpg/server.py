"""Zero-dependency HTTP + SSE server for 《에텔가드: 붉은 달의 7일》 Story RPG."""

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

from demo_rpg.story_engine import StoryRpgEngine

STATIC_DIR = (Path(__file__).resolve().parent / "static").resolve()


def make_handler(engine: StoryRpgEngine):
    class RpgHandler(BaseHTTPRequestHandler):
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
            if parsed.path == "/api/state":
                self._send_json(HTTPStatus.OK, engine.snapshot_dict())
                return
            if parsed.path == "/api/logs/download":
                qs = parse_qs(parsed.query)
                fmt = (qs.get("format") or ["md"])[0]
                fname, ctype, data = engine.export_session_log(fmt)
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            rel = "index.html" if parsed.path in ("/", "/index.html") else parsed.path.lstrip("/")
            target = (STATIC_DIR / rel).resolve()
            if not str(target).startswith(str(STATIC_DIR)) or not target.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return

            ctype, _ = mimetypes.guess_type(str(target))
            data = target.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", f"{ctype or 'application/octet-stream'}; charset=utf-8" if str(ctype).startswith("text/") or str(ctype) == "application/javascript" else (ctype or "application/octet-stream"))
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self) -> None:
            try:
                body = self._read_json()
                if self.path == "/api/reset":
                    engine.reset_game()
                    self._send_json(HTTPStatus.OK, engine.snapshot_dict())
                elif self.path == "/api/enter_region":
                    rid = str(body["region_id"])
                    self._send_json(HTTPStatus.OK, engine.enter_region(rid))
                elif self.path == "/api/lab/affinity":
                    snap = engine.lab_set_affinity(
                        nation_id=body.get("nation_id"),
                        affinity=body.get("affinity"),
                        npc_id=body.get("npc_id"),
                        trust=body.get("trust"),
                    )
                    self._send_json(HTTPStatus.OK, snap)
                elif self.path == "/api/lab/rumor":
                    res = engine.lab_propagate_custom_rumor(
                        source_npc_id=str(body["source_npc_id"]),
                        target_npc_ids=[str(x) for x in body["target_npc_ids"]],
                        raw_event=str(body["raw_event"]),
                    )
                    self._send_json(HTTPStatus.OK, res)
                elif self.path == "/api/use_item":
                    self._send_json(HTTPStatus.OK, engine.use_item(str(body["item_id"])))
                elif self.path == "/api/shop/action":
                    self._send_json(
                        HTTPStatus.OK,
                        engine.shop_action(
                            npc_id=str(body["npc_id"]),
                            action=str(body["action"]),
                            item_id=str(body["item_id"]),
                            qty=int(body.get("qty", 1)),
                        ),
                    )
                elif self.path == "/api/encounter/trigger":
                    self._send_json(
                        HTTPStatus.OK,
                        engine.trigger_encounter(
                            encounter_id=str(body["encounter_id"]),
                            choice_id=str(body["choice_id"]),
                        ),
                    )
                elif self.path == "/api/party/set":
                    self._send_json(HTTPStatus.OK, engine.set_companion(body.get("npc_id")))
                elif self.path == "/api/lab/inventory_preset":
                    self._send_json(
                        HTTPStatus.OK,
                        engine.lab_apply_inventory_preset(
                            npc_id=str(body["npc_id"]),
                            preset_id=str(body["preset_id"]),
                        ),
                    )
                elif self.path == "/api/lab/player_status":
                    self._send_json(
                        HTTPStatus.OK,
                        engine.lab_player_status(
                            hp_delta=int(body.get("hp_delta", -45)),
                            add_status=body.get("add_status"),
                        ),
                    )
                elif self.path == "/api/bark":
                    bark = engine.generate_ambient_bark(
                        event_desc=str(body.get("event_desc", "새로운 지역에 발을 디뎠다.")),
                        speaker_npc_id=body.get("npc_id"),
                    )
                    self._send_json(HTTPStatus.OK, {"bark": bark, "state": engine.snapshot_dict()})
                elif self.path == "/api/action_card/stream":
                    npc_id = str(body["npc_id"])
                    action_id = str(body["action_id"])
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()

                    def emit_act(ev_name: str, payload: dict[str, Any]) -> None:
                        block = f"event: {ev_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
                        self.wfile.write(block.encode("utf-8"))
                        self.wfile.flush()

                    engine.action_card_stream(npc_id, action_id, emit_act)
                elif self.path == "/api/group_chat/stream":
                    scene_id = str(body["scene_id"])
                    msg = str(body["message"])
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()

                    def emit_grp(ev_name: str, payload: dict[str, Any]) -> None:
                        block = f"event: {ev_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
                        self.wfile.write(block.encode("utf-8"))
                        self.wfile.flush()

                    engine.group_chat_stream(scene_id, msg, emit_grp)
                elif self.path == "/api/chat/stream":
                    npc_id = str(body["npc_id"])
                    msg = str(body["message"])
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()

                    def emit(ev_name: str, payload: dict[str, Any]) -> None:
                        block = f"event: {ev_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
                        self.wfile.write(block.encode("utf-8"))
                        self.wfile.flush()

                    engine.chat_stream(npc_id, msg, emit)
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "unknown route"})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    return RpgHandler


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Story RPG mini-game web server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--flm-endpoint", default="http://127.0.0.1:52631/v1/chat/completions")
    args = parser.parse_args()

    engine = StoryRpgEngine(endpoint=args.flm_endpoint)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(f"[demo_rpg] Story RPG ready at http://{args.host}:{args.port} (FLM={args.flm_endpoint})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
