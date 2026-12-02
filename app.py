"""Single-user, loopback-only singles video analysis."""
import argparse
import json
import os
import re
import shutil
import tempfile
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen
from uuid import uuid4

from download_models import missing_models

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
FILES = {
    "/": ("web/review.html", "text/html; charset=utf-8"),
    "/auto.js": ("web/review.js", "text/javascript; charset=utf-8"),
    "/auto.css": ("web/review.css", "text/css; charset=utf-8"),
    "/demo.mp4": ("sample/synthetic.mp4", "video/mp4"),
    "/match3.mp4": ("_验收/match3-60s/match3-60s.mp4", "video/mp4"),
    "/club60.mp4": ("sample/club60-centered.mp4", "video/mp4"),
}


class Handler(BaseHTTPRequestHandler):
    def permitted(self):
        host = self.headers.get("Host")
        return host in (f"localhost:{self.server.server_port}", f"127.0.0.1:{self.server.server_port}") and self.headers.get("Origin") in (None, f"http://{host}")

    def reply(self, status, obj):
        data = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not self.permitted():
            return self.reply(403, {"error": "仅限本机访问"})
        path = urlsplit(self.path).path
        if path == "/capabilities":
            return self.reply(200, {"full_missing": missing_models("full"),
                                    "positions_missing": missing_models("positions")})
        if path == "/status":
            return self.reply(200, self.server.state)
        examples = {
            "/demo-example": "sample/synthetic.json",
            "/auto-example": "sample/auto.json",
            "/club-example": "_验收/club60-fully-automatic.json",
            "/match3-example": "_验收/match3-60s/automatic-result-fixed.json",
        }
        if path in examples:
            from auto_report import add_report
            record = ROOT / examples[path]
            if not record.exists():
                return self.reply(404, {"error": "示例尚未分析"})
            return self.reply(200, add_report(json.loads(record.read_text(encoding="utf-8-sig"))))
        if path not in FILES:
            return self.send_error(404)
        name, mime = FILES[path]
        file = ROOT / name
        if not file.is_file():
            return self.send_error(404)
        if mime == "video/mp4":
            return self.send_video(file)
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(file.stat().st_size))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        with file.open("rb") as stream:
            shutil.copyfileobj(stream, self.wfile)

    def send_video(self, file):
        size = file.stat().st_size
        start, end = 0, size-1
        request = self.headers.get("Range")
        if request:
            try:
                match = re.fullmatch(r"bytes=(\d*)-(\d*)", request)
                if not match or not any(match.groups()):
                    raise ValueError
                left, right = match.groups()
                if left:
                    start = int(left)
                    if right:
                        end = min(end, int(right))
                else:
                    start = max(0, size-int(right))
                if not 0 <= start <= end < size:
                    raise ValueError
            except ValueError:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
        self.send_response(206 if request else 200)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Type", "video/mp4")
        remaining = end-start+1
        self.send_header("Content-Length", str(remaining))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        if request:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with file.open("rb") as stream:
            stream.seek(start)
            try:
                while remaining:
                    chunk = stream.read(min(remaining, 1024*1024))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

    def do_POST(self):
        self.close_connection = True
        if self.path != "/auto-analyze" or not self.permitted() or self.headers.get("X-Singles") != "1":
            return self.reply(403, {"error": "请从本机复盘界面提交"})
        if not self.server.gate.acquire(False):
            return self.reply(409, {"error": "已有分析正在进行"})
        temp = None
        handed_off = False
        try:
            remaining = int(self.headers.get("Content-Length", "0"))
            limit = 8 * 1024**3
            if not 0 < remaining <= limit or remaining > shutil.disk_usage(self.server.cache).free - 128*1024**2:
                raise ValueError("视频超出上传限制，或本机工作盘可用空间不足")
            options = json.loads(self.headers.get("X-Options", "{}"))
            if not isinstance(options, dict):
                raise ValueError("分析参数不正确")
            if options.get("profile", "full") not in ("full", "positions"):
                raise ValueError("请选择完整复盘或站位速览")
            missing = missing_models(options.get("profile", "full"))
            if missing:
                return self.reply(503, {"error": "模型缺失或不完整。请运行 download_models.py。"})
            self.connection.settimeout(60)
            with tempfile.NamedTemporaryFile(dir=self.server.cache, suffix=".mp4",delete=False) as stream:
                temp = Path(stream.name)
                while remaining:
                    part = self.rfile.read(min(remaining, 1024**2))
                    if not part:
                        raise ValueError("视频传输中断")
                    stream.write(part)
                    remaining -= len(part)
            job = uuid4().hex
            self.server.state = {"job": job, "status": "running"}
            threading.Thread(target=run, args=(self.server, job, temp, options), daemon=True).start()
            handed_off = True
            self.reply(202, {"job": job})
        except (KeyError, TypeError, ValueError, OSError, AttributeError) as exc:
            self.reply(400, {"error": str(exc)})
        finally:
            if not handed_off:
                try:
                    if temp:
                        temp.unlink(missing_ok=True)
                finally:
                    self.server.gate.release()


def run(server, job, path, options):
    def progress(info):
        server.state = {"job": job, "status": "running", **info}
    try:
        from auto_engine import auto_analyze
        from auto_report import add_report

        result = auto_analyze(path.relative_to(ROOT), progress, profile=options.get("profile", "full"))
        add_report(result)
        server.state = {"job": job, "status": "done", "result": result}
    except Exception as exc:
        server.state = {"job": job, "status": "error", "error": str(exc)}
    finally:
        try:
            path.unlink(missing_ok=True)
        finally:
            server.gate.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--port", type=int, default=18806)
    parser.add_argument("--restore-status", type=Path)
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}/"
    if not args.no_browser:
        try:
            with urlopen(url, timeout=1) as response:
                if b"singles-workbench-v0.1" in response.read(400):
                    webbrowser.open(url)
                    raise SystemExit
        except OSError:
            pass
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server, tempfile.TemporaryDirectory(dir=ROOT, prefix=".job-") as cache:
        server.state = {"status": "idle"}
        if args.restore_status and args.restore_status.is_file():
            saved = json.loads(args.restore_status.read_text(encoding="utf-8-sig"))
            if isinstance(saved, dict) and saved.get("status") in ("done", "idle", "error"):
                server.state = saved
        server.gate = threading.Lock()
        server.cache = cache
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            with server.gate:
                pass
