# -*- coding: utf-8 -*-
"""웹 데모 서버. 장면을 고르면 서버에서 파이프라인을 실제로 돌리고 관제 대시보드로 보여 준다.

대시보드(src/dashboard/server.py)와 파이프라인(src/pipeline/run.py)은 고치지 않고 그대로 쓴다.
이 파일은 그 위에 세 가지만 더한다.
    - 장면 목록과 실행 버튼 (대시보드 화면 왼쪽 위에 끼워 넣는다)
    - POST /api/run : 고른 장면으로 run.py 를 새 프로세스로 실행 (한 번에 하나만)
    - GET  /api/job : 지금 실행 상태와 진행 기록 마지막 몇 줄

여러 사람이 같은 주소를 열면 모두 같은 실행을 함께 본다. 실행 중에 누가 또 누르면 기다리라고 한다.
CPU 4코어에서 장면 하나가 2~3분 걸린다(탐지, 후보 검증, 설명 생성).

    # llama-server 를 먼저 켠다 (deploy/README.md)
    python deploy/app.py --weights models/best.pt --vlm-url http://127.0.0.1:8099 --port 8800
"""
import argparse
import io
import json
import re
import os
import subprocess
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "dashboard"))
import server as dash  # noqa: E402  관제 대시보드 (고치지 않음)

RUNS = ROOT / "deploy" / "runs"
KEEP_RUNS = 5          # 실행 결과 폴더는 최근 5개만 남긴다
MAX_SEC = 600          # 실행 하나가 이보다 오래 걸리면 멈춘다


class Job:
    """지금(또는 마지막) 실행 하나."""
    lock = threading.Lock()
    proc = None
    run_id = None
    scene = None
    started = None
    ended = None
    code = None
    log = None


def scene_cfg(s, out):
    """장면 하나에 맞춘 대시보드 설정."""
    lu = dash.landuse_4326(ROOT / s["geo_dir"] / "landuse_5179.geojson")
    return {"out": str(out), "frames": str(ROOT / s["frames"]), "landuse": lu,
            "center": s["center"], "site_name": s["site_name"],
            "report": {"lat": s["report"][0], "lon": s["report"][1], "radius_m": 600} if s.get("report") else None,
            "vworld_key": None}


def start(s, a):
    """run.py 를 따로 띄운다. 이미 돌고 있으면 False."""
    with Job.lock:
        if Job.proc and Job.proc.poll() is None:
            return False
        run_id = time.strftime("%Y%m%d-%H%M%S")
        out = RUNS / run_id
        out.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(ROOT / "src/pipeline/run.py"),
               "--frames", str(ROOT / s["frames"]), "--weights", a.weights,
               "--geo-dir", str(ROOT / s["geo_dir"]), "--sim-terrain", str(ROOT / s["sim_terrain"]),
               "--vlm", "gguf", "--vlm-url", a.vlm_url, "--interval", str(a.interval),
               "--out", str(out)]
        (out / "scene.txt").write_text(s["id"], encoding="utf-8")
        log = open(out / "run.log", "w", encoding="utf-8")
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        Job.proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env)
        Job.run_id, Job.scene, Job.started, Job.ended, Job.code = run_id, s["id"], time.time(), None, None
        Job.log = out / "run.log"
        dash.Handler.cfg = scene_cfg(s, out)
        threading.Thread(target=watch, args=(Job.proc, log), daemon=True).start()
        prune()
        return True


def watch(proc, log):
    try:
        proc.wait(timeout=MAX_SEC)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    log.close()
    with Job.lock:
        if Job.proc is proc:
            Job.ended, Job.code = time.time(), proc.returncode


def prune():
    old = sorted(p for p in RUNS.iterdir() if p.is_dir())[:-KEEP_RUNS]
    for p in old:
        for f in sorted(p.rglob("*"), reverse=True):
            f.unlink() if f.is_file() else f.rmdir()
        p.rmdir()


def progress(path):
    """진행 기록에서 지금까지 처리한 마지막 프레임 번호 (없으면 -1)."""
    if not path or not Path(path).is_file():
        return -1
    nums = re.findall(r"프레임 (\d+):|SCENARIO_VW3D-(\d+)-|a-\d+ \[.*?\] \S+?-(\d+)-",
                      Path(path).read_text(encoding="utf-8", errors="replace"))
    return max((int(x) for t in nums for x in t if x), default=-1)


def thumbs(scenes):
    """시작 화면에 쓸 장면 사진(마지막 프레임)을 작은 JPEG 로 만들어 둔다."""
    from PIL import Image
    out = {}
    for s in scenes:
        last = sorted((ROOT / s["frames"]).glob("*.png"))[-1]
        im = Image.open(last).convert("RGB")
        im.thumbnail((900, 900))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=82)
        out[s["id"]] = buf.getvalue()
    return out


def tail(path, n=12):
    """진행 기록에서 사람이 볼 만한 줄만 마지막 n개."""
    if not path or not Path(path).is_file():
        return []
    keep = []
    for line in open(path, encoding="utf-8", errors="replace"):
        t = line.rstrip()
        if t.strip().startswith(("프레임", "a-", "[", "SCENARIO")) or "설명" in t or "판정" in t:
            keep.append(t.strip())
    return keep[-n:]


PANEL = (ROOT / "deploy" / "panel.html").read_text(encoding="utf-8")
START = ROOT / "deploy" / "start.html"


class Handler(dash.Handler):
    scenes = []
    args = None
    thumbs = {}

    def do_GET(self):
        p = self.path.split("?")[0]
        if p in ("/", "/index.html"):
            return self._file(START)
        if p.startswith("/api/thumb/"):
            img = self.thumbs.get(p[len("/api/thumb/"):])
            return self._send(200, img, "image/jpeg", cache=True) if img else self._send(404, b"not found", "text/plain")
        if p == "/live":
            html = (Path(dash.HERE) / "index.html").read_text(encoding="utf-8")
            return self._send(200, html.replace("</body>", PANEL + "\n</body>").encode("utf-8"),
                              "text/html; charset=utf-8")
        if p == "/api/scenes":
            return self._json([{k: s[k] for k in ("id", "title", "summary")} for s in self.scenes])
        if p == "/api/job":
            running = bool(Job.proc and Job.proc.poll() is None)
            sc = next((x for x in self.scenes if x["id"] == Job.scene), None)
            return self._json({"run_id": Job.run_id, "scene": Job.scene, "running": running,
                               "frame": progress(Job.log),
                               "frames": len(list((ROOT / sc["frames"]).glob("*.png"))) if sc else 0,
                               "elapsed": round((Job.ended or time.time()) - Job.started) if Job.started else None,
                               "code": Job.code, "log": tail(Job.log)})
        return super().do_GET()

    def do_POST(self):
        if self.path.split("?")[0] != "/api/run":
            return self._send(404, b"not found", "text/plain")
        try:
            n = min(int(self.headers.get("Content-Length") or 0), 1000)
            sid = json.loads(self.rfile.read(n) or b"{}").get("scene")
        except (ValueError, json.JSONDecodeError):
            return self._send(400, b"bad request", "text/plain")
        s = next((x for x in self.scenes if x["id"] == sid), None)
        if not s:
            return self._send(400, b"unknown scene", "text/plain")
        if not start(s, self.args):
            return self._send(409, "다른 실행이 끝나기를 기다리는 중".encode("utf-8"), "text/plain; charset=utf-8")
        return self._json({"run_id": Job.run_id})


def main():
    ap = argparse.ArgumentParser(description="엣지아이 웹 데모")
    ap.add_argument("--weights", required=True, help="연기 분할 모델 가중치 (best.pt)")
    ap.add_argument("--vlm-url", default="http://127.0.0.1:8099", help="llama-server 주소")
    ap.add_argument("--interval", type=float, default=1.0, help="프레임 사이 대기 초 (드론 비행처럼 보이게)")
    ap.add_argument("--host", default="127.0.0.1", help="외부에 열 때만 0.0.0.0")
    ap.add_argument("--port", type=int, default=8800)
    a = ap.parse_args()

    scenes = json.load(open(ROOT / "deploy/scenes.json", encoding="utf-8"))
    missing = [s["frames"] for s in scenes if not any((ROOT / s["frames"]).glob("*.png"))]
    if missing:
        sys.exit(f"장면 사진이 없다: {missing} (deploy/README.md 의 장면 준비)")
    Handler.scenes, Handler.args, Handler.thumbs = scenes, a, thumbs(scenes)
    RUNS.mkdir(parents=True, exist_ok=True)

    # 처음 화면: 가장 최근 실행 결과가 있으면 그것을, 없으면 빈 화면
    last = sorted(p for p in RUNS.iterdir() if p.is_dir() and (p / "scene.txt").is_file())
    s0 = scenes[0]
    if last:
        sid = (last[-1] / "scene.txt").read_text(encoding="utf-8").strip()
        s0 = next((x for x in scenes if x["id"] == sid), s0)
        Job.run_id, Job.scene, Job.log, Job.code = last[-1].name, s0["id"], last[-1] / "run.log", 0
        Job.started = Job.ended = (last[-1] / "run.log").stat().st_mtime
    dash.Handler.cfg = scene_cfg(s0, last[-1] if last else RUNS / "_empty")
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"[웹 데모] http://{a.host}:{a.port}  장면 {len(scenes)}개, VLM {a.vlm_url}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
