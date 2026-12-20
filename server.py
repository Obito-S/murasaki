"""AirSpell 空书英语 — FastAPI backend server.

Serves:
  - /api/frame.mjpeg : mirrored Integrated Webcam MJPEG stream
  - /ws/live         : low-latency hand landmarks & gesture telemetry
  - /api/recognize   : PyTorch AirLetterCNN + structural + optional RapidOCR
  - /api/tts         : cached Edge-TTS neural English voice (with browser fallback)
  - /api/cameras     : DirectShow cameras & 监控程序 protection status
  - /api/progress    : persistent XP / streak / word mastery / A-Z accuracy
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(str(ROOT))

# pythonw.exe leaves sys.stdout / sys.stderr as None, which crashes uvicorn's
# DefaultFormatter (sys.stdout.isatty()). Redirect safely BEFORE heavy imports.
LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
_log_fp = None
if sys.stdout is None or sys.stderr is None:
    _log_fp = open(LOG_DIR / "server.log", "a", encoding="utf-8", buffering=1)
    if sys.stdout is None:
        sys.stdout = _log_fp
    if sys.stderr is None:
        sys.stderr = _log_fp

import asyncio
import atexit
import hashlib
import json
import re
import threading
import time
from contextlib import asynccontextmanager
from typing import Dict, List, Optional, Set

import cv2
import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from camera_worker import CameraWorker, is_monitor_running, list_video_devices, pick_default_camera
from word_bank import LETTER_TIPS, WORD_LOOKUP, WORD_PACKS, get_coaching_tip

STATIC_DIR = ROOT / "static"
ASSETS_DIR = ROOT / "assets"
DATA_DIR = ROOT / "data"
TTS_CACHE_DIR = DATA_DIR / "tts_cache"
PROGRESS_PATH = DATA_DIR / "progress.json"
SETTINGS_PATH = DATA_DIR / "settings.json"

DATA_DIR.mkdir(parents=True, exist_ok=True)
TTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)

HOST = "127.0.0.1"
PORT = 8792


def _default_progress() -> Dict[str, object]:
    return {
        "xp": 0,
        "streak": 0,
        "best_streak": 0,
        "words_completed": 0,
        "letters_correct": 0,
        "letters_total": 0,
        "mastered_words": [],
        "letter_stats": {ch: {"ok": 0, "total": 0} for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"},
        "recent_words": [],
        "last_play_date": "",
        "daily_words": 0,
    }


def _load_json(path: Path, default: dict) -> dict:
    try:
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                merged = dict(default)
                merged.update(data)
                return merged
    except Exception:
        pass
    return dict(default)


def _save_json_atomic(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(str(tmp), str(path))


class VisionRuntime:
    """Owns the single CameraWorker + HandTracker thread & frame broadcast."""

    def __init__(self) -> None:
        self.camera = CameraWorker(width=1280, height=720, fps=30)
        self.settings = _load_json(
            SETTINGS_PATH,
            {
                "pen_mode": "pinch",
                "preferred_camera": "",
                "theme": "cyan",
                "auto_commit_enabled": True,
                "auto_commit_ms": 2200,
            },
        )
        self.tracker = None
        self.recognizer = None
        self.engine_status = "loading"
        self.engine_error = ""
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._warmup_thread: Optional[threading.Thread] = None
        self._last_processed_id: int = -1
        self._latest_mirrored_jpg: Optional[bytes] = None
        self._latest_mirrored_seq: int = 0
        self._frame_cond = threading.Condition()
        self._latest_telemetry: Dict[str, object] = {
            "found": False,
            "gesture": "NONE",
            "raw_gesture": "NONE",
            "tip": None,
            "landmarks": None,
            "handedness": None,
            "pinch": 1.0,
            "cam_fps": 0.0,
            "cam_status": "starting",
            "engine_status": "loading",
            "device": None,
            "pen_mode": self.settings.get("pen_mode", "pinch"),
            "track_ms": 0.0,
        }
        self._ws_count: int = 0
        self._mjpeg_count: int = 0
        self._started = False

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        self._stop_evt.clear()
        self.engine_status = "loading"
        # Bind HTTP & open UI window in <1s; start camera + load torch/mediapipe asynchronously!
        self._thread = threading.Thread(target=self._vision_loop, name="airspell-vision", daemon=True)
        self._thread.start()
        self._warmup_thread = threading.Thread(target=self._warmup_engines, name="airspell-warmup", daemon=True)
        self._warmup_thread.start()

    def _warmup_engines(self) -> None:
        # 1) Start Integrated Webcam immediately (never touches Web Camera).
        try:
            devices = list_video_devices()
            pref = str(self.settings.get("preferred_camera", "")).strip()
            chosen: Optional[str] = None
            if pref:
                for d in devices:
                    if str(d["name"]) == pref and not d["monitor_active"]:
                        chosen = pref
                        break
            if chosen is None:
                chosen = pick_default_camera(devices)
            if chosen and not self._stop_evt.is_set():
                print(f"[AirSpell] Locking hand-tracking camera: {chosen}", flush=True)
                self.camera.start(chosen)
            else:
                print("[AirSpell] No free camera detected; mouse drawing mode ready.", flush=True)
        except Exception as exc:
            print(f"[AirSpell] Camera discovery warning: {exc}", flush=True)

        # 2) Lazy-load MediaPipe Hands and PyTorch AirLetterCNN in background.
        errs: List[str] = []
        try:
            from hand_tracker import HandTracker

            if not self._stop_evt.is_set():
                self.tracker = HandTracker(pen_mode=str(self.settings.get("pen_mode", "index")))
                print("[AirSpell] HandTracker ready.", flush=True)
        except Exception as exc:
            errs.append(f"HandTracker: {exc}")
            print(f"[AirSpell] HandTracker init warning: {exc}", flush=True)

        try:
            from recognizer import LetterRecognizer

            if not self._stop_evt.is_set():
                self.recognizer = LetterRecognizer(enable_ocr_fallback=True)
                print(f"[AirSpell] LetterRecognizer ready (val_top1={self.recognizer.val_top1}).", flush=True)
        except Exception as exc:
            errs.append(f"LetterRecognizer: {exc}")
            print(f"[AirSpell] LetterRecognizer init warning: {exc}", flush=True)

        self.engine_error = "; ".join(errs)
        self.engine_status = "ready" if (self.recognizer is not None) else "error"

    def stop(self) -> None:
        self._stop_evt.set()
        self.camera.stop()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.5)
        self._thread = None
        if self.tracker is not None:
            self.tracker.close()
            self.tracker = None
        with self._frame_cond:
            self._frame_cond.notify_all()
        self._started = False

    def _vision_loop(self) -> None:
        while not self._stop_evt.is_set():
            fid, raw_jpg, bgr = self.camera.get_latest()
            if bgr is None or fid == self._last_processed_id:
                time.sleep(0.008)
                continue
            self._last_processed_id = fid

            t0 = time.perf_counter()
            cam_status = self.camera.get_status()
            if self.tracker is not None and (self._ws_count > 0 or fid % 3 == 0):
                try:
                    out = self.tracker.process(bgr)
                except Exception as exc:
                    out = {
                        "found": False,
                        "gesture": "NONE",
                        "raw_gesture": "NONE",
                        "tip": None,
                        "landmarks": None,
                        "handedness": None,
                        "pinch": 1.0,
                        "mirrored_bgr": cv2.flip(bgr, 1),
                        "error": str(exc),
                    }
            else:
                out = {
                    "found": False,
                    "gesture": "NONE",
                    "raw_gesture": "NONE",
                    "tip": None,
                    "landmarks": None,
                    "handedness": None,
                    "pinch": 1.0,
                    "mirrored_bgr": cv2.flip(bgr, 1),
                }

            track_ms = (time.perf_counter() - t0) * 1000.0
            mirrored = out.pop("mirrored_bgr")

            # Encode mirrored MJPEG frame only when at least one viewer is connected.
            if self._mjpeg_count > 0:
                ok, enc = cv2.imencode(".jpg", mirrored, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if ok:
                    with self._frame_cond:
                        self._latest_mirrored_jpg = enc.tobytes()
                        self._latest_mirrored_seq += 1
                        self._frame_cond.notify_all()

            payload = {
                **out,
                "cam_fps": cam_status["fps"],
                "cam_status": cam_status["status"],
                "engine_status": self.engine_status,
                "hand_ready": self.tracker is not None,
                "model_ready": self.recognizer is not None and self.recognizer._model is not None,
                "device": cam_status["device"],
                "pen_mode": self.settings.get("pen_mode", "index"),
                "track_ms": round(track_ms, 1),
                "seq": fid,
                "ts": round(time.time(), 3),
            }
            with self._lock:
                self._latest_telemetry = payload

    def get_telemetry(self) -> Dict[str, object]:
        with self._lock:
            return dict(self._latest_telemetry)

    def wait_next_frame(self, last_seq: int, timeout: float = 0.5) -> tuple[int, Optional[bytes]]:
        with self._frame_cond:
            if self._latest_mirrored_seq == last_seq:
                self._frame_cond.wait(timeout=timeout)
            return self._latest_mirrored_seq, self._latest_mirrored_jpg

    def set_pen_mode(self, mode: str) -> str:
        if mode not in ("index", "pinch"):
            mode = "index"
        self.settings["pen_mode"] = mode
        if self.tracker is not None:
            self.tracker.set_pen_mode(mode)
        _save_json_atomic(SETTINGS_PATH, self.settings)
        return mode

    def update_settings(self, patch: dict) -> dict:
        if "pen_mode" in patch and patch["pen_mode"] in ("index", "pinch"):
            self.settings["pen_mode"] = patch["pen_mode"]
            if self.tracker is not None:
                self.tracker.set_pen_mode(patch["pen_mode"])
        if "theme" in patch and patch["theme"] in ("cyan", "gold", "rose", "emerald"):
            self.settings["theme"] = patch["theme"]
        if "auto_commit_enabled" in patch:
            self.settings["auto_commit_enabled"] = bool(patch["auto_commit_enabled"])
        if "auto_commit_ms" in patch:
            try:
                ms = int(patch["auto_commit_ms"])
                self.settings["auto_commit_ms"] = max(1000, min(4000, ms))
            except Exception:
                pass
        _save_json_atomic(SETTINGS_PATH, self.settings)
        return dict(self.settings)


runtime = VisionRuntime()
atexit.register(runtime.stop)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    runtime.start()
    yield
    runtime.stop()


app = FastAPI(title="AirSpell 空书英语", version="1.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
if ASSETS_DIR.exists():
    app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")


class RecognizeRequest(BaseModel):
    strokes: List[List[List[float]]] = Field(default_factory=list)
    target: Optional[str] = None
    use_ocr: bool = True


class CameraSelectRequest(BaseModel):
    device: str
    allow_monitor_override: bool = False


class ProgressUpdateRequest(BaseModel):
    xp_delta: int = 0
    streak: Optional[int] = None
    word_completed: Optional[str] = None
    letter_target: Optional[str] = None
    letter_ok: Optional[bool] = None


@app.get("/")
async def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/favicon.ico")
async def favicon():
    ico = ASSETS_DIR / "airspell.ico"
    if ico.exists():
        return FileResponse(str(ico))
    return Response(status_code=204)


@app.get("/api/bootstrap")
async def api_bootstrap():
    devices = list_video_devices()
    progress = _load_json(PROGRESS_PATH, _default_progress())
    # Ensure letter_stats has all 26 keys
    ls = progress.get("letter_stats") or {}
    for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        ls.setdefault(ch, {"ok": 0, "total": 0})
    progress["letter_stats"] = ls
    return {
        "app": "AirSpell 空书英语",
        "version": "1.0.0",
        "cameras": devices,
        "camera_status": runtime.camera.get_status(),
        "monitor_running": is_monitor_running(),
        "settings": runtime.settings,
        "engine_status": runtime.engine_status,
        "model_ready": bool(runtime.recognizer is not None and runtime.recognizer._model is not None),
        "model_val_top1": runtime.recognizer.val_top1 if runtime.recognizer is not None else None,
        "packs": WORD_PACKS,
        "letter_tips": LETTER_TIPS,
        "progress": progress,
    }


@app.get("/api/cameras")
async def api_cameras():
    return {
        "cameras": list_video_devices(),
        "camera_status": runtime.camera.get_status(),
        "monitor_running": is_monitor_running(),
    }


@app.post("/api/camera/select")
async def api_camera_select(req: CameraSelectRequest):
    devices = list_video_devices()
    target_dev = next((d for d in devices if str(d["name"]) == req.device), None)
    if target_dev is None:
        raise HTTPException(status_code=404, detail=f"未找到摄像头：{req.device}")
    if target_dev["monitor_active"] and not req.allow_monitor_override:
        return JSONResponse(
            status_code=409,
            content={
                "ok": False,
                "blocked": True,
                "detail": f"摄像头「{req.device}」正在被 外接监控占用，已自动保护。请使用内置摄像头或先停止 监控程序。",
            },
        )
    runtime.camera.start(req.device)
    runtime.settings["preferred_camera"] = req.device
    _save_json_atomic(SETTINGS_PATH, runtime.settings)
    return {"ok": True, "device": req.device, "camera_status": runtime.camera.get_status()}


@app.post("/api/camera/stop")
async def api_camera_stop():
    runtime.camera.stop()
    return {"ok": True, "camera_status": runtime.camera.get_status()}


@app.post("/api/settings")
async def api_settings(request: Request):
    patch = await request.json()
    if not isinstance(patch, dict):
        raise HTTPException(status_code=400, detail="Invalid JSON")
    updated = runtime.update_settings(patch)
    return {"ok": True, "settings": updated}


@app.post("/api/recognize")
async def api_recognize(req: RecognizeRequest):
    if runtime.recognizer is None:
        return {
            "ok": False,
            "reason": "loading",
            "letter": "",
            "confidence": 0.0,
            "top_k": [],
            "engine": "loading",
            "latency_ms": 0.0,
        }
    result = runtime.recognizer.recognize(req.strokes, use_ocr_when_uncertain=req.use_ocr)
    target = (req.target or "").strip().upper()
    if target and len(target) == 1 and target in LETTER_TIPS:
        pred = str(result.get("letter", "")).upper()
        matched = bool(result.get("ok") and pred == target)
        result["target"] = target
        result["matched"] = matched
        if result.get("ok") and not matched:
            result["coaching_tip"] = get_coaching_tip(pred, target)
        else:
            result["coaching_tip"] = ""
    return result


@app.get("/api/lookup")
async def api_lookup(word: str = Query(..., min_length=1, max_length=32)):
    key = re.sub(r"[^A-Za-z]", "", word).upper()
    if not key:
        return {"found": False, "word": ""}
    info = WORD_LOOKUP.get(key)
    if info:
        return {"found": True, "entry": info}
    return {"found": False, "word": key}


@app.post("/api/progress")
async def api_progress(req: ProgressUpdateRequest):
    prog = _load_json(PROGRESS_PATH, _default_progress())
    today = time.strftime("%Y-%m-%d")
    if prog.get("last_play_date") != today:
        prog["last_play_date"] = today
        prog["daily_words"] = 0

    if req.xp_delta:
        prog["xp"] = max(0, int(prog.get("xp", 0)) + int(req.xp_delta))

    if req.streak is not None:
        prog["streak"] = max(0, int(req.streak))
        if int(prog["streak"]) > int(prog.get("best_streak", 0)):
            prog["best_streak"] = int(prog["streak"])

    if req.letter_target and len(req.letter_target) == 1 and req.letter_target.upper().isalpha():
        ch = req.letter_target.upper()
        ls = prog.setdefault("letter_stats", {})
        entry = ls.setdefault(ch, {"ok": 0, "total": 0})
        entry["total"] = int(entry.get("total", 0)) + 1
        prog["letters_total"] = int(prog.get("letters_total", 0)) + 1
        if req.letter_ok:
            entry["ok"] = int(entry.get("ok", 0)) + 1
            prog["letters_correct"] = int(prog.get("letters_correct", 0)) + 1

    if req.word_completed:
        w = re.sub(r"[^A-Za-z]", "", req.word_completed).upper()
        if w:
            prog["words_completed"] = int(prog.get("words_completed", 0)) + 1
            prog["daily_words"] = int(prog.get("daily_words", 0)) + 1
            mastered = list(prog.get("mastered_words", []))
            if w not in mastered:
                mastered.append(w)
            prog["mastered_words"] = mastered
            recent = [x for x in list(prog.get("recent_words", [])) if x != w]
            recent.insert(0, w)
            prog["recent_words"] = recent[:40]

    _save_json_atomic(PROGRESS_PATH, prog)
    return {"ok": True, "progress": prog}


@app.post("/api/progress/reset")
async def api_progress_reset():
    prog = _default_progress()
    _save_json_atomic(PROGRESS_PATH, prog)
    return {"ok": True, "progress": prog}


@app.get("/api/tts")
async def api_tts(
    text: str = Query(..., min_length=1, max_length=240),
    voice: str = Query("en-US-AriaNeural"),
    rate: str = Query("+0%"),
):
    clean = text.strip()
    if not clean:
        raise HTTPException(status_code=400, detail="Empty text")
    if voice not in ("en-US-AriaNeural", "en-US-AndrewNeural", "en-GB-SoniaNeural", "zh-CN-XiaoxiaoNeural"):
        voice = "en-US-AriaNeural"
    if not re.fullmatch(r"[+-]\d{1,2}%", rate):
        rate = "+0%"

    key = hashlib.md5(f"{voice}|{rate}|{clean}".encode("utf-8")).hexdigest()
    mp3_path = TTS_CACHE_DIR / f"{key}.mp3"
    if not mp3_path.exists() or mp3_path.stat().st_size < 256:
        try:
            import edge_tts

            comm = edge_tts.Communicate(clean, voice=voice, rate=rate)
            tmp_path = mp3_path.with_suffix(".tmp.mp3")
            await asyncio.wait_for(comm.save(str(tmp_path)), timeout=8.0)
            if tmp_path.exists() and tmp_path.stat().st_size >= 256:
                os.replace(str(tmp_path), str(mp3_path))
            else:
                raise RuntimeError("Empty TTS output")
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"TTS unavailable: {exc}")

    return FileResponse(str(mp3_path), media_type="audio/mpeg", headers={"Cache-Control": "public, max-age=604800"})


@app.get("/api/frame.mjpeg")
async def api_frame_mjpeg(request: Request):
    runtime._mjpeg_count += 1

    async def gen():
        last_seq = -1
        try:
            while True:
                if await request.is_disconnected():
                    break
                seq, jpg = await asyncio.to_thread(runtime.wait_next_frame, last_seq, 0.4)
                if jpg is not None and seq != last_seq:
                    last_seq = seq
                    yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n"
                else:
                    await asyncio.sleep(0.02)
        finally:
            runtime._mjpeg_count = max(0, runtime._mjpeg_count - 1)

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.websocket("/ws/live")
async def ws_live(websocket: WebSocket):
    await websocket.accept()
    runtime._ws_count += 1
    last_sent_seq = -1
    try:
        # Send immediate snapshot so UI populates camera/status cleanly
        await websocket.send_json(runtime.get_telemetry())

        async def receiver():
            while True:
                raw = await websocket.receive_text()
                try:
                    msg = json.loads(raw)
                except Exception:
                    continue
                if msg.get("type") == "pen_mode":
                    runtime.set_pen_mode(str(msg.get("mode", "index")))

        recv_task = asyncio.create_task(receiver())
        try:
            while True:
                tel = runtime.get_telemetry()
                if tel.get("seq") != last_sent_seq or tel.get("cam_status") != "streaming":
                    last_sent_seq = int(tel.get("seq", -1))
                    await websocket.send_json(tel)
                await asyncio.sleep(0.022)  # ~45 Hz poll for instant 30fps delivery
        finally:
            recv_task.cancel()
    except (WebSocketDisconnect, Exception):
        pass
    finally:
        runtime._ws_count = max(0, runtime._ws_count - 1)


def main() -> None:
    uvicorn.run(
        app,
        host=HOST,
        port=PORT,
        log_level="warning",
        access_log=False,
        log_config=None,
    )


if __name__ == "__main__":
    main()
