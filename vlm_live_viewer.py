"""VLM 准实时识别 + Qt 回放（不修改 app_qt.py / pipeline.py / vlm_confirmer.py）。

设计说明：
    3B 规模的 Qwen2.5-VL 无法做到逐帧 25fps 推理。这里采用「准实时」方案：
    - 视频按正常速度播放，主线程/播放线程不等待模型；
    - 播放头进入某个窗口时，把该窗口的帧任务丢进队列；
    - 后台线程复用同一个已加载的 VLM 异步推理，结果回来后立刻更新界面与 JSON。
    因此界面是「边播边识别」，结果会比画面晚几秒（窗口越长越跟得上）。

本脚本同时修复了离线脚本 vlm_recognize.py 暴露的两个问题：
    1. falling 错判成 sitting：提示词强调要检查序列后半段是否倒地，并把采样帧数
       默认从 8 提到 12；对 sitting/normal 结果额外做一次「是否摔倒」快速复核。
    2. 最后一窗解析失败：VLM 输出被 max_new_tokens=64 截断且 evidence 写成数组。
       这里把 max_new_tokens 提到 192，要求 evidence 必须是单个短句字符串，并用
       容错解析器从截断的 JSON 里救回 action/confidence/evidence。

默认直接运行：
    python vlm_live_viewer.py

启动流程：
    1. 点「Load Model」，后台线程先把 Qwen2.5-VL 加载好（界面不卡住）；
    2. 看到「Model: ready」后点「Start Live Recognition」开始边播边识别。
    这样模型加载耗时不会混进检测阶段，第二个按钮在模型就绪前不可用。

常用参数：
    python vlm_live_viewer.py --window 3 --frames 10
    python vlm_live_viewer.py --source "D:\\video.mp4" --output "live.json"
    python vlm_live_viewer.py --no-fall-recheck --speed 0.5

输出 JSON（边播边增量写盘）：
    vlm_live_recognition.json，含 windows / events / summary。
"""

from __future__ import annotations

import argparse
import json
import queue
import re
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = SCRIPT_DIR.parent.parent.parent
DEFAULT_PROJECT = SCRIPT_DIR.parent.parent
DEFAULT_MODEL = r"D:\Models\Qwen2.5-VL-3B-Instruct"
DEFAULT_SOURCE = WORKSPACE_DIR / "scene_all_categories_no_gap.mp4"
DEFAULT_OUTPUT = WORKSPACE_DIR / "vlm_live_recognition.json"

DEFAULT_WINDOW = 5.0
DEFAULT_FRAMES = 16
DEFAULT_MAX_TOKENS = 192
DEFAULT_SPEED = 1.0
DEFAULT_FALL_THRESHOLD = 0.85
DEFAULT_NODDING_THRESHOLD = 0.80

# 摔倒复核必须有明确的「倒地/躺地」证据才允许改写，避免把坐着、后仰误判成摔倒。
GROUND_KEYWORDS = re.compile(
    r"(on\s+(?:the\s+)?(?:ground|floor)|lying|lay\s+down|lie\s+down|"
    r"collaps|fell\s+to|falls\s+to|down\s+on\s+the|hit\s+the\s+ground|"
    r"on\s+his\s+back|on\s+her\s+back)",
    re.I,
)

# 点头复核同样要看到"头部"证据才允许改写，避免把普通坐姿误判成点头。
HEAD_KEYWORDS = re.compile(
    r"(head|nod|up.{0,12}down|down.{0,12}up|dip|bob)",
    re.I,
)

# 分类标签统一用英文显示（与 VLM 输出的 action 一致）。
ACTION_ZH = {
    "normal": "normal",
    "running": "running",
    "falling": "falling",
    "fighting": "fighting",
    "sitting": "sitting",
    "walking": "walking",
    "kicking": "kicking",
    "waving": "waving",
    "nodding": "nodding",
    "handshaking": "handshaking",
    "uncertain": "uncertain",
    "parse_error": "parse_error",
}

ACTION_ALIASES = {
    "run": "running", "runs": "running", "ran": "running",
    "fall": "falling", "falls": "falling", "fell": "falling",
    "fight": "fighting", "fights": "fighting",
    "sit": "sitting", "sits": "sitting", "seated": "sitting", "seat": "sitting",
    "walk": "walking", "walks": "walking",
    "kick": "kicking", "kicks": "kicking",
    "wave": "waving", "waves": "waving",
    "nod": "nodding", "nods": "nodding", "noded": "nodding",
    "handshake": "handshaking", "hand shakes": "handshaking",
    "shake hands": "handshaking", "shaking hands": "handshaking",
    "shaking hands.": "handshaking", "handshakes": "handshaking",
    "stand": "normal", "standing": "normal", "idle": "normal",
    "still": "normal", "none": "normal", "nothing": "normal",
}

NODDING_PROMPT = (
    "Look at these chronological frames from one short clip. "
    "Focus on the person's HEAD. Does the head repeatedly dip down and rise up "
    "across the frames (a nodding motion), or does it stay still? "
    "A seated body with a moving head is still nodding. "
    "Answer true ONLY if you see repeated up-and-down head movement, not a single bow. "
    'Return ONLY compact JSON: {"nodding": true or false, '
    '"confidence": 0-1 number, "evidence": "one short single-line sentence describing '
    'the head movement"}. No markdown fences, no list.'
)

FALL_PROMPT = (
    "Look at these chronological frames from one short clip. "
    "Did a person LOSE BALANCE and end up LYING ON THE GROUND / FLOOR? "
    "Answer true ONLY if you clearly see the body drop and make contact with the "
    "ground/floor. "
    "Sitting on a chair, leaning back, sitting on the ground on purpose, resting, "
    "or merely being in a different position are NOT falling. "
    "When unsure, answer false. "
    'Return ONLY compact JSON: {"falling": true or false, '
    '"confidence": 0-1 number, "evidence": "one short single-line sentence that '
    'explicitly states ground/floor contact if falling is true"}. '
    "No markdown fences, no list."
)


def build_prompt(classes: list[str]) -> str:
    return (
        "These images are chronological frames from one surveillance clip. "
        "Identify the MAIN human action across the whole sequence. "
        "Choose exactly one label from: " + ", ".join(classes) + ". "
        "Use `normal` when no target action is present. "
        "`running` requires a clear fast running gait; ordinary movement is walking. "
        "`walking` is ordinary movement on foot. "
        "`sitting` is a seated posture that persists across the sequence. "
        "`falling` requires a loss of balance: ALWAYS check the LATER frames; "
        "if the person drops to or lies on the ground/floor, choose `falling` even if "
        "the early frames look like sitting or standing. "
        "`fighting` requires aggressive physical interaction, not two people standing nearby. "
        "`kicking` requires a visible leg strike. "
        "`waving` requires a raised hand moving side to side. "
        "`nodding` is repeated down-and-up head movement; a person may be seated "
        "while nodding, so look at the HEAD across the frames, not only the body "
        "posture. A seated person whose head repeatedly dips and rises is `nodding`, "
        "NOT `sitting`; a seated person with a still head is `sitting`. "
        "`handshaking` requires two people holding and moving joined hands. "
        "Use `uncertain` only when the frames are truly insufficient. "
        "Do not infer from filenames or scene background. "
        "Return ONLY one compact JSON object with exactly three keys: "
        '"action" (one label string), "confidence" (0-1 number), '
        '"evidence" (ONE short single-line string, NEVER a list). '
        "Do not use markdown code fences."
    )


# --------------------------------------------------------------------- 解析

def _strip_fences(text: str) -> str:
    s = str(text or "").strip()
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.I)
    s = re.sub(r"\s*```$", "", s)
    return s.strip()


def _extract_json_object(text: str) -> str | None:
    """提取第一个完整 JSON 对象；JSON 被截断时返回 None，交给字段级兜底。"""
    s = _strip_fences(text)
    start = s.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(s)):
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[start : i + 1]
    return None


def robust_parse(text: str, classes: list[str]) -> dict:
    """从 VLM 原始回答中解析动作；兼容 markdown 代码块、截断 JSON、evidence 数组。"""
    raw = str(text or "")
    obj = _extract_json_object(raw)
    data = None
    if obj:
        try:
            data = json.loads(obj)
        except (ValueError, TypeError):
            data = None

    action = None
    confidence = 0.0
    evidence = ""

    if isinstance(data, dict):
        action = data.get("action")
        try:
            confidence = float(data.get("confidence", 0.0) or 0.0)
        except (TypeError, ValueError):
            confidence = 0.0
        ev = data.get("evidence", "")
        if isinstance(ev, (list, tuple)):
            evidence = "; ".join(str(x) for x in ev)
        else:
            evidence = str(ev or "")
    else:
        scope = obj if obj else raw
        m = re.search(r'"action"\s*:\s*"([^"]*)"', scope, flags=re.I)
        if m:
            action = m.group(1)
        m = re.search(r'"confidence"\s*:\s*(-?\d+(?:\.\d+)?)', scope, flags=re.I)
        if m:
            try:
                confidence = float(m.group(1))
            except ValueError:
                pass
        m = re.search(r'"evidence"\s*:\s*"((?:[^"\\]|\\.)*)"', scope, flags=re.I)
        if m:
            evidence = m.group(1)
        else:
            m = re.search(r'"evidence"\s*:\s*\[([^\]]*)\]', scope, flags=re.I)
            if m:
                evidence = "; ".join(re.findall(r'"([^"]*)"', m.group(1)))
        if action is None and obj is None:
            found = [
                c for c in classes
                if re.search(r"\b" + re.escape(c) + r"\b", raw, flags=re.I)
            ]
            if len(set(found)) == 1:
                action = found[0]

    truncated = obj is None and bool(raw.strip())

    if action is None:
        return {
            "action": "parse_error",
            "action_zh": ACTION_ZH["parse_error"],
            "confidence": 0.0,
            "evidence": (evidence or raw)[:300],
            "raw_answer": raw,
            "truncated": truncated,
        }

    key = str(action).strip().lower().replace("_", " ").strip()
    key = ACTION_ALIASES.get(key, key)
    if key not in classes and key != "uncertain":
        cand = [c for c in classes if c in key]
        key = cand[0] if len(cand) == 1 else "parse_error"

    return {
        "action": key,
        "action_zh": ACTION_ZH.get(key, key),
        "confidence": round(max(0.0, min(1.0, confidence)), 4),
        "evidence": evidence[:800],
        "raw_answer": raw,
        "truncated": truncated,
    }


def parse_bool_verdict(text: str, key: str) -> dict | None:
    """解析布尔型二次复核（falling / nodding）的 JSON。"""
    raw = str(text or "")
    obj = _extract_json_object(raw)
    data = None
    if obj:
        try:
            data = json.loads(obj)
        except (ValueError, TypeError):
            data = None

    verdict = None
    confidence = 0.0
    evidence = ""

    if isinstance(data, dict):
        verdict = data.get(key)
        try:
            confidence = float(data.get("confidence", 0.0) or 0.0)
        except (TypeError, ValueError):
            confidence = 0.0
        ev = data.get("evidence", "")
        evidence = "; ".join(str(x) for x in ev) if isinstance(ev, (list, tuple)) else str(ev or "")
    else:
        scope = obj if obj else raw
        m = re.search(r'"' + re.escape(key) + r'"\s*:\s*(true|false)', scope, flags=re.I)
        if m:
            verdict = m.group(1).lower() == "true"
        m = re.search(r'"confidence"\s*:\s*(-?\d+(?:\.\d+)?)', scope, flags=re.I)
        if m:
            try:
                confidence = float(m.group(1))
            except ValueError:
                pass
        m = re.search(r'"evidence"\s*:\s*"((?:[^"\\]|\\.)*)"', scope, flags=re.I)
        if m:
            evidence = m.group(1)

    if verdict is None:
        return None
    return {
        key: bool(verdict),
        "confidence": round(max(0.0, min(1.0, confidence)), 4),
        "evidence": evidence[:400],
        "raw_answer": raw,
    }


# --------------------------------------------------------------------- 工具

def to_qimage(frame: np.ndarray) -> QImage:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w, c = rgb.shape
    return QImage(rgb.data, w, h, c * w, QImage.Format.Format_RGB888).copy()


def probe_duration(source: str) -> float:
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        return 0.0
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
    cap.release()
    return frames / fps if fps > 0 else 0.0


def plan_windows(start: float, duration: float, video_duration: float, window_sec: float) -> list[tuple[float, float]]:
    if window_sec <= 0:
        raise ValueError("--window must be > 0")
    start = max(0.0, float(start))
    if duration > 0:
        end = start + float(duration)
    elif video_duration > 0:
        end = video_duration
    else:
        return [(start, start)]
    end = max(end, start + window_sec)
    windows = []
    cursor = start
    while cursor < end - 1e-6:
        stop = min(cursor + window_sec, end)
        windows.append((round(cursor, 3), round(stop, 3)))
        cursor = stop
    return windows


def load_window_frames(
    source: str,
    start_sec: float,
    end_sec: float,
    frame_count: int,
) -> tuple[list[np.ndarray], list[int], float]:
    """从独立 VideoCapture 抽取窗口帧，不干扰播放线程。"""
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    a = max(0, int(round(start_sec * fps)))
    b = int(round(end_sec * fps)) - 1
    if total > 0:
        b = min(b, total - 1)
    if b < a:
        b = a
    picks = np.linspace(a, b, max(1, frame_count)).astype(int)
    frames: list[np.ndarray] = []
    indices: list[int] = []
    for idx in picks:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if ok and frame is not None:
            frames.append(frame)
            indices.append(int(idx))
    cap.release()
    if not frames:
        raise ValueError(f"No frames decoded for {start_sec}-{end_sec}s")
    return frames, indices, float(fps)


def make_event(result: dict, start_sec: float, end_sec: float, fps: float, mid_frame: int) -> dict:
    time_sec = (start_sec + end_sec) / 2.0
    if fps > 0 and mid_frame > 0:
        time_sec = mid_frame / fps
    evidence = str(result.get("evidence", ""))
    return {
        "frame": int(mid_frame),
        "time_sec": round(float(time_sec), 3),
        "track_id": 0,
        "action": result["action"],
        "action_zh": result["action_zh"],
        "confidence": result["confidence"],
        "detail": (
            f"VLM 准实时识别 {start_sec:.1f}-{end_sec:.1f}s；证据：{evidence}"
            if evidence
            else f"VLM 准实时识别 {start_sec:.1f}-{end_sec:.1f}s"
        ),
    }


# --------------------------------------------------------------------- 模型

class LiveVLM:
    """封装已有 VLMConfirmer：改进提示词 + 容错解析 + 摔倒复核。"""

    def __init__(self, args: argparse.Namespace, classes: list[str]) -> None:
        from vlm_confirmer import VLMConfirmer  # type: ignore

        self.classes = classes
        self.prompt = build_prompt(classes)
        self.max_new_tokens = args.max_tokens
        self.confirmer = VLMConfirmer(
            model_path=args.model,
            load_in_4bit=not args.no_4bit and not args.cpu,
            max_pixels=args.max_pixels,
        )

    def classify(self, frames: list[np.ndarray]) -> dict:
        parsed = self.confirmer.classify(
            frames,
            classes=self.classes,
            prompt=self.prompt,
            max_new_tokens=self.max_new_tokens,
        )
        return robust_parse(parsed.get("raw_answer", ""), self.classes)

    def check_fall(self, frames: list[np.ndarray]) -> dict | None:
        parsed = self.confirmer.classify(
            frames,
            classes=self.classes,
            prompt=FALL_PROMPT,
            max_new_tokens=96,
        )
        return parse_bool_verdict(parsed.get("raw_answer", ""), "falling")

    def check_nodding(self, frames: list[np.ndarray]) -> dict | None:
        parsed = self.confirmer.classify(
            frames,
            classes=self.classes,
            prompt=NODDING_PROMPT,
            max_new_tokens=96,
        )
        return parse_bool_verdict(parsed.get("raw_answer", ""), "nodding")


# --------------------------------------------------------------------- 线程

class ModelLoadWorker(QThread):
    """只负责把 VLM 加载进显存；加载完成后把实例交给主界面。"""

    loaded = Signal(object)
    status = Signal(str)
    failed = Signal(str)

    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__()
        self.args = args
        self._running = True

    def stop(self) -> None:
        self._running = False

    def run(self) -> None:
        try:
            self.status.emit("正在加载本地 Qwen2.5-VL，请稍候…")
            scene_dir = str((Path(self.args.project).resolve() / "scene_detect"))
            if scene_dir not in sys.path:
                sys.path.insert(0, scene_dir)
            from adapters.vlm_check import CLASSES  # type: ignore

            vlm = LiveVLM(self.args, list(CLASSES))
            if not self._running:
                return
            self.status.emit("模型加载完成，可以开始检测")
            self.loaded.emit(vlm)
        except Exception as exc:  # noqa: BLE001
            import traceback
            self.failed.emit(f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc()}")


class InferenceWorker(QThread):
    """复用已加载的 VLM，只在播放触发窗口后做异步推理。"""

    result_ready = Signal(int, dict, dict)
    status = Signal(str)
    failed = Signal(str)
    finished = Signal(str)

    def __init__(
        self,
        vlm: LiveVLM,
        args: argparse.Namespace,
        jobs: queue.Queue,
        windows: list[tuple[float, float]],
    ) -> None:
        super().__init__()
        self.vlm = vlm
        self.args = args
        self.jobs = jobs
        self.windows = windows
        self._running = True
        self.finish_when_idle = False

    def stop(self) -> None:
        self._running = False

    @staticmethod
    def _fallback_result(reason: str, action: str = "uncertain") -> dict:
        return {
            "action": action,
            "action_zh": ACTION_ZH.get(action, action),
            "confidence": 0.0,
            "evidence": f"本窗推理失败已跳过，检测继续：{reason}",
            "raw_answer": "",
            "accepted": False,
            "error": True,
        }

    def _infer_one(self, idx: int, start: float, end: float) -> tuple[dict, dict]:
        """单个窗口的完整推理；任何一步异常都在这里降级，绝不向外抛。"""
        frames, indices, fps = load_window_frames(
            self.args.source, start, end, self.args.frames
        )
        result = self.vlm.classify(frames)
        result["error"] = False
        result["accepted"] = (
            result["action"] not in {"uncertain", "parse_error"}
            and result["confidence"] >= self.args.min_confidence
        )

        # 每个复核各自隔离：复核失败只记录，不影响主分类结果。
        if result["action"] in {"sitting", "normal"} and not self.args.no_fall_recheck:
            try:
                verdict = self.vlm.check_fall(frames)
                evidence_text = str(verdict.get("evidence", "")) if verdict else ""
                has_ground = bool(GROUND_KEYWORDS.search(evidence_text))
                passed = bool(
                    verdict
                    and verdict["falling"]
                    and verdict["confidence"] >= self.args.fall_threshold
                    and has_ground
                )
                result["fall_recheck"] = {
                    "verdict": verdict,
                    "ground_evidence": has_ground,
                    "overridden": passed,
                }
                if passed:
                    result["action"] = "falling"
                    result["action_zh"] = ACTION_ZH["falling"]
                    result["confidence"] = round(
                        max(result["confidence"], verdict["confidence"]), 4
                    )
                    result["accepted"] = True
                    result["evidence"] = (
                        f"{result['evidence']} | 摔倒复核：{evidence_text}".strip(" |")
                    )
            except Exception as exc:  # noqa: BLE001
                result["fall_recheck"] = {"error": f"{type(exc).__name__}: {exc}"}

        # sitting 常常是 nodding 的"外壳"：人坐着但头在动。单独问一次头部运动。
        if result["action"] == "sitting" and not self.args.no_nodding_recheck:
            try:
                verdict = self.vlm.check_nodding(frames)
                evidence_text = str(verdict.get("evidence", "")) if verdict else ""
                has_head = bool(HEAD_KEYWORDS.search(evidence_text))
                passed = bool(
                    verdict
                    and verdict["nodding"]
                    and verdict["confidence"] >= self.args.nodding_threshold
                    and has_head
                )
                result["nodding_recheck"] = {
                    "verdict": verdict,
                    "head_evidence": has_head,
                    "overridden": passed,
                }
                if passed:
                    result["action"] = "nodding"
                    result["action_zh"] = ACTION_ZH["nodding"]
                    result["confidence"] = round(
                        max(result["confidence"], verdict["confidence"]), 4
                    )
                    result["accepted"] = True
                    result["evidence"] = (
                        f"{result['evidence']} | 点头复核：{evidence_text}".strip(" |")
                    )
            except Exception as exc:  # noqa: BLE001
                result["nodding_recheck"] = {"error": f"{type(exc).__name__}: {exc}"}

        event = make_event(result, start, end, fps, indices[len(indices) // 2])
        return result, event

    def run(self) -> None:
        self.status.emit("VLM 已就绪；播放到新窗口时自动推理")

        done = 0
        failed = 0
        while self._running:
            if self.finish_when_idle and self.jobs.empty():
                break
            try:
                job = self.jobs.get(timeout=0.2)
            except queue.Empty:
                continue
            idx, start, end = job

            # 关键：单窗失败绝不终止整个循环，降级后继续下一个窗口。
            try:
                result, event = self._infer_one(idx, start, end)
            except Exception as exc:  # noqa: BLE001
                failed += 1
                reason = f"{type(exc).__name__}: {exc}"
                result = self._fallback_result(reason)
                event = make_event(result, start, end, 0.0, 0)
                self.status.emit(f"窗口 {idx + 1} 推理失败，已跳过并继续：{reason}")

            self.result_ready.emit(idx, result, event)
            done += 1

        self.finished.emit(f"VLM 推理完成：处理 {done} 个窗口，失败跳过 {failed} 个")


class PlaybackWorker(QThread):
    frame_ready = Signal(object)
    window_started = Signal(int, float, float)
    status = Signal(dict)
    failed = Signal(str)
    done = Signal(str)

    def __init__(
        self,
        source: str,
        windows: list[tuple[float, float]],
        jobs: queue.Queue,
        speed: float,
    ) -> None:
        super().__init__()
        self.source = source
        self.windows = windows
        self.jobs = jobs
        self.speed = speed
        self._running = True

    def stop(self) -> None:
        self._running = False

    def run(self) -> None:
        cap = cv2.VideoCapture(str(self.source))
        if not cap.isOpened():
            self.failed.emit(f"Cannot open video: {self.source}")
            return

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        interval = 1.0 / max(fps * self.speed, 1e-3)
        next_window = 0
        frame_no = 0
        started = time.time()

        try:
            while self._running:
                tick = time.time()
                ok, frame = cap.read()
                if not ok:
                    break
                current = frame_no / fps

                while next_window < len(self.windows) and current + 1e-6 >= self.windows[next_window][0]:
                    s, e = self.windows[next_window]
                    self.window_started.emit(next_window, s, e)
                    self.jobs.put((next_window, s, e))
                    next_window += 1

                display = frame
                if display.shape[1] > 720:
                    scale = 720 / display.shape[1]
                    display = cv2.resize(
                        display,
                        (720, max(1, int(round(display.shape[0] * scale)))),
                        interpolation=cv2.INTER_AREA,
                    )
                self.frame_ready.emit(to_qimage(display))

                frame_no += 1
                if frame_no % 5 == 0:
                    self.status.emit({
                        "frame": frame_no,
                        "total": total,
                        "time_sec": current,
                        "windows_triggered": next_window,
                    })
                spare = interval - (time.time() - tick)
                if spare > 0:
                    time.sleep(spare)

            elapsed = max(time.time() - started, 1e-6)
            self.done.emit(
                f"播放完成：{frame_no} 帧，{frame_no / elapsed:.1f} fps，"
                f"已触发 {next_window}/{len(self.windows)} 个识别窗口"
            )
        except Exception as exc:  # noqa: BLE001
            import traceback
            self.failed.emit(f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc()}")
        finally:
            cap.release()


# --------------------------------------------------------------------- 界面

class LiveViewer(QMainWindow):
    def __init__(self, args: argparse.Namespace, windows: list[tuple[float, float]]) -> None:
        super().__init__()
        self.args = args
        self.windows = windows
        self.setWindowTitle("VLM Live Recognition - Nine Actions")
        self.resize(1180, 720)

        self.slots: dict[int, dict] = {}
        self._current_idx: int | None = None
        self._last_image: QImage | None = None
        self.vlm: LiveVLM | None = None
        self.load_worker: ModelLoadWorker | None = None
        self.playback: PlaybackWorker | None = None
        self.inference: InferenceWorker | None = None
        self.jobs: queue.Queue = queue.Queue()

        self._build_ui()
        self._flash_banner(
            f"共 {len(windows)} 个窗口 × {args.frames} 帧；请先 Load Model，再 Start",
            color="#37474f",
        )

    def _build_ui(self) -> None:
        self.banner = QLabel("")
        self.banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.banner.setFixedHeight(38)

        self.video_label = QLabel("No video loaded")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setMinimumSize(640, 420)
        self.video_label.setStyleSheet("background:#111;color:#888;")

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(
            ["Time (s)", "Window", "Action", "Confidence", "Evidence"]
        )
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)

        self.load_button = QPushButton("Load Model")
        self.load_button.clicked.connect(self._toggle_load)

        self.start_button = QPushButton("Start Live Recognition")
        self.start_button.setEnabled(False)
        self.start_button.clicked.connect(self._toggle_run)

        self.video_button = QPushButton("Open Video…")
        self.video_button.clicked.connect(self._choose_video)

        self.info_label = QLabel("Waiting")
        self.info_label.setStyleSheet("color:#555;")

        self.model_label = QLabel("Model: not loaded")
        self.model_label.setStyleSheet("color:#999;")

        controls = QHBoxLayout()
        controls.addWidget(self.load_button)
        controls.addWidget(self.start_button)
        controls.addWidget(self.video_button)
        controls.addStretch(1)
        controls.addWidget(self.model_label)
        controls.addWidget(QLabel("Video:"))
        self.source_label = QLabel(Path(self.args.source).name)
        self.source_label.setStyleSheet("color:#555;")
        controls.addWidget(self.source_label)
        controls.addWidget(QLabel("Output:"))
        self.output_label = QLabel(Path(self.args.output).name)
        self.output_label.setStyleSheet("color:#555;")
        controls.addWidget(self.output_label)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.addWidget(QLabel("VLM live events"))
        right_layout.addWidget(self.table, 1)
        right_layout.addWidget(self.info_label)
        right.setFixedWidth(430)

        left = QVBoxLayout()
        left.addWidget(self.banner)
        left.addWidget(self.video_label, 1)

        body = QHBoxLayout()
        body.addLayout(left, 1)
        body.addWidget(right)

        root = QVBoxLayout()
        root.addLayout(body, 1)
        root.addLayout(controls)

        container = QWidget()
        container.setLayout(root)
        self.setCentralWidget(container)

        self.render_timer = QTimer(self)
        self.render_timer.setInterval(40)
        self.render_timer.timeout.connect(self._render_pending_frame)
        self.render_timer.start()

    # ------------------------------------------------------------ 控制

    def _toggle_load(self) -> None:
        if self.load_worker is not None and self.load_worker.isRunning():
            self.load_worker.stop()
            self.load_worker.wait(3000)
            self.load_worker = None
            self.load_button.setText("Load Model")
            self.model_label.setText("Model: loading cancelled")
            self.model_label.setStyleSheet("color:#999;")
            self.info_label.setText("模型加载已取消")
            return

        if self.vlm is not None:
            QMessageBox.information(self, "Model ready", "模型已加载，直接点击 Start 即可。")
            return

        self.load_button.setText("Cancel Loading")
        self.model_label.setText("Model: loading…")
        self.model_label.setStyleSheet("color:#ef6c00;font-weight:bold;")
        self.info_label.setText("正在加载本地 Qwen2.5-VL，请稍候…")
        self.load_worker = ModelLoadWorker(self.args)
        self.load_worker.status.connect(self._on_load_status)
        self.load_worker.loaded.connect(self._on_model_loaded)
        self.load_worker.failed.connect(self._on_load_failed)
        self.load_worker.start()

    def _on_load_status(self, text: str) -> None:
        self.info_label.setText(text)

    def _on_model_loaded(self, vlm: LiveVLM) -> None:
        self.vlm = vlm
        self.load_worker = None
        self.load_button.setText("Model Loaded")
        self.load_button.setEnabled(False)
        self.start_button.setEnabled(True)
        self.model_label.setText("Model: ready")
        self.model_label.setStyleSheet("color:#2e7d32;font-weight:bold;")
        self.info_label.setText("模型已就绪，点击 Start Live Recognition 开始检测")
        self._flash_banner("模型加载完成，可以开始检测", color="#2e7d32")

    def _on_load_failed(self, text: str) -> None:
        self.load_worker = None
        self.load_button.setText("Load Model")
        self.model_label.setText("Model: load failed")
        self.model_label.setStyleSheet("color:#c62828;font-weight:bold;")
        self.info_label.setText("模型加载失败")
        QMessageBox.critical(self, "Model load error", text)

    def _toggle_run(self) -> None:
        running = (self.playback is not None and self.playback.isRunning()) or (
            self.inference is not None and self.inference.isRunning()
        )
        if running:
            self._stop_workers()
            self.start_button.setText("Start Live Recognition")
            self.info_label.setText("已停止；结果已保存到 JSON")
            return

        if self.vlm is None:
            QMessageBox.warning(self, "Model not loaded", "请先点击 Load Model 完成模型加载。")
            return

        if not Path(self.args.source).exists():
            QMessageBox.warning(self, "Video unavailable", f"视频不存在：\n{self.args.source}")
            return

        self.slots.clear()
        self.table.setRowCount(0)
        self._current_idx = None
        self.jobs = queue.Queue()

        self.inference = InferenceWorker(self.vlm, self.args, self.jobs, self.windows)
        self.inference.result_ready.connect(self._on_result)
        self.inference.status.connect(self._on_inference_status)
        self.inference.failed.connect(self._on_failed)
        self.inference.finished.connect(self._on_inference_finished)

        self.playback = PlaybackWorker(self.args.source, self.windows, self.jobs, self.args.speed)
        self.playback.frame_ready.connect(self._on_frame)
        self.playback.window_started.connect(self._on_window_started)
        self.playback.status.connect(self._on_playback_status)
        self.playback.failed.connect(self._on_failed)
        self.playback.done.connect(self._on_playback_done)

        self.inference.start()
        self.playback.start()
        self.start_button.setText("Stop Recognition")
        self.info_label.setText("正在播放；VLM 已预热，窗口触发即推理…")

    def _stop_workers(self) -> None:
        if self.playback is not None and self.playback.isRunning():
            self.playback.stop()
            self.playback.wait(3000)
        if self.inference is not None and self.inference.isRunning():
            self.inference.stop()
            self.inference.wait(3000)
        self._save_json()

    def _choose_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Video",
            str(Path(self.args.source).parent),
            "Video files (*.mp4 *.avi *.mov *.mkv);;All files (*)",
        )
        if path:
            self.args.source = path
            self.source_label.setText(Path(path).name)

    # ------------------------------------------------------------ 回调

    def _on_frame(self, image: QImage) -> None:
        self._last_image = image

    def _render_pending_frame(self) -> None:
        if self._last_image is None:
            return
        image = self._last_image
        self._last_image = None
        self.video_label.setPixmap(QPixmap.fromImage(image))

    def _on_window_started(self, idx: int, start: float, end: float) -> None:
        row = self.table.rowCount()
        self.table.insertRow(row)
        self.table.setItem(row, 0, QTableWidgetItem(f"{(start + end) / 2:.2f}"))
        self.table.setItem(row, 1, QTableWidgetItem(f"{start:.1f}-{end:.1f}"))
        self.table.setItem(row, 2, QTableWidgetItem("识别中…"))
        self.table.setItem(row, 3, QTableWidgetItem("—"))
        self.table.setItem(row, 4, QTableWidgetItem("等待 VLM 返回"))
        self.slots[idx] = {
            "start": start, "end": end, "row": row,
            "result": None, "event": None, "status": "running",
            "wall_start": time.time(),
        }
        self._current_idx = idx
        self.table.selectRow(row)
        self._flash_banner(
            f"窗口 {idx + 1}/{len(self.windows)} 识别中…  {start:.1f}-{end:.1f}s",
            color="#455a64",
        )

    def _on_result(self, idx: int, result: dict, event: dict) -> None:
        slot = self.slots.get(idx)
        if slot is None:
            return
        slot["result"] = result
        slot["event"] = event
        slot["status"] = "done"
        row = slot["row"]
        action_zh = str(ACTION_ZH.get(result["action"], result["action"]))
        self.table.setItem(row, 2, QTableWidgetItem(action_zh))
        self.table.setItem(row, 3, QTableWidgetItem(f"{result['confidence']:.3f}"))
        self.table.setItem(row, 4, QTableWidgetItem(str(result.get("evidence", ""))))

        if result.get("error"):
            self.table.item(row, 2).setForeground(Qt.GlobalColor.darkRed)
        if self._current_idx == idx:
            color = "#2e7d32" if result["action"] == "normal" else "#c62828"
            if result["action"] in {"uncertain", "parse_error"} or result.get("error"):
                color = "#6d4c41"
            self._flash_banner(
                f"VLM: {action_zh}  conf={result['confidence']:.2f}  "
                f"{slot['start']:.1f}-{slot['end']:.1f}s",
                color=color,
            )

        done = sum(1 for s in self.slots.values() if s["status"] == "done")
        errors = sum(1 for s in self.slots.values() if (s.get("result") or {}).get("error"))
        latency = time.time() - slot["wall_start"]
        tags = []
        if result.get("error"):
            tags.append("（本窗失败已跳过）")
        if result.get("truncated"):
            tags.append("（截断已兜底）")
        fr = result.get("fall_recheck") or {}
        if fr.get("overridden"):
            tags.append("（摔倒复核已生效）")
        nr = result.get("nodding_recheck") or {}
        if nr.get("overridden"):
            tags.append("（点头复核已生效）")
        self.info_label.setText(
            f"已完成 {done}/{len(self.windows)} 窗口"
            + (f"，失败跳过 {errors}" if errors else "")
            + f"；本窗 {latency:.1f}s" + "".join(tags)
        )
        self._save_json()

    def _on_playback_status(self, info: dict) -> None:
        total = info.get("total") or "?"
        done = sum(1 for s in self.slots.values() if s["status"] == "done")
        self.info_label.setText(
            f"Frame {info.get('frame', 0)}/{total}  t={info.get('time_sec', 0.0):.1f}s  "
            f"触发 {info.get('windows_triggered', 0)}/{len(self.windows)} 窗口；"
            f"VLM 完成 {done}"
        )

    def _on_inference_status(self, text: str) -> None:
        self.info_label.setText(text)

    def _on_playback_done(self, text: str) -> None:
        if self.inference is not None:
            self.inference.finish_when_idle = True
        self.info_label.setText(text + "；等待后台 VLM 收尾…")

    def _on_inference_finished(self, text: str) -> None:
        if self.playback is None or not self.playback.isRunning():
            self.start_button.setText("Start Live Recognition")
            self.info_label.setText(text + "；结果已保存")
            self._save_json()

    def _on_failed(self, text: str) -> None:
        # 只记录并继续，不弹模态框、不停线程；单窗异常已在推理线程内部降级处理。
        # 这里只处理播放/推理线程的致命异常，尽量让已经启动的检测跑完。
        self.info_label.setText("运行中出现异常（已记录，尽量继续）：" + text.splitlines()[0])
        self._flash_banner("运行异常，尝试继续…", color="#6d4c41")

    def _flash_banner(self, text: str, color: str = "#c62828", fg: str = "white") -> None:
        self.banner.setText(text)
        self.banner.setStyleSheet(
            f"background:{color};color:{fg};font-size:15px;font-weight:bold;border-radius:4px;"
        )

    # ------------------------------------------------------------ 落盘

    def _save_json(self) -> None:
        windows = []
        events = []
        for idx in sorted(self.slots):
            slot = self.slots[idx]
            window = {
                "index": idx,
                "start_sec": slot["start"],
                "end_sec": slot["end"],
                "status": slot["status"],
            }
            if slot["result"] is not None:
                window["result"] = slot["result"]
            if slot["event"] is not None:
                window["event"] = slot["event"]
                events.append(slot["event"])
            windows.append(window)

        counts = Counter(event["action"] for event in events)
        data = {
            "source": str(Path(self.args.source).resolve()),
            "mode": "live_playback",
            "window_sec": self.args.window,
            "frames_per_window": self.args.frames,
            "max_new_tokens": self.args.max_tokens,
            "fall_recheck": not self.args.no_fall_recheck,
            "nodding_recheck": not self.args.no_nodding_recheck,
            "model": self.args.model,
            "project": str(Path(self.args.project).resolve()),
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "window_count": len(self.windows),
            "windows": windows,
            "events": events,
            "summary": {
                "finished_windows": len(events),
                "action_counts": dict(counts),
            },
        }
        path = Path(self.args.output).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def closeEvent(self, event) -> None:
        if self.load_worker is not None and self.load_worker.isRunning():
            self.load_worker.stop()
            self.load_worker.wait(3000)
        self._stop_workers()
        event.accept()


# --------------------------------------------------------------------- CLI

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Play video at normal speed while running VLM recognition asynchronously per window."
    )
    parser.add_argument("--source", default=str(DEFAULT_SOURCE), help="Video file")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output JSON (written incrementally)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Local Qwen2.5-VL model directory")
    parser.add_argument(
        "--project", default=str(DEFAULT_PROJECT),
        help="Project copy containing scene_detect/vlm_confirmer.py",
    )
    parser.add_argument("--window", type=float, default=DEFAULT_WINDOW, help="Seconds per inference window")
    parser.add_argument("--frames", type=int, default=DEFAULT_FRAMES, help="Frames sampled per window")
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help="VLM max_new_tokens")
    parser.add_argument("--speed", type=float, default=DEFAULT_SPEED, help="Playback speed multiplier")
    parser.add_argument("--min-confidence", type=float, default=0.5, help="accepted threshold")
    parser.add_argument(
        "--fall-threshold", type=float, default=DEFAULT_FALL_THRESHOLD,
        help="Confidence needed for the falling recheck to override sitting/normal",
    )
    parser.add_argument(
        "--no-fall-recheck", action="store_true",
        help="Disable the extra falling check on sitting/normal results",
    )
    parser.add_argument(
        "--nodding-threshold", type=float, default=DEFAULT_NODDING_THRESHOLD,
        help="Confidence needed for the nodding recheck to override sitting",
    )
    parser.add_argument(
        "--no-nodding-recheck", action="store_true",
        help="Disable the extra head-movement check on sitting results",
    )
    parser.add_argument("--no-4bit", action="store_true", help="Disable 4-bit loading")
    parser.add_argument("--cpu", action="store_true", help="Force CPU inference")
    parser.add_argument("--max-pixels", type=int, default=360 * 420, help="Max pixels per image")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    args.frames = max(1, args.frames)
    if not Path(args.source).exists():
        raise SystemExit(f"Video not found: {args.source}")

    duration = probe_duration(args.source)
    windows = plan_windows(0.0, 0.0, duration, args.window)
    if not windows:
        raise SystemExit("No windows planned from the video")

    app = QApplication(sys.argv)
    viewer = LiveViewer(args, windows)
    viewer.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
