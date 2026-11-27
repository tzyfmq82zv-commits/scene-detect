"""用现有本地 Qwen2.5-VL 对完整测试视频逐窗口做九动作识别，并输出 JSON。

不修改现有 pipeline.py / app_qt.py。脚本复用 scene_detect/vlm_confirmer.py
里的 VLMConfirmer，识别类别沿用现有九动作 + normal + uncertain。

默认配置（直接运行即可用 VLM 推理整段测试视频）：
    python vlm_recognize.py

它会读取工作区里的 scene_all_categories_no_gap.mp4（50 秒），按 5 秒一个窗口切成
10 段，每段采样 8 帧交给 Qwen2.5-VL 识别，结果写到工作区根目录的
vlm_recognition.json。不使用 timeline 里的标签作为输入，避免泄漏 ground truth。

其他用法：
    python vlm_recognize.py --window 4 --frames 6
    python vlm_recognize.py --start 20 --duration 10
    python vlm_recognize.py --source "D:\\video.mp4" --output "result.json"
    python vlm_recognize.py --dry-run

输出 JSON 包含：
  - windows：每个窗口的 result（action / confidence / evidence / raw_answer）
  - events ：与现有 events.json 兼容的事件列表，便于后续接 Qt
  - summary：各动作被识别出的次数
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = SCRIPT_DIR.parent.parent.parent
DEFAULT_PROJECT = SCRIPT_DIR.parent.parent
DEFAULT_MODEL = r"D:\Models\Qwen2.5-VL-3B-Instruct"
DEFAULT_SOURCE = WORKSPACE_DIR / "scene_all_categories_no_gap.mp4"
DEFAULT_OUTPUT = WORKSPACE_DIR / "vlm_recognition.json"
DEFAULT_START = 0.0
DEFAULT_DURATION = 0.0        # 0 表示从 --start 一直读到视频结尾
DEFAULT_WINDOW = 5.0
DEFAULT_FRAMES = 8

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


def natural_key(name: str):
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", name)
    ]


def imwrite_unicode(path: Path, image: "np.ndarray") -> bool:
    """cv2.imwrite 在中文路径上会静默失败，这里用 imencode 绕开。"""
    import cv2

    ok, buf = cv2.imencode(path.suffix if path.suffix else ".jpg", image)
    if not ok:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(buf.tobytes())
    return True


def probe_duration(source: str) -> float:
    """返回视频时长；目录输入返回 0。"""
    import cv2

    src = Path(source)
    if src.is_dir():
        return 0.0
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
    cap.release()
    return frames / fps if fps > 0 else 0.0


def plan_windows(
    start: float,
    duration: float,
    video_duration: float,
    window_sec: float,
) -> list[tuple[float, float]]:
    """生成 (start_sec, end_sec) 窗口列表。duration<=0 时读到视频结尾。"""
    if window_sec <= 0:
        raise ValueError("--window must be > 0")

    start = max(0.0, float(start))
    if duration > 0:
        end = start + float(duration)
    elif video_duration > 0:
        end = min(float(video_duration), start + float(video_duration))
    else:
        # 目录输入且未指定 duration：只做一个窗口，帧数由 --frames 控制。
        return [(start, start)]

    if end <= start:
        return [(start, start + window_sec)]

    windows = []
    cursor = start
    while cursor < end - 1e-6:
        stop = min(cursor + window_sec, end)
        windows.append((round(cursor, 3), round(stop, 3)))
        cursor = stop
    return windows


def load_frames(
    source: str,
    start_sec: float,
    duration_sec: float,
    frame_count: int,
    save_dir: Path | None,
) -> tuple[list["np.ndarray"], list[int], float]:
    """返回 (BGR 帧列表, 对应帧号, 视频 fps)。目录输入时 fps=0，帧号为序号。"""
    import cv2
    import numpy as np

    src = Path(source)
    if not src.exists():
        raise FileNotFoundError(f"Source not found: {src}")

    if src.is_dir():
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        files = sorted(
            (p for p in src.iterdir() if p.is_file() and p.suffix.lower() in exts),
            key=lambda p: natural_key(p.name),
        )
        if not files:
            raise ValueError(f"No image frames found in directory: {src}")
        picks = np.linspace(0, len(files) - 1, frame_count).astype(int)
        frames = []
        indices = []
        for idx in picks:
            frame = cv2.imread(str(files[idx]))
            if frame is not None:
                frames.append(frame)
                indices.append(int(idx))
        if not frames:
            raise ValueError("Failed to decode any image frames")
        if save_dir is not None:
            for n, frame in enumerate(frames):
                imwrite_unicode(save_dir / f"frame_{n:02d}.jpg", frame)
        return frames, indices, 0.0

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {src}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    start_frame = max(0, int(round(start_sec * fps)))
    end_frame = total - 1 if total > 0 else start_frame + int(duration_sec * fps) - 1
    if duration_sec > 0:
        end_frame = min(end_frame, start_frame + max(1, int(round(duration_sec * fps))) - 1)
    if end_frame < start_frame:
        end_frame = start_frame

    if end_frame == start_frame:
        picks = np.array([start_frame], dtype=int)
    else:
        picks = np.linspace(start_frame, end_frame, frame_count).astype(int)

    frames = []
    indices = []
    for idx in picks:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if ok and frame is not None:
            frames.append(frame)
            indices.append(int(idx))
    cap.release()

    if not frames:
        raise ValueError("Failed to decode any video frames")
    if save_dir is not None:
        for n, frame in enumerate(frames):
            imwrite_unicode(save_dir / f"frame_{n:02d}.jpg", frame)
    return frames, indices, float(fps)


def import_confirmer(project: Path):
    scene_dir = project / "scene_detect"
    if not (scene_dir / "vlm_confirmer.py").exists():
        raise FileNotFoundError(
            f"vlm_confirmer.py not found under: {scene_dir}. "
            f"Use --project to point to the correct project copy."
        )
    scene_str = str(scene_dir.resolve())
    if scene_str not in sys.path:
        sys.path.insert(0, scene_str)

    from vlm_confirmer import VLMConfirmer  # type: ignore
    from adapters.vlm_check import CLASSES  # type: ignore

    return VLMConfirmer, CLASSES


def make_result(parsed: dict, classes: list[str], min_confidence: float) -> dict:
    action = str(parsed.get("action", "parse_error"))
    confidence = float(parsed.get("confidence", 0.0) or 0.0)
    evidence = str(parsed.get("evidence", ""))
    accepted = action not in {"uncertain", "parse_error"} and confidence >= min_confidence
    return {
        "action": action,
        "action_zh": ACTION_ZH.get(action, action),
        "confidence": confidence,
        "evidence": evidence,
        "raw_answer": str(parsed.get("raw_answer", "")),
        "accepted": accepted,
        "classes": classes,
    }


def make_event(result: dict, start_sec: float, end_sec: float, fps: float, mid_frame: int) -> dict:
    time_sec = (start_sec + end_sec) / 2.0
    if fps > 0 and mid_frame > 0:
        time_sec = mid_frame / fps
    return {
        "frame": int(mid_frame),
        "time_sec": round(float(time_sec), 3),
        "track_id": 0,
        "action": result["action"],
        "action_zh": result["action_zh"],
        "confidence": result["confidence"],
        "detail": (
            f"VLM 主识别 {start_sec:.1f}-{end_sec:.1f}s；证据：{result['evidence']}"
            if result["evidence"]
            else f"VLM 主识别 {start_sec:.1f}-{end_sec:.1f}s"
        ),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Full-video nine-action recognition with the existing local Qwen2.5-VL."
    )
    parser.add_argument(
        "--source",
        default=str(DEFAULT_SOURCE),
        help=f"Video file or directory of frames (default: {DEFAULT_SOURCE})",
    )
    parser.add_argument(
        "--project",
        default=str(DEFAULT_PROJECT),
        help=f"Project copy containing scene_detect/vlm_confirmer.py (default: {DEFAULT_PROJECT})",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Local Qwen2.5-VL model directory")
    parser.add_argument(
        "--start", type=float, default=DEFAULT_START,
        help=f"Start time in seconds (default: {DEFAULT_START})",
    )
    parser.add_argument(
        "--duration", type=float, default=DEFAULT_DURATION,
        help=f"Segment duration; 0 means to video end (default: {DEFAULT_DURATION})",
    )
    parser.add_argument(
        "--window", type=float, default=DEFAULT_WINDOW,
        help=f"Seconds per VLM inference window (default: {DEFAULT_WINDOW})",
    )
    parser.add_argument(
        "--frames", type=int, default=DEFAULT_FRAMES,
        help=f"Frames sampled per window (default: {DEFAULT_FRAMES})",
    )
    parser.add_argument(
        "--output", default=str(DEFAULT_OUTPUT),
        help=f"Output JSON path (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument("--save-frames", default="", help="Optional directory to save sampled frames")
    parser.add_argument("--no-4bit", action="store_true", help="Disable 4-bit loading")
    parser.add_argument("--cpu", action="store_true", help="Force CPU inference")
    parser.add_argument("--max-pixels", type=int, default=360 * 420, help="Max pixels per image")
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.5,
        help="Confidence threshold for accepted=true (does not hide the result)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only print the window plan / extract first window frames, no VLM loading",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    args.frames = max(1, args.frames)

    project = Path(args.project).resolve()
    save_dir = Path(args.save_frames).resolve() if args.save_frames else None
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    source_path = Path(args.source).resolve()
    video_duration = probe_duration(args.source)
    windows = plan_windows(args.start, args.duration, video_duration, args.window)

    base = {
        "source": str(source_path),
        "mode": "full_video" if args.duration <= 0 else "segment",
        "window_sec": args.window,
        "frames_per_window": args.frames,
        "start_sec": args.start,
        "end_sec": windows[-1][1] if windows else args.start,
        "video_duration_sec": round(video_duration, 3),
        "window_count": len(windows),
        "model": args.model,
        "project": str(project),
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "dry_run": args.dry_run,
        "windows": [],
        "events": [],
        "summary": {},
    }

    if args.dry_run:
        plan = [
            {"index": i, "start_sec": s, "end_sec": e}
            for i, (s, e) in enumerate(windows)
        ]
        base["plan"] = plan
        if windows and save_dir is not None:
            first_dir = save_dir / "window_00"
            frames, indices, fps = load_frames(
                args.source, windows[0][0], windows[0][1] - windows[0][0],
                args.frames, first_dir,
            )
            base["first_window"] = {
                "sampled_frame_indices": indices,
                "video_fps": fps,
                "frames_saved": len(frames),
            }
        output.write_text(json.dumps(base, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[dry-run] {len(windows)} windows from {args.start}s to {base['end_sec']}s")
        print(f"[dry-run] json: {output}")
        return 0

    VLMConfirmer, CLASSES = import_confirmer(project)
    confirmer = VLMConfirmer(
        model_path=args.model,
        load_in_4bit=not args.no_4bit and not args.cpu,
        max_pixels=args.max_pixels,
    )
    prompt = VLMConfirmer._prompt()

    events = []
    window_results = []
    for i, (w_start, w_end) in enumerate(windows):
        window_dir = save_dir / f"window_{i:02d}" if save_dir else None
        frames, indices, fps = load_frames(
            args.source,
            start_sec=w_start,
            duration_sec=w_end - w_start,
            frame_count=args.frames,
            save_dir=window_dir,
        )
        parsed = confirmer.classify(frames, classes=CLASSES, prompt=prompt)
        result = make_result(parsed, CLASSES, args.min_confidence)
        event = make_event(result, w_start, w_end, fps, indices[len(indices) // 2])
        window_results.append({
            "index": i,
            "start_sec": w_start,
            "end_sec": w_end,
            "sampled_frame_indices": indices,
            "result": result,
            "event": event,
        })
        events.append(event)
        print(
            f"[VLM {i + 1:02d}/{len(windows)}] {w_start:6.1f}-{w_end:6.1f}s "
            f"-> {result['action']} ({result['action_zh']}) "
            f"conf={result['confidence']:.3f} accepted={result['accepted']}"
        )

    counts = Counter(e["action"] for e in events)
    accepted_counts = Counter(
        w["result"]["action"] for w in window_results if w["result"]["accepted"]
    )
    base["windows"] = window_results
    base["events"] = events
    base["summary"] = {
        "total_windows": len(window_results),
        "action_counts": dict(counts),
        "accepted_action_counts": dict(accepted_counts),
    }
    output.write_text(json.dumps(base, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[VLM] done: {len(window_results)} windows")
    print(f"[VLM] counts: {dict(counts)}")
    print(f"[VLM] json: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
