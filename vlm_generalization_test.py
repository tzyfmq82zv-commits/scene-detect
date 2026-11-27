"""VLM 泛化能力验证：用独立视频（非拼接测试片）批量测九动作识别准确率。

解决的问题：
    vlm_live_viewer.py 机制上通用（不读文件名/timeline/ground truth），但到底
    "换视频准不准"需要数据证明。本脚本用你本机的 HMDB51 原始视频逐类抽样，
    让同一个 VLM 识别，输出每类准确率、总体准确率和混淆矩阵。

支持三种用法：
    1) 单个视频，只识别不评分：
       python vlm_generalization_test.py --source "D:\\some_video.mp4"
    2) 批量验证（HMDB51 按类别目录组织），目录名即 ground truth：
       python vlm_generalization_test.py --dataset-root "D:\\SceneDetection\\datasets\\hmdb51_org" --per-class 3
    3) 自定义类别（超出九动作时，如 jump/climb）：
       python vlm_generalization_test.py --source "dance.mp4" --classes "normal,dancing,jumping"

说明：
    - 从目录名读 ground truth 只用于"评分"，绝不作为 VLM 输入，避免泄漏。
    - 复用改进后的 build_prompt / robust_parse，与 vlm_live_viewer 保持一致。
    - 不修改 app_qt.py / pipeline.py / vlm_confirmer.py。
    - 默认只做语法自检；实际推理需 SC 环境 Python 运行。

输出 JSON（默认 generalization_result.json）：
    per_video / per_class_accuracy / overall_accuracy / confusion_matrix / classes
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = SCRIPT_DIR.parent.parent.parent
DEFAULT_PROJECT = SCRIPT_DIR.parent.parent
DEFAULT_MODEL = r"D:\Models\Qwen2.5-VL-3B-Instruct"
DEFAULT_DATASET = r"D:\SceneDetection\datasets\hmdb51_org"
DEFAULT_OUTPUT = WORKSPACE_DIR / "generalization_result.json"
DEFAULT_FRAMES = 12

# 数据集目录名 -> 项目九动作标签；不在表里的目录会被跳过（可用 --class-map 覆盖）。
DEFAULT_CLASS_MAP = {
    "run": "running",
    "walk": "walking",
    "fall_floor": "falling",
    "punch": "fighting",
    "sit": "sitting",
    "kick": "kicking",
    "kick_ball": "kicking",
    "wave": "waving",
    "shake_hands": "handshaking",
    "stand": "normal",
}

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def _import_shared():
    """从 vlm_live_viewer 复用提示词与解析，保证与实时脚本一致。"""
    adapters_dir = str(SCRIPT_DIR)
    if adapters_dir not in sys.path:
        sys.path.insert(0, adapters_dir)
    from vlm_live_viewer import LiveVLM, build_prompt, robust_parse  # type: ignore

    return LiveVLM, build_prompt, robust_parse, json


def parse_class_map(pairs: list[str]) -> dict[str, str]:
    result = dict(DEFAULT_CLASS_MAP)
    for item in pairs:
        if "=" not in item:
            raise SystemExit(f"--class-map expects dir=label, got: {item}")
        directory, label = item.split("=", 1)
        result[directory.strip()] = label.strip()
    return result


def load_uniform_frames(video: Path, frame_count: int):
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        cap.release()
        raise RuntimeError(f"No frames in video: {video}")
    picks = np.linspace(0, total - 1, max(1, frame_count)).astype(int)
    frames = []
    for idx in picks:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if ok and frame is not None:
            frames.append(frame)
    cap.release()
    if not frames:
        raise RuntimeError(f"Failed to decode frames: {video}")
    return frames


def collect_videos(dataset_root: Path, class_map: dict[str, str], per_class: int):
    tasks = []
    for entry in sorted(dataset_root.iterdir()):
        if not entry.is_dir():
            continue
        label = class_map.get(entry.name)
        if label is None:
            continue
        videos = sorted(
            p for p in entry.iterdir()
            if p.is_file() and p.suffix.lower() in VIDEO_EXTS
        )
        if per_class > 0:
            videos = videos[:per_class]
        for video in videos:
            tasks.append((video, label, entry.name))
    return tasks


def make_args(args):
    from types import SimpleNamespace

    return SimpleNamespace(
        model=args.model,
        no_4bit=args.no_4bit,
        cpu=args.cpu,
        max_pixels=args.max_pixels,
        max_tokens=args.max_tokens,
        project=args.project,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generalization test of VLM nine-action recognition on independent videos."
    )
    parser.add_argument("--source", default="", help="Single video: recognize only, no scoring")
    parser.add_argument("--label", default="", help="Expected label when --source is used (optional)")
    parser.add_argument(
        "--dataset-root", default=DEFAULT_DATASET,
        help=f"Class-organized dataset root (default: {DEFAULT_DATASET})",
    )
    parser.add_argument(
        "--per-class", type=int, default=3,
        help="Videos per class; 0 means all (default: 3)",
    )
    parser.add_argument("--frames", type=int, default=DEFAULT_FRAMES, help="Frames sampled per video")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Local Qwen2.5-VL model directory")
    parser.add_argument("--project", default=str(DEFAULT_PROJECT), help="Project containing vlm_confirmer.py")
    parser.add_argument("--no-4bit", action="store_true", help="Disable 4-bit loading")
    parser.add_argument("--cpu", action="store_true", help="Force CPU inference")
    parser.add_argument("--max-pixels", type=int, default=360 * 420, help="Max pixels per image")
    parser.add_argument("--max-tokens", type=int, default=192, help="VLM max_new_tokens")
    parser.add_argument(
        "--classes", default="",
        help="Comma-separated labels for --source mode, e.g. normal,running,dancing",
    )
    parser.add_argument(
        "--class-map", action="append", default=[],
        help="Override mapping dir=label (repeatable), e.g. jump=jumping",
    )
    parser.add_argument(
        "--output", default=str(DEFAULT_OUTPUT), help=f"Result JSON (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Only list the videos that would be tested; no VLM loading",
    )
    args = parser.parse_args()

    LiveVLM, build_prompt, robust_parse, json_mod = _import_shared()
    class_map = parse_class_map(args.class_map)

    if args.source:
        classes = (
            [c.strip() for c in args.classes.split(",") if c.strip()]
            if args.classes else None
        )
        if classes is None:
            from adapters.vlm_check import CLASSES  # type: ignore
            classes = list(CLASSES)
        if args.dry_run:
            print(f"[dry-run] single video: {args.source}; classes={classes}")
            return 0

        scene_dir = str((Path(args.project).resolve() / "scene_detect"))
        if scene_dir not in sys.path:
            sys.path.insert(0, scene_dir)
        vlm = LiveVLM(make_args(args), classes)
        frames = load_uniform_frames(Path(args.source), max(1, args.frames))
        result = vlm.classify(frames)
        payload = {
            "source": str(Path(args.source).resolve()),
            "expected_label": args.label or None,
            "classes": classes,
            "result": result,
            "correct": (args.label and result["action"] == args.label) or None,
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        Path(args.output).write_text(
            json_mod.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"action={result['action']}  conf={result['confidence']:.3f}")
        print(f"evidence={result['evidence']}")
        print(f"json={args.output}")
        return 0

    dataset_root = Path(args.dataset_root).resolve()
    if not dataset_root.is_dir():
        raise SystemExit(f"Dataset root not found: {dataset_root}")
    tasks = collect_videos(dataset_root, class_map, args.per_class)
    if not tasks:
        raise SystemExit(
            f"No videos collected from {dataset_root}. "
            f"Check --class-map; known dirs: {sorted(class_map)}"
        )

    print(f"[plan] {len(tasks)} videos across "
          f"{len(set(t[1] for t in tasks))} label(s)")
    if args.dry_run:
        for video, label, directory in tasks[:30]:
            print(f"  {directory:12s} -> {label:12s} {video.name}")
        return 0

    scene_dir = str((Path(args.project).resolve() / "scene_detect"))
    if scene_dir not in sys.path:
        sys.path.insert(0, scene_dir)
    from adapters.vlm_check import CLASSES  # type: ignore

    classes = list(CLASSES)
    vlm = LiveVLM(make_args(args), classes)

    per_video = []
    confusion = defaultdict(Counter)
    errors = 0
    for i, (video, expected, directory) in enumerate(tasks, 1):
        try:
            frames = load_uniform_frames(video, max(1, args.frames))
            result = vlm.classify(frames)
            predicted = result["action"]
            correct = predicted == expected
            confusion[expected][predicted] += 1
            per_video.append({
                "video": str(video),
                "directory": directory,
                "expected": expected,
                "predicted": predicted,
                "confidence": result["confidence"],
                "evidence": result["evidence"],
                "correct": correct,
            })
            print(f"[{i:03d}/{len(tasks)}] {directory:12s} gt={expected:12s} "
                  f"pred={predicted:12s} {'OK' if correct else 'WRONG'}")
        except Exception as exc:  # noqa: BLE001
            errors += 1
            print(f"[{i:03d}/{len(tasks)}] {video.name} ERROR {type(exc).__name__}: {exc}")
            per_video.append({
                "video": str(video),
                "directory": directory,
                "expected": expected,
                "predicted": "error",
                "correct": False,
                "error": f"{type(exc).__name__}: {exc}",
            })

    per_class = {}
    for label in sorted(confusion):
        total = sum(confusion[label].values())
        hit = confusion[label][label]
        per_class[label] = {
            "total": total,
            "correct": hit,
            "accuracy": round(hit / total, 4) if total else 0.0,
        }
    scored = [v for v in per_video if v["predicted"] != "error"]
    overall = (
        sum(1 for v in scored if v["correct"]) / len(scored) if scored else 0.0
    )

    payload = {
        "dataset_root": str(dataset_root),
        "class_map": class_map,
        "frames_per_video": args.frames,
        "per_class": per_class,
        "overall_accuracy": round(overall, 4),
        "scored_videos": len(scored),
        "error_videos": errors,
        "confusion_matrix": {
            gt: dict(cnt) for gt, cnt in sorted(confusion.items())
        },
        "classes": classes,
        "per_video": per_video,
        "note": "Ground truth from directory names is used for scoring only, never fed to VLM.",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json_mod.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== per-class accuracy ===")
    for label, stat in per_class.items():
        print(f"  {label:14s} {stat['correct']:>3}/{stat['total']:<3} = {stat['accuracy']:.0%}")
    print(f"overall: {overall:.0%}  ({errors} errors skipped)")
    print(f"json: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
