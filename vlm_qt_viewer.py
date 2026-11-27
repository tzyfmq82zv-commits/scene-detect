"""独立 Qt 界面：回放 VLM 对整段测试视频的九动作识别结果。

不修改 app_qt.py / pipeline.py。读取 vlm_recognize.py 输出的
vlm_recognition.json，在窗口里播放原视频，并把 VLM 每个窗口的识别结果显示在
事件表和横幅上。

默认直接运行：
    python vlm_qt_viewer.py

它会读取工作区根目录的 vlm_recognition.json，并从 JSON 里的 source 字段打开
对应视频。也可以手动指定：
    python vlm_qt_viewer.py --json "D:\\result.json" --source "D:\\video.mp4"
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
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
DEFAULT_JSON = WORKSPACE_DIR / "vlm_recognition.json"
DEFAULT_VIDEO = WORKSPACE_DIR / "scene_all_categories_no_gap.mp4"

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


def to_qimage(frame: np.ndarray) -> QImage:
    """BGR ndarray -> QImage。"""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    height, width, channels = rgb.shape
    return QImage(
        rgb.data,
        width,
        height,
        channels * width,
        QImage.Format.Format_RGB888,
    ).copy()


def load_vlm_result(json_path: Path) -> tuple[dict, list[dict]]:
    if not json_path.is_file():
        raise FileNotFoundError(f"VLM result JSON not found: {json_path}")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    events: list[dict] = []
    windows = data.get("windows") or []
    for window in windows:
        event = dict(window.get("event") or {})
        if not event:
            continue
        event.setdefault(
            "time_sec",
            round(
                (float(window.get("start_sec", 0.0)) + float(window.get("end_sec", 0.0))) / 2.0,
                3,
            ),
        )
        event["window_start"] = window.get("start_sec")
        event["window_end"] = window.get("end_sec")
        event["vlm_result"] = window.get("result") or {}
        events.append(event)

    if not events:
        for item in data.get("events") or []:
            event = dict(item)
            event.setdefault("window_start", None)
            event.setdefault("window_end", None)
            event.setdefault("vlm_result", {})
            events.append(event)

    events.sort(key=lambda item: float(item.get("time_sec", 0.0)))
    return data, events


class ReplayWorker(QThread):
    """只播放视频并按时间轴发布当前 VLM 事件，不跑检测模型。"""

    frame_ready = Signal(object, object)
    status = Signal(object)
    failed = Signal(str)
    done = Signal(str)

    def __init__(self, source: str, events: list[dict]) -> None:
        super().__init__()
        self.source = source
        self.events = events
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
        interval = 1.0 / max(fps, 1.0)
        index = 0
        event_index = 0
        active = None
        started = time.time()
        last_status = 0.0

        try:
            while self._running:
                tick = time.time()
                ok, frame = cap.read()
                if not ok:
                    break

                current_time = index / fps
                while (
                    event_index < len(self.events)
                    and float(self.events[event_index].get("time_sec", 0.0)) <= current_time + 1e-6
                ):
                    active = self.events[event_index]
                    event_index += 1

                display = frame
                max_width = 720
                if display.shape[1] > max_width:
                    scale = max_width / display.shape[1]
                    display = cv2.resize(
                        display,
                        (
                            max_width,
                            max(1, int(round(display.shape[0] * scale))),
                        ),
                        interpolation=cv2.INTER_AREA,
                    )

                self.frame_ready.emit(to_qimage(display), active)

                now = time.time()
                if now - last_status >= 0.2:
                    self.status.emit({
                        "frame": index,
                        "total": total,
                        "fps": fps,
                        "time_sec": current_time,
                        "events_shown": event_index,
                    })
                    last_status = now

                index += 1
                spare = interval - (time.time() - tick)
                if spare > 0:
                    time.sleep(spare)

            elapsed = max(time.time() - started, 1e-6)
            self.done.emit(
                f"Replayed {index} frames at {index / elapsed:.1f} fps, "
                f"{event_index} VLM events shown"
            )
        except Exception as exc:  # noqa: BLE001
            import traceback
            self.failed.emit(f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc()}")
        finally:
            cap.release()


class VlmViewer(QMainWindow):
    def __init__(self, json_path: Path, source: str | None = None) -> None:
        super().__init__()
        self.setWindowTitle("VLM Recognition - Nine Actions")
        self.resize(1180, 720)

        self.json_path = json_path
        self.data: dict = {}
        self.events: list[dict] = []
        self.source = ""
        self.worker: ReplayWorker | None = None
        self._pending_image: QImage | None = None
        self._event_rows: dict[int, int] = {}
        self._last_active_id: int | None = None

        self._build_ui()
        self._load_json(json_path, source_override=source)

    # ------------------------------------------------------------------ UI

    def _build_ui(self) -> None:
        self.banner = QLabel("")
        self.banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.banner.setFixedHeight(38)
        self.banner.setStyleSheet(
            "background:#2b2b2b;color:#dddddd;font-size:15px;border-radius:4px;"
        )

        self.video_label = QLabel("No video loaded")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setMinimumSize(640, 420)
        self.video_label.setStyleSheet("background:#111;color:#888;")

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(
            ["Time (s)", "Window", "Action", "Confidence", "Evidence"]
        )
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)

        self.start_button = QPushButton("Start Replay")
        self.start_button.clicked.connect(self._toggle_run)

        self.json_button = QPushButton("Open VLM JSON…")
        self.json_button.clicked.connect(self._choose_json)

        self.video_button = QPushButton("Open Video…")
        self.video_button.clicked.connect(self._choose_video)

        self.info_label = QLabel("Waiting")
        self.info_label.setStyleSheet("color:#666;")

        controls = QHBoxLayout()
        controls.addWidget(self.start_button)
        controls.addWidget(self.json_button)
        controls.addWidget(self.video_button)
        controls.addStretch(1)
        controls.addWidget(QLabel("JSON:"))
        self.json_label = QLabel("—")
        self.json_label.setStyleSheet("color:#666;")
        controls.addWidget(self.json_label)
        controls.addWidget(QLabel("Video:"))
        self.video_label_text = QLabel("—")
        self.video_label_text.setStyleSheet("color:#666;")
        controls.addWidget(self.video_label_text)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.addWidget(QLabel("VLM events"))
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

    # --------------------------------------------------------------- 数据

    def _load_json(self, json_path: Path, source_override: str | None = None) -> None:
        try:
            data, events = load_vlm_result(json_path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Load Error", str(exc))
            return

        self.data = data
        self.events = events
        self.json_path = json_path
        self.json_label.setText(json_path.name)

        source = source_override or str(data.get("source") or "")
        if not source or not Path(source).exists():
            source = str(DEFAULT_VIDEO)
        self.source = source
        self.video_label_text.setText(Path(source).name)

        self.table.setRowCount(0)
        self._event_rows.clear()
        self._last_active_id = None

        for event in events:
            row = self.table.rowCount()
            self.table.insertRow(row)
            action = str(event.get("action", "parse_error"))
            action_zh = str(ACTION_ZH.get(action, action))

            window_start = event.get("window_start")
            window_end = event.get("window_end")
            if window_start is not None and window_end is not None:
                window_text = f"{float(window_start):.1f}-{float(window_end):.1f}"
            else:
                window_text = "—"

            result = event.get("vlm_result") or {}
            confidence = float(
                event.get("confidence") or result.get("confidence") or 0.0
            )
            evidence = str(event.get("detail") or result.get("evidence") or "")

            self.table.setItem(row, 0, QTableWidgetItem(f"{float(event.get('time_sec', 0.0)):.2f}"))
            self.table.setItem(row, 1, QTableWidgetItem(window_text))
            self.table.setItem(row, 2, QTableWidgetItem(action_zh))
            self.table.setItem(row, 3, QTableWidgetItem(f"{confidence:.3f}"))
            self.table.setItem(row, 4, QTableWidgetItem(evidence))
            self._event_rows[id(event)] = row

        summary = data.get("summary") or {}
        self.info_label.setText(
            f"Loaded {len(events)} VLM events; "
            f"{summary.get('total_windows', len(events))} windows"
        )
        self._flash_banner(f"VLM JSON loaded: {json_path.name}", color="#2b2b2b", fg="#dddddd")

    def _choose_json(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select VLM Result JSON",
            str(self.json_path.parent),
            "JSON files (*.json);;All files (*)",
        )
        if path:
            self._load_json(Path(path))

    def _choose_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Video",
            str(Path(self.source).parent),
            "Video files (*.mp4 *.avi *.mov *.mkv);;All files (*)",
        )
        if path:
            self.source = path
            self.video_label_text.setText(Path(path).name)

    # ------------------------------------------------------------------ 播放

    def _toggle_run(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait(3000)
            self.worker = None
            self.start_button.setText("Start Replay")
            self.info_label.setText("Replay stopped")
            return

        if not Path(self.source).exists():
            QMessageBox.warning(self, "Video unavailable", f"Video not found:\n{self.source}")
            return
        if not self.events:
            QMessageBox.warning(self, "No events", "The JSON contains no VLM events.")
            return

        self.worker = ReplayWorker(self.source, self.events)
        self.worker.frame_ready.connect(self._on_frame)
        self.worker.status.connect(self._on_status)
        self.worker.failed.connect(self._on_failed)
        self.worker.done.connect(self._on_done)
        self.worker.start()
        self.start_button.setText("Stop Replay")
        self.info_label.setText("Replaying...")

    def _on_frame(self, image: QImage, active: object) -> None:
        self._pending_image = image
        if active is None:
            return
        event_id = id(active)
        if event_id == self._last_active_id:
            return
        self._last_active_id = event_id

        action = str(active.get("action", "parse_error"))
        action_zh = str(ACTION_ZH.get(action, action))
        result = active.get("vlm_result") or {}
        confidence = float(active.get("confidence") or result.get("confidence") or 0.0)
        window_start = active.get("window_start")
        window_end = active.get("window_end")
        window_text = (
            f"{float(window_start):.1f}-{float(window_end):.1f}s"
            if window_start is not None and window_end is not None
            else "VLM"
        )
        self._flash_banner(
            f"VLM: {action_zh}  conf={confidence:.2f}  {window_text}"
        )
        row = self._event_rows.get(event_id)
        if row is not None:
            self.table.selectRow(row)

    def _render_pending_frame(self) -> None:
        if self._pending_image is None:
            return
        image = self._pending_image
        self._pending_image = None
        self.video_label.setPixmap(QPixmap.fromImage(image))

    def _on_status(self, info: dict) -> None:
        total = info.get("total") or "?"
        self.info_label.setText(
            f"Frame {info.get('frame', 0)}/{total}   "
            f"t={info.get('time_sec', 0.0):.1f}s   "
            f"VLM events shown: {info.get('events_shown', 0)}"
        )

    def _on_done(self, message: str) -> None:
        self.start_button.setText("Start Replay")
        self.info_label.setText(message)
        self._flash_banner("Replay finished", color="#2b2b2b", fg="#dddddd")

    def _on_failed(self, message: str) -> None:
        self.start_button.setText("Start Replay")
        self.info_label.setText("Replay failed")
        QMessageBox.critical(self, "Replay Error", message)

    def _flash_banner(
        self,
        text: str,
        color: str = "#c62828",
        fg: str = "white",
    ) -> None:
        self.banner.setText(text)
        self.banner.setStyleSheet(
            f"background:{color};color:{fg};font-size:16px;font-weight:bold;"
            "border-radius:4px;"
        )

    def closeEvent(self, event) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait(3000)
        event.accept()


def main() -> int:
    parser = argparse.ArgumentParser(description="Qt viewer for VLM recognition JSON")
    parser.add_argument(
        "--json",
        default=str(DEFAULT_JSON),
        help=f"VLM recognition JSON (default: {DEFAULT_JSON})",
    )
    parser.add_argument("--source", default="", help="Override video source")
    parser.add_argument(
        "--autostart",
        action="store_true",
        help="Start replay automatically after the window opens",
    )
    args = parser.parse_args()

    app = QApplication(sys.argv)
    window = VlmViewer(Path(args.json), source=args.source or None)
    window.show()
    if args.autostart:
        QTimer.singleShot(500, window._toggle_run)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
