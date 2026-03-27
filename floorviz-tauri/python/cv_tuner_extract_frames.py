#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import sys
from pathlib import Path

import cv2

FLOORVIZ_CV_UI_PREFIX = "__FLOORVIZ_CV__"
FRAME_STRIDE = 1


def emit_cv_ui_event(run_id: str, **kwargs) -> None:
    rid = (run_id or "").strip()
    if not rid:
        return
    payload = {"schemaVersion": 1, "channel": "cv-progress", "runId": rid, **kwargs}
    sys.stdout.write(FLOORVIZ_CV_UI_PREFIX + json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def read_payload() -> dict:
    if sys.stdin is None or sys.stdin.isatty():
        return {}
    raw = sys.stdin.read()
    if not raw.strip():
        return {}
    return json.loads(raw)


def safe_stem(path_str: str) -> str:
    stem = Path(path_str).stem or "video"
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in stem)


def extract_video_frames(video_path: str, run_id: str, out_frames_dir: Path, frame_stride: int) -> tuple[int, int]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Не удалось открыть видео: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    base = safe_stem(video_path)
    frame_idx = 0
    saved = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_idx % frame_stride == 0:
                label = f"{base}_f{frame_idx:06d}"
                raw_name = f"{label}_frame_raw.png"
                raw_path = out_frames_dir / raw_name
                cv2.imwrite(str(raw_path), frame)
                saved += 1

                # Emit lightweight progress every ~25 saved frames.
                if saved == 1 or saved % 25 == 0:
                    emit_cv_ui_event(
                        run_id,
                        status="running",
                        stage="tuner_extract",
                        message=f"Раскадровка: {Path(video_path).name} • кадров: {saved}",
                        progress={"current": saved, "total": total if total > 0 else None},
                    )
            frame_idx += 1
    finally:
        cap.release()

    return saved, total


def main() -> int:
    try:
        payload = read_payload()
        run_id = str(payload.get("runId", "")).strip()
        # Rust payload currently sends validated file list as "inputs".
        selected = (
            payload.get("inputs")
            or payload.get("selectedPaths")
            or payload.get("selected_paths")
            or payload.get("videoPaths")
            or []
        )
        if not isinstance(selected, list) or not selected:
            raise RuntimeError("Пустой список inputs")
        frame_stride = int(payload.get("frameStride", FRAME_STRIDE))
        if frame_stride < 1:
            frame_stride = 1

        out_dir = Path.cwd()
        out_frames_dir = out_dir / "debug_frames_fixed" / "frames"
        out_masks_dir = out_dir / "debug_frames_fixed" / "masks"
        out_frames_dir.mkdir(parents=True, exist_ok=True)
        out_masks_dir.mkdir(parents=True, exist_ok=True)

        total_saved = 0
        for idx, video_path in enumerate(selected, start=1):
            emit_cv_ui_event(
                run_id,
                status="running",
                stage="tuner_extract",
                message=f"Раскадровка {idx}/{len(selected)}: {Path(video_path).name}",
            )
            saved, _total = extract_video_frames(str(video_path), run_id, out_frames_dir, frame_stride)
            total_saved += saved

        emit_cv_ui_event(
            run_id,
            status="running",
            stage="tuner_extract_done",
            message=f"Раскадровка завершена • сохранено кадров: {total_saved}",
        )
        return 0
    except Exception as exc:
        # Worker picks stderr text on non-zero exit.
        sys.stderr.write(f"{exc}\n")
        sys.stderr.flush()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
