#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import sys
from pathlib import Path


def fail(message: str) -> None:
    print(json.dumps({"error": message}, ensure_ascii=False))
    sys.exit(1)


def safe_mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def main() -> None:
    try:
        raw = json.load(sys.stdin)
    except Exception as exc:
        fail(f"Не удалось прочитать JSON из stdin: {exc}")

    inputs = raw.get("inputs")
    out_dir = raw.get("outDir")
    if not isinstance(inputs, list) or not inputs:
        fail("Ожидается массив inputs (пути к видео).")
    if not isinstance(out_dir, str) or not out_dir.strip():
        fail("Ожидается строка outDir.")

    try:
        import cv2  # type: ignore
    except ModuleNotFoundError:
        fail("Для анализа видео нужен модуль opencv-python (cv2).")

    out_root = Path(out_dir)
    frames_dir = out_root / "frames"
    safe_mkdir(frames_dir)

    # Minimal, workable extraction:
    # - extract up to MAX_FRAMES_PER_VIDEO frames per input
    # - sample uniformly across video using target_count and total_frames if available,
    #   otherwise fall back to stride by time.
    MAX_FRAMES_PER_VIDEO = 24
    FALLBACK_STRIDE_FRAMES = 30  # roughly ~1 sec at 30fps

    frames = []
    global_index = 0

    for src in inputs:
        if not isinstance(src, str) or not src.strip():
            continue
        src_path = Path(src)
        if not src_path.is_file():
            continue

        cap = cv2.VideoCapture(str(src_path))
        if not cap.isOpened():
            cap.release()
            continue

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total > 0:
            # pick evenly spaced indices (avoid first/last few frames)
            start = max(0, int(total * 0.05))
            end = max(start + 1, int(total * 0.95))
            span = max(1, end - start)
            step = max(1, span // MAX_FRAMES_PER_VIDEO)
            indices = list(range(start, end, step))[:MAX_FRAMES_PER_VIDEO]
        else:
            indices = []

        grabbed = 0

        if indices:
            for fi in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                name = f"frame_{global_index:06d}.jpg"
                dst = frames_dir / name
                ok2 = cv2.imwrite(str(dst), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                if not ok2:
                    continue
                frames.append(
                    {
                        "path": str(dst),
                        "source": str(src_path.name),
                        "index": int(global_index),
                    }
                )
                global_index += 1
                grabbed += 1
        else:
            # Fallback: sequential read with stride.
            fi = 0
            while grabbed < MAX_FRAMES_PER_VIDEO:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if fi % FALLBACK_STRIDE_FRAMES != 0:
                    fi += 1
                    continue
                name = f"frame_{global_index:06d}.jpg"
                dst = frames_dir / name
                ok2 = cv2.imwrite(str(dst), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                if not ok2:
                    fi += 1
                    continue
                frames.append(
                    {
                        "path": str(dst),
                        "source": str(src_path.name),
                        "index": int(global_index),
                    }
                )
                global_index += 1
                grabbed += 1
                fi += 1

        cap.release()

    # Write manifest for debugging / future incremental UI.
    manifest = {"frames": frames}
    try:
        (out_root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass

    print(json.dumps({"runId": "", "outDir": str(out_root), "frames": frames}, ensure_ascii=False))


if __name__ == "__main__":
    main()

