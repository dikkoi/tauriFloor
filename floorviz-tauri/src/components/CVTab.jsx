import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";

function formatBytes(bytes) {
  if (!Number.isFinite(bytes)) return "";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

function formatTime(ms) {
  if (!Number.isFinite(ms) || ms <= 0) return "";
  return new Date(ms).toLocaleString();
}

export function CVTab() {
  const [items, setItems] = useState([]);
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState("Ожидание чтения папки…");
  const [selected, setSelected] = useState(() => new Set());
  const [bulkActive, setBulkActive] = useState(false);
  const [analyzeBusy, setAnalyzeBusy] = useState(false);
  const [frames, setFrames] = useState([]);
  const [activeFrameIdx, setActiveFrameIdx] = useState(0);
  const [previewSrc, setPreviewSrc] = useState("");
  const [previewMode, setPreviewMode] = useState("overlay"); // "overlay" | "mask"
  const [thumbVersion, setThumbVersion] = useState(0); // force rerender when cache fills

  const shellRef = useRef(null);
  const draggingRef = useRef(false);
  const dragModeRef = useRef("add"); // "add" | "remove"
  const bulkActiveRef = useRef(false);
  const pointerSessionRef = useRef(null); // { pointerId, path, startX, startY, didDrag, startWasSelected }
  const imageCacheRef = useRef(new Map()); // path -> dataUrl

  const selectedCount = selected.size;

  const load = useCallback(async () => {
    setBusy(true);
    setStatus("Читаю папку openCV/videos…");
    try {
      const files = await invoke("list_cv_videos");
      const normalized = Array.isArray(files) ? files : [];
      setItems(normalized);
      setStatus(normalized.length ? `Файлов: ${normalized.length}` : "Папка пустая.");
    } catch (e) {
      setItems([]);
      setStatus(`Ошибка: ${String(e?.message ?? e)}`);
    } finally {
      setBusy(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  useEffect(() => {
    const onPointerUp = () => {
      draggingRef.current = false;
    };
    window.addEventListener("pointerup", onPointerUp);
    window.addEventListener("pointercancel", onPointerUp);
    return () => {
      window.removeEventListener("pointerup", onPointerUp);
      window.removeEventListener("pointercancel", onPointerUp);
    };
  }, []);

  useEffect(() => {
    bulkActiveRef.current = bulkActive;
  }, [bulkActive]);

  useEffect(() => {
    const onPointerDown = (e) => {
      const root = shellRef.current;
      if (!root) return;
      if (root.contains(e.target)) return;
      setSelected(new Set());
      setBulkActive(false);
    };
    window.addEventListener("pointerdown", onPointerDown, true);
    return () => window.removeEventListener("pointerdown", onPointerDown, true);
  }, []);

  const sortedItems = useMemo(() => {
    return [...items].sort((a, b) => String(a?.name ?? "").localeCompare(String(b?.name ?? "")));
  }, [items]);

  const bulkLabel = bulkActive ? "bulk: клики добавляют/убирают" : "клик выбирает один";

  const resolveImage = useCallback(async (path) => {
    if (!path) return "";
    const cached = imageCacheRef.current.get(path);
    if (cached) return cached;
    const dataUrl = await invoke("read_image_data_url", { path });
    if (typeof dataUrl === "string" && dataUrl.startsWith("data:")) {
      imageCacheRef.current.set(path, dataUrl);
      setThumbVersion((v) => v + 1);
      return dataUrl;
    }
    return "";
  }, []);

  useEffect(() => {
    if (!frames?.length) return;
    const maxPreload = Math.min(18, frames.length);
    const toPreload = frames
      .slice(0, maxPreload)
      .map((f) => f?.debugFramePath)
      .filter(Boolean);
    let cancelled = false;
    (async () => {
      for (const p of toPreload) {
        if (cancelled) return;
        if (!imageCacheRef.current.get(p)) {
          try {
            // eslint-disable-next-line no-await-in-loop
            await resolveImage(p);
          } catch {
            // ignore
          }
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [frames, resolveImage]);

  const handleAnalyze = useCallback(async () => {
    const selectedPaths = Array.from(selected);
    if (!selectedPaths.length) {
      setStatus("Нужно выбрать хотя бы один файл для анализа.");
      return;
    }

    setAnalyzeBusy(true);
    setStatus("Запускаю анализ выбранных видео…");
    setFrames([]);
    setPreviewSrc("");
    setActiveFrameIdx(0);
    setPreviewMode("overlay");
    imageCacheRef.current = new Map();
    setThumbVersion((v) => v + 1);

    try {
      const result = await invoke("analyze_cv_videos", { selectedPaths });
      const normalized = Array.isArray(result?.frames) ? result.frames : [];
      setFrames(normalized);
      setStatus(
        normalized.length
          ? `Анализ завершён • кадров: ${normalized.length}`
          : "Анализ завершён, но кадры не были созданы."
      );
      setActiveFrameIdx(0);
    } catch (e) {
      setFrames([]);
      setPreviewSrc("");
      setStatus(`Ошибка анализа: ${String(e?.message ?? e)}`);
    } finally {
      setAnalyzeBusy(false);
    }
  }, [selected]);

  useEffect(() => {
    const active = frames?.[activeFrameIdx];
    const path = previewMode === "mask" ? active?.debugMaskPath : active?.debugFramePath;
    if (!path) return;
    let cancelled = false;
    resolveImage(path)
      .then((src) => {
        if (!cancelled) setPreviewSrc(src);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [activeFrameIdx, frames, previewMode, resolveImage]);

  const applySelection = useCallback((path) => {
    if (!path) return;
    setSelected((prev) => {
      const next = new Set(prev);
      if (dragModeRef.current === "remove") next.delete(path);
      else next.add(path);
      return next;
    });
  }, []);

  const handleItemPointerDown = useCallback(
    (e, item) => {
      e.preventDefault();
      const path = item?.path;
      if (!path) return;

      pointerSessionRef.current = {
        pointerId: e.pointerId,
        path,
        startX: e.clientX,
        startY: e.clientY,
        didDrag: false,
        startWasSelected: selected.has(path),
      };

      const onMove = (ev) => {
        const session = pointerSessionRef.current;
        if (!session || ev.pointerId !== session.pointerId) return;

        const dx = ev.clientX - session.startX;
        const dy = ev.clientY - session.startY;
        const moved = Math.hypot(dx, dy);
        if (session.didDrag || moved < 6) return;

        session.didDrag = true;
        draggingRef.current = true;
        setBulkActive(true);
        dragModeRef.current = session.startWasSelected ? "remove" : "add";
        applySelection(session.path);
      };

      const onUp = (ev) => {
        const session = pointerSessionRef.current;
        if (!session || ev.pointerId !== session.pointerId) return;
        pointerSessionRef.current = null;
        window.removeEventListener("pointermove", onMove, true);
        window.removeEventListener("pointerup", onUp, true);
        window.removeEventListener("pointercancel", onUp, true);
        draggingRef.current = false;

        if (session.didDrag) return;

        if (bulkActiveRef.current) {
          setSelected((prev) => {
            const next = new Set(prev);
            if (next.has(session.path)) next.delete(session.path);
            else next.add(session.path);
            return next;
          });
          return;
        }

        setSelected(new Set([session.path]));
        setBulkActive(false);
      };

      window.addEventListener("pointermove", onMove, true);
      window.addEventListener("pointerup", onUp, true);
      window.addEventListener("pointercancel", onUp, true);
    },
    [applySelection, selected]
  );

  const handleItemPointerEnter = useCallback(
    (item) => {
      if (!draggingRef.current) return;
      applySelection(item?.path);
    },
    [applySelection]
  );

  return (
    <section className="cvShell" ref={shellRef}>
      <div className="cvHeader">
        <div className="cvTitleRow">
          <div className="cvTitle">CV</div>
          <button type="button" className="actionBtn actionBtn--ghost" onClick={load} disabled={busy}>
            {busy ? "Обновляю…" : "Обновить"}
          </button>
          <button
            type="button"
            className={analyzeBusy ? "actionBtn actionBtn--primary" : "actionBtn"}
            onClick={handleAnalyze}
            disabled={analyzeBusy || busy || selectedCount === 0}
            title={selectedCount === 0 ? "Сначала выдели видео слева" : "Запустить анализ выделенных видео"}
          >
            {analyzeBusy ? "Анализ…" : "Анализ"}
          </button>
        </div>
        <div>
          <div className="cvSubtitle">
            Папка: <span className="cvMono">openCV/videos</span> • {status}
            {selectedCount ? ` • выделено: ${selectedCount}` : ""}
            {selectedCount ? ` • ${bulkLabel}` : ""}
          </div>
        </div>
      </div>

      <div className="cvLayout">
        <div className="cvLeft">
          <div className="cvPanelTitle">Файлы</div>
          <div className="cvList" role="listbox" aria-label="Файлы папки openCV/videos">
            {sortedItems.length === 0 && (
              <div className="cvEmpty">Файлов нет. Нажми «Обновить», чтобы перечитать папку.</div>
            )}

            {sortedItems.map((item) => {
              const path = item?.path;
              const active = path && selected.has(path);
              return (
                <div
                  key={path || item?.id || item?.name}
                  className={active ? "cvItem cvItem--selected" : "cvItem"}
                  onPointerDown={(e) => handleItemPointerDown(e, item)}
                  onPointerEnter={() => handleItemPointerEnter(item)}
                  role="option"
                  aria-selected={active ? "true" : "false"}
                  title={path || ""}
                >
                  <div className="cvItemName">{item?.name ?? "—"}</div>
                  <div className="cvItemMeta">
                    {formatBytes(item?.size)}
                    {item?.modified_ms ? ` • ${formatTime(item.modified_ms)}` : ""}
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        <div className="cvRight">
          <div className="cvPanelTitle">Просмотр</div>
          {frames.length > 0 && (
            <div className="cvPreviewModes" role="group" aria-label="Режим предпросмотра">
              <button
                type="button"
                className={previewMode === "overlay" ? "miniModeBtn miniModeBtn--active" : "miniModeBtn"}
                onClick={() => setPreviewMode("overlay")}
              >
                Overlay
              </button>
              <button
                type="button"
                className={previewMode === "mask" ? "miniModeBtn miniModeBtn--active" : "miniModeBtn"}
                onClick={() => setPreviewMode("mask")}
                disabled={!frames?.[activeFrameIdx]?.debugMaskPath}
              >
                Mask
              </button>
            </div>
          )}
          <div className="cvPreviewFrame" aria-label="Окно предпросмотра">
            {previewSrc ? (
              <img
                className="cvPreviewImg"
                alt="preview"
                src={previewSrc}
              />
            ) : (
              <div className="cvPreviewPlaceholder">
                {analyzeBusy
                  ? "Идёт анализ… Кадры появятся после обработки."
                  : "Нажми «Анализ», чтобы получить кадры и увидеть предпросмотр."}
              </div>
            )}
          </div>

          <div className="cvThumbsTitle">Кадры</div>
          <div className="cvThumbs" aria-label="Лента thumbnail кадров">
            {frames.length === 0 ? (
              <div className="cvThumbsPlaceholder">
                {analyzeBusy ? "Ожидание первых кадров…" : "Кадры появятся здесь после «Анализ»."}
              </div>
            ) : (
              frames.map((frame, idx) => {
                const active = idx === activeFrameIdx;
                const framePath = frame?.debugFramePath;
                const title = frame?.label ? String(frame.label) : `#${idx + 1}`;
                const cached = framePath ? imageCacheRef.current.get(framePath) : "";
                return (
                  <button
                    key={framePath || `${idx}`}
                    type="button"
                    className={active ? "cvThumb cvThumb--active" : "cvThumb"}
                    onClick={() => setActiveFrameIdx(idx)}
                    title={title}
                  >
                    {cached ? (
                      <img className="cvThumbImg" alt={title} src={cached} />
                    ) : (
                      <div className="cvThumbStub">#{idx + 1}</div>
                    )}
                  </button>
                );
              })
            )}
          </div>
        </div>
      </div>
    </section>
  );
}

