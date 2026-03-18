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

  const shellRef = useRef(null);
  const draggingRef = useRef(false);
  const dragModeRef = useRef("add"); // "add" | "remove"
  const bulkActiveRef = useRef(false);
  const pointerSessionRef = useRef(null); // { pointerId, path, startX, startY, didDrag, startWasSelected }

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
        </div>
        <div>
          <div className="cvSubtitle">
            Папка: <span className="cvMono">openCV/videos</span> • {status}
            {selectedCount ? ` • выделено: ${selectedCount}` : ""}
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
          <div className="cvPreviewFrame" aria-label="Окно предпросмотра">
            <div className="cvPreviewPlaceholder">
              Здесь будет вывод изображения/кадра из скрипта обработки.
            </div>
          </div>

          <div className="cvThumbsTitle">Кадры</div>
          <div className="cvThumbs" aria-label="Лента thumbnail кадров">
            <div className="cvThumbsPlaceholder">
              Thumbnail-лента появится здесь и будет заполняться по мере прохождения видео.
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}

