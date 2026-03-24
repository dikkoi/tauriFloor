import React, { useCallback, useEffect, useMemo, useReducer, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { useWorkspaceStore, emptyCvAnalysis } from "@/stores/workspaceStore";
import { useUserPrefsStore } from "@/stores/userPrefsStore";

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

function formatMetric(value, digits = 3) {
  if (value === null || value === undefined || value === "") return "—";
  const n = Number(value);
  if (!Number.isFinite(n)) return "—";
  return Number.isInteger(n) ? String(n) : n.toFixed(digits);
}

/**
 * Сколько знаков после запятой: до первой ненулевой цифры включительно
 * (0.001823 → 3 знака → 0.001; 0.004560 → 0.004).
 */
function countDecimalsToFirstSignificantDigit(abs) {
  const x = Math.abs(abs);
  if (x === 0 || !Number.isFinite(x)) return 0;
  if (x >= 1) {
    const intPart = Math.floor(x);
    const frac = x - intPart;
    if (frac < 1e-15) return 0;
    let temp = frac;
    let d = 0;
    while (temp < 1 && d < 18) {
      temp *= 10;
      d++;
      if (Math.floor(temp) >= 1) return d;
    }
    return d;
  }
  let temp = x;
  let d = 0;
  while (temp < 1 && d < 18) {
    temp *= 10;
    d++;
    if (Math.floor(temp) >= 1) return d;
  }
  return d;
}

/** mean_abs_error_center_distance_mm: обрезание к нулю до позиции первой ненулевой цифры. */
function formatMeanErrorMm(value) {
  if (value === null || value === undefined || value === "") return "—";
  const n = Number(value);
  if (!Number.isFinite(n)) return "—";
  if (n === 0) return "0 mm";
  const d = countDecimalsToFirstSignificantDigit(n);
  if (d === 0) {
    return `${Math.trunc(n)} mm`;
  }
  const f = 10 ** d;
  const truncated = Math.trunc(n * f) / f;
  return `${truncated.toFixed(d)} mm`;
}

function pickAruco(obj, camel, snake) {
  if (!obj || typeof obj !== "object") return undefined;
  if (obj[camel] !== undefined && obj[camel] !== null) return obj[camel];
  if (obj[snake] !== undefined && obj[snake] !== null) return obj[snake];
  return undefined;
}

function formatMatrix3(m) {
  if (!m || !Array.isArray(m)) return "—";
  return m
    .map((row) => (Array.isArray(row) ? row.map((v) => formatMetric(v, 5)).join(" ") : "—"))
    .join(" | ");
}

function formatPointsPxShort(pts) {
  if (!Array.isArray(pts) || !pts.length) return "—";
  return pts
    .map((p) => (Array.isArray(p) && p.length >= 2 ? `${formatMetric(p[0], 1)},${formatMetric(p[1], 1)}` : "—"))
    .join(" | ");
}

function formatMarkersPxBeforeH(markers) {
  if (!Array.isArray(markers) || !markers.length) return "—";
  return markers
    .map((m) => {
      const id = m?.id;
      const w = m?.bbox_width_px ?? m?.bboxWidthPx;
      const h = m?.bbox_height_px ?? m?.bboxHeightPx;
      const me = m?.mean_edge_px ?? m?.meanEdgePx;
      if (w == null && h == null && me == null) return `id${id}`;
      const wh = w != null && h != null ? `${w}×${h}` : "—";
      const edge = me != null ? ` edge≈${me}` : "";
      return `id${id}: ${wh}${edge}`;
    })
    .join(" | ");
}

function formatMarkersAnglesDeg(markers) {
  if (!Array.isArray(markers) || !markers.length) return "—";
  return markers
    .map((m) => {
      const ang = m?.angles_deg ?? m?.anglesDeg;
      if (!Array.isArray(ang)) return `id${m?.id}`;
      const s = ang.map((a) => (a == null || !Number.isFinite(Number(a)) ? "—" : formatMetric(Number(a), 1))).join("/");
      return `id${m?.id}: ${s}°`;
    })
    .join(" | ");
}

/** OpenCV-style: (x,y) в пикселях → мировые мм по гомографии image→world (3×3). */
function imagePointToWorldMm(x, y, H) {
  if (H == null || !Array.isArray(H) || H.length !== 3) return null;
  const r0 = H[0];
  const r1 = H[1];
  const r2 = H[2];
  if (!Array.isArray(r0) || r0.length < 3 || !Array.isArray(r1) || r1.length < 3 || !Array.isArray(r2) || r2.length < 3) {
    return null;
  }
  const xp = x * r0[0] + y * r0[1] + r0[2];
  const yp = x * r1[0] + y * r1[1] + r1[2];
  const wp = x * r2[0] + y * r2[1] + r2[2];
  if (!Number.isFinite(wp) || Math.abs(wp) < 1e-12) return null;
  return { xMm: xp / wp, yMm: yp / wp };
}

function formatMmPair(xMm, yMm, digits = 1) {
  if (!Number.isFinite(xMm) || !Number.isFinite(yMm)) return "";
  /* x_mm, y_mm — координаты в плоскости печати (как в Aruco), не пиксели «от верха кадра» */
  return `x=${formatMetric(xMm, digits)} mm, y=${formatMetric(yMm, digits)} mm`;
}

function formatFloorHeightMm(hMm) {
  if (!Number.isFinite(Number(hMm))) return "";
  return `высота над полом: ${formatMetric(Number(hMm), 1)} mm`;
}

function predictFloorHeightMm(xMm, yMm, floorPlane) {
  if (!floorPlane) return null;
  const a = Number(floorPlane.a);
  const b = Number(floorPlane.b);
  const c = Number(floorPlane.c);
  const x = Number(xMm);
  const y = Number(yMm);
  if (![a, b, c, x, y].every(Number.isFinite)) return null;
  return a * x + b * y + c;
}

function formatYMetricWithMm(yPx, roiX0, roiX1, H, homographyOk, floorMm) {
  const px = formatMetric(yPx, 3);
  if (!homographyOk || !H) {
    if (Number.isFinite(Number(floorMm))) return `${px} (${formatFloorHeightMm(floorMm)})`;
    return px;
  }
  const x0 = Number(roiX0);
  const x1 = Number(roiX1);
  if (!Number.isFinite(yPx) || !Number.isFinite(x0) || !Number.isFinite(x1)) return px;
  const xc = 0.5 * (x0 + x1);
  const w = imagePointToWorldMm(xc, Number(yPx), H);
  if (!w) return px;
  let s = `${px} (${formatMmPair(w.xMm, w.yMm)})`;
  if (Number.isFinite(Number(floorMm))) {
    s += ` (${formatFloorHeightMm(floorMm)})`;
  }
  return s;
}

function formatBLineWithMm(b, roiX0, H, homographyOk) {
  const px = formatMetric(b, 6);
  if (!homographyOk || !H || !Number.isFinite(Number(b)) || !Number.isFinite(Number(roiX0))) return px;
  const r0 = Number(roiX0);
  const w = imagePointToWorldMm(r0, Number(b), H);
  if (!w) return px;
  return `${px} (${formatMmPair(w.xMm, w.yMm)})`;
}

function formatKLineWithMm(k, b, roiX0, roiX1, H, homographyOk) {
  const px = formatMetric(k, 6);
  if (!homographyOk || !H || !Number.isFinite(Number(k)) || !Number.isFinite(Number(b))) return px;
  const r0 = Number(roiX0);
  const r1 = Number(roiX1);
  const roiW = r1 - r0;
  if (!(roiW > 1)) return px;
  const y0 = Number(b);
  const y1 = Number(k) * (roiW - 1) + Number(b);
  const p0 = imagePointToWorldMm(r0, y0, H);
  const p1 = imagePointToWorldMm(r0 + roiW - 1, y1, H);
  if (!p0 || !p1) return px;
  const dx = p1.xMm - p0.xMm;
  if (Math.abs(dx) < 1e-9) return `${px} (${formatMmPair(p0.xMm, p0.yMm)})`;
  const slopeMm = (p1.yMm - p0.yMm) / dx;
  return `${px} (slope ${formatMetric(slopeMm, 4)} mm/mm)`;
}

function formatManualCenterWithMm(manual, H, homographyOk, floorPlane) {
  if (!manual || !Number.isFinite(Number(manual.x)) || !Number.isFinite(Number(manual.y))) return "—";
  const base = `y=${formatMetric(manual.y, 1)} x=${formatMetric(manual.x, 1)}`;
  if (!homographyOk || !H) return base;
  const w = imagePointToWorldMm(Number(manual.x), Number(manual.y), H);
  if (!w) return base;
  let out = `${base} (${formatMmPair(w.xMm, w.yMm)})`;
  const floorMm = predictFloorHeightMm(w.xMm, w.yMm, floorPlane);
  if (Number.isFinite(Number(floorMm))) out += ` (${formatFloorHeightMm(floorMm)})`;
  return out;
}

function formatLineCenterWithMm(activeFrame, H, homographyOk) {
  const lx = Number(activeFrame?.lineCenterX);
  const ly = Number(activeFrame?.lineCenterY);
  const xmm = activeFrame?.lineCenterXMm;
  const ymm = activeFrame?.lineCenterYMm;
  const floorMm = activeFrame?.lineCenterFloorMm;
  if (!Number.isFinite(lx) || !Number.isFinite(ly)) return "—";
  const base = `y=${formatMetric(ly, 1)} x=${formatMetric(lx, 1)}`;
  let out = base;
  if (
    homographyOk &&
    xmm != null &&
    ymm != null &&
    Number.isFinite(Number(xmm)) &&
    Number.isFinite(Number(ymm))
  ) {
    out = `${base} (${formatMmPair(Number(xmm), Number(ymm))})`;
  } else if (homographyOk && H) {
    const w = imagePointToWorldMm(lx, ly, H);
    if (w) out = `${base} (${formatMmPair(w.xMm, w.yMm)})`;
  }
  if (Number.isFinite(Number(floorMm))) {
    out += ` (${formatFloorHeightMm(floorMm)})`;
  }
  return out;
}

function getFrameVideoFile(frame) {
  if (!frame || typeof frame !== "object") return "";
  const v = frame.videoFile;
  return typeof v === "string" && v.length ? v : "";
}

export function CVTab() {
  const lastCvAnalysis = useWorkspaceStore((state) => state.lastCvAnalysis);
  const patchCvSession = useWorkspaceStore((state) => state.patchCvSession);
  const setFrames = useWorkspaceStore((state) => state.setFrames);
  const setStatus = useWorkspaceStore((state) => state.setStatus);
  const setError = useWorkspaceStore((state) => state.setError);
  const setVideoCatalog = useWorkspaceStore((state) => state.setVideoCatalog);
  const setSelectedVideoPaths = useWorkspaceStore((state) => state.setSelectedVideoPaths);
  const setThumbStripMode = useWorkspaceStore((state) => state.setThumbStripMode);
  const setManualCenters = useWorkspaceStore((state) => state.setManualCenters);
  const setArucoResultByFrame = useWorkspaceStore((state) => state.setArucoResultByFrame);
  const setArucoVideoSampleResult = useWorkspaceStore((state) => state.setArucoVideoSampleResult);
  const setCvAnalysisStatus = useWorkspaceStore((state) => state.setCvAnalysisStatus);
  const setCvAnalysisError = useWorkspaceStore((state) => state.setCvAnalysisError);
  const activeFrameIdx = useWorkspaceStore((state) => state.lastCvAnalysis?.ui?.activeFrameIdx ?? 0);
  const setActiveFrameIdx = useWorkspaceStore((state) => state.setActiveFrameIdx);
  const setActiveRunId = useWorkspaceStore((state) => state.setActiveRunId);
  const cvAnalysisJob = useWorkspaceStore((state) => state.cvAnalysisJob);
  const setCvAnalysisJob = useWorkspaceStore((state) => state.setCvAnalysisJob);
  const resetCvAnalysisJob = useWorkspaceStore((state) => state.resetCvAnalysisJob);

  const cv = useMemo(
    () => ({ ...emptyCvAnalysis(), ...(lastCvAnalysis || {}) }),
    [lastCvAnalysis]
  );
  const frames = cv.data?.frames ?? [];
  const items = cv.catalog?.videoCatalogItems ?? [];
  const status = cv.ui?.statusLine ?? "Ожидание чтения папки…";
  const lastAnalyzeVideoPaths = cv.data?.lastAnalyzeVideoPaths ?? [];
  const lastAnalyzeOutDir = cv.data?.outDir ?? "";
  const arucoResultByFrame = cv.data?.arucoResultByFrame ?? {};
  const arucoVideoSampleResult = cv.data?.arucoVideoSampleResult;
  const thumbStripMode = cv.ui?.thumbStripMode ?? "combined";
  const selected = useMemo(() => new Set(cv.ui?.selectedVideoPaths ?? []), [cv.ui?.selectedVideoPaths]);
  const manualCenters = cv.catalog?.manualCenters ?? {};

  const setStatusLine = useCallback(
    (msg) => setStatus(msg),
    [setStatus]
  );

  const [busy, setBusy] = useState(false);
  const [bulkActive, setBulkActive] = useState(false);
  const analyzeBusy = cvAnalysisJob?.phase === "running";
  const [, setAnalyzeUiTick] = useState(0);
  /** Параметры `cv_analyze_selected.py` (camelCase); персистятся в userPrefsStore. */
  const analyzeSettings = useUserPrefsStore((s) => s.cvAnalyzeSettings);
  const setCvAnalyzeSettings = useUserPrefsStore((s) => s.setCvAnalyzeSettings);
  const [previewSrc, setPreviewSrc] = useState("");
  const [previewMode, setPreviewMode] = useState("raw"); // "raw" | "overlay" | "mask"
  /** null | «frame» — текущий кадр, «video» — обход видео */
  const [arucoBusyMode, setArucoBusyMode] = useState(null);
  const arucoBusy = arucoBusyMode !== null;
  const [thumbVersion, setThumbVersion] = useState(0); // force rerender when cache fills
  const [previewTransform, dispatchPreviewTransform] = useReducer(
    (state, action) => {
      if (action?.type === "reset") return { zoom: 1, pan: { x: 0, y: 0 } };
      if (action?.type === "panSet") {
        if (!(state.zoom > 1.00001)) return state;
        const x = Number(action?.x);
        const y = Number(action?.y);
        if (!Number.isFinite(x) || !Number.isFinite(y)) return state;
        return { ...state, pan: { x, y } };
      }
      if (action?.type === "panBy") {
        if (!(state.zoom > 1.00001)) return state;
        const dx = Number(action?.dx) || 0;
        const dy = Number(action?.dy) || 0;
        if (!dx && !dy) return state;
        return { ...state, pan: { x: state.pan.x + dx, y: state.pan.y + dy } };
      }
      if (action?.type !== "wheel") return state;
      const { cx, cy, deltaY, fit } = action;
      if (!fit) return state;

      const dir = deltaY > 0 ? -1 : 1;
      const factor = dir > 0 ? 1.12 : 1 / 1.12;

      const z = state.zoom;
      const rawNext = z * factor;
      const next = Math.min(6, Math.max(1, rawNext));
      if (next === z) return state;

      const p = state.pan;
      const S = fit.baseScale * z;
      const Sp = fit.baseScale * next;
      const Tx = fit.baseX + p.x;
      const Ty = fit.baseY + p.y;

      const ux = (cx - Tx) / Math.max(1e-9, S);
      const uy = (cy - Ty) / Math.max(1e-9, S);
      const nTx = cx - ux * Sp;
      const nTy = cy - uy * Sp;
      const nextPan = next <= 1.00001 ? { x: 0, y: 0 } : { x: nTx - fit.baseX, y: nTy - fit.baseY };

      return { zoom: next, pan: nextPan };
    },
    { zoom: 1, pan: { x: 0, y: 0 } }
  );
  const [previewFit, setPreviewFit] = useState(() => ({
    wrapW: 0,
    wrapH: 0,
    naturalW: 0,
    naturalH: 0,
    baseScale: 1,
    baseX: 0,
    baseY: 0,
  }));
  const [previewPanning, setPreviewPanning] = useState(false);
  const [svgOverlayOn, setSvgOverlayOn] = useState(false);
  const [svgArucoOverlayOn, setSvgArucoOverlayOn] = useState(false);
  const [svgLayers, setSvgLayers] = useState(() => ({
    roi: true,
    bbox: true,
    line: true,
    lineCenter: true,
    yWeighted: true,
    yMaskMedian: true,
    manualCenter: true,
  }));
  const [arucoSvgLayers, setArucoSvgLayers] = useState(() => ({
    markerFrames: true,
    markerIds: true,
    orderedCenters: true,
    orderedQuad: true,
    cornerVerts: true,
    cornerAngles: true,
  }));
  const [ctrlHover, setCtrlHover] = useState(null); // {cx,cy,x,y}

  const shellRef = useRef(null);
  const previewFrameRef = useRef(null);
  const previewImgRef = useRef(null);
  const previewPanningRef = useRef(null); // { pointerId, startX, startY, startPanX, startPanY }
  const draggingRef = useRef(false);
  const dragModeRef = useRef("add"); // "add" | "remove"
  const bulkActiveRef = useRef(false);
  const pointerSessionRef = useRef(null); // { pointerId, path, startX, startY, didDrag, startWasSelected }
  const imageCacheRef = useRef(new Map()); // path -> dataUrl

  useEffect(() => {
    if (!frames.length) {
      if (activeFrameIdx !== 0) setActiveFrameIdx(0);
      return;
    }
    if (activeFrameIdx > frames.length - 1) {
      setActiveFrameIdx(frames.length - 1);
    }
  }, [activeFrameIdx, frames.length, setActiveFrameIdx]);

  const selectedCount = selected.size;
  const activeFrame = frames?.[activeFrameIdx] ?? null;
  const activeFrameKey =
    activeFrame?.label || activeFrame?.rawFramePath || activeFrame?.debugFramePath || String(activeFrameIdx);
  const manualCenter = manualCenters?.[activeFrameKey] ?? null;
  const arucoResult = arucoResultByFrame?.[activeFrameKey] ?? null;

  const homographyH = activeFrame?.homographyImageToWorld;
  const homographyOk = activeFrame?.homographyOk === true;
  const floorPlane = {
    a: activeFrame?.floorHeightA,
    b: activeFrame?.floorHeightB,
    c: activeFrame?.floorHeightC,
  };

  const getImageCoordsFromPointer = useCallback(
    (e) => {
      const frameEl = previewFrameRef.current;
      if (!frameEl) return null;
      const W = Number(previewFit?.naturalW);
      const H = Number(previewFit?.naturalH);
      if (!(W > 0 && H > 0)) return null;

      const rect = frameEl.getBoundingClientRect();
      const cx = e.clientX - rect.left;
      const cy = e.clientY - rect.top;

      const s = (previewFit.baseScale || 1) * (previewTransform.zoom || 1);
      const tx = (previewFit.baseX || 0) + (previewTransform.pan?.x || 0);
      const ty = (previewFit.baseY || 0) + (previewTransform.pan?.y || 0);
      if (!(s > 1e-9)) return null;

      const x = (cx - tx) / s;
      const y = (cy - ty) / s;
      if (!Number.isFinite(x) || !Number.isFinite(y)) return null;

      return {
        cx,
        cy,
        x: Math.max(0, Math.min(W, x)),
        y: Math.max(0, Math.min(H, y)),
      };
    },
    [previewFit, previewTransform.pan?.x, previewTransform.pan?.y, previewTransform.zoom]
  );

  const overlaySvg = useMemo(() => {
    if (!svgOverlayOn) return null;
    if (!previewFit?.naturalW || !previewFit?.naturalH) return null;
    if (!activeFrame) return null;
    if (!(previewMode === "raw" || previewMode === "overlay")) return null; // only meaningful on raw-ish views

    const W = Number(previewFit.naturalW);
    const H = Number(previewFit.naturalH);
    if (!(W > 0 && H > 0)) return null;

    const roiX0 = Number(activeFrame?.roiX0);
    const roiX1 = Number(activeFrame?.roiX1);
    const roiY0 = Number(activeFrame?.roiY0 ?? 0);
    const roiY1 = Number(activeFrame?.roiY1 != null ? activeFrame?.roiY1 : H);
    const hasRoi =
      Number.isFinite(roiX0) &&
      Number.isFinite(roiX1) &&
      roiX1 > roiX0 &&
      Number.isFinite(roiY0) &&
      Number.isFinite(roiY1) &&
      roiY1 > roiY0;
    const roiW = hasRoi ? roiX1 - roiX0 : 0;
    const roiH = hasRoi ? roiY1 - roiY0 : 0;

    const bboxX0 = Number(activeFrame?.bboxX0);
    const bboxY0 = Number(activeFrame?.bboxY0);
    const bboxX1 = Number(activeFrame?.bboxX1);
    const bboxY1 = Number(activeFrame?.bboxY1);
    const hasBbox = [bboxX0, bboxY0, bboxX1, bboxY1].every((v) => Number.isFinite(v)) && bboxX1 >= bboxX0 && bboxY1 >= bboxY0;

    const k = Number(activeFrame?.lineK);
    const b = Number(activeFrame?.lineB);
    const hasLine = hasRoi && Number.isFinite(k) && Number.isFinite(b) && roiW > 1;

    const y = Number(activeFrame?.yWeightedExg);
    const hasY = hasRoi && Number.isFinite(y) && roiW > 0;

    const yMaskMedian = Number(activeFrame?.yMaskMedian);
    const hasYMaskMedian = hasRoi && Number.isFinite(yMaskMedian) && roiW > 0;

    const lineX0 = roiX0;
    const lineX1 = roiX0 + roiW - 1;
    const lineY0 = hasLine ? roiY0 + (k * 0 + b) : 0;
    const lineY1 = hasLine ? roiY0 + (k * (roiW - 1) + b) : 0;

    const yCx = hasY ? roiX0 + roiW / 2 : 0;
    const yCy = hasY ? y : 0;

    const yMedCx = hasYMaskMedian ? roiX0 + roiW / 2 : 0;
    const yMedCy = hasYMaskMedian ? yMaskMedian : 0;

    const mcx = manualCenter?.x;
    const mcy = manualCenter?.y;
    const hasManualCenter = Number.isFinite(mcx) && Number.isFinite(mcy);

    const lineCenterX = Number(activeFrame?.lineCenterX);
    const lineCenterY = Number(activeFrame?.lineCenterY);
    const hasLineCenter = Number.isFinite(lineCenterX) && Number.isFinite(lineCenterY);

    return (
      <svg className="cvPreviewSvg" viewBox={`0 0 ${W} ${H}`} width={W} height={H} aria-hidden="true">
        {svgLayers.roi && hasRoi && (
          <rect x={roiX0} y={roiY0} width={roiW} height={roiH} fill="none" stroke="rgba(37,99,235,0.95)" strokeWidth="2" />
        )}
        {svgLayers.bbox && hasBbox && (
          <rect
            x={bboxX0}
            y={bboxY0}
            width={Math.max(0, bboxX1 - bboxX0)}
            height={Math.max(0, bboxY1 - bboxY0)}
            fill="none"
            stroke="rgba(234,179,8,0.95)"
            strokeWidth="2"
          />
        )}
        {svgLayers.line && hasLine && (
          <line
            x1={lineX0}
            y1={lineY0}
            x2={lineX1}
            y2={lineY1}
            stroke="rgba(239,68,68,0.95)"
            strokeWidth="2"
          />
        )}
        {svgLayers.lineCenter && hasLineCenter && <circle cx={lineCenterX} cy={lineCenterY} r="6" fill="rgba(14,165,233,0.95)" />}
        {svgLayers.yWeighted && hasY && <circle cx={yCx} cy={yCy} r="5" fill="rgba(217,70,239,0.95)" />}
        {svgLayers.yMaskMedian && hasYMaskMedian && <circle cx={yMedCx} cy={yMedCy} r="5" fill="rgba(34,197,94,0.95)" />}
        {svgLayers.manualCenter && hasManualCenter && <circle cx={mcx} cy={mcy} r="6" fill="rgba(249,115,22,0.95)" />}
      </svg>
    );
  }, [activeFrame, manualCenter, previewFit.naturalH, previewFit.naturalW, previewMode, svgLayers, svgOverlayOn]);

  const arucoOverlaySvg = useMemo(() => {
    if (!svgArucoOverlayOn) return null;
    if (!previewFit?.naturalW || !previewFit?.naturalH) return null;
    if (previewMode !== "raw") return null;
    if (!arucoResult) return null;

    const W = Number(previewFit.naturalW);
    const H = Number(previewFit.naturalH);
    if (!(W > 0 && H > 0)) return null;

    const markers = pickAruco(arucoResult, "markers", "markers");
    const imgPts = pickAruco(arucoResult, "imagePointsPxTlTrBrBl", "image_points_px_tl_tr_br_bl");

    const stroke = "rgba(34, 197, 94, 0.95)";
    const fill = "rgba(34, 197, 94, 0.12)";

    const markerNodes = [];
    if (Array.isArray(markers)) {
      markers.forEach((m, idx) => {
        const corners = m?.corners;
        if (!Array.isArray(corners) || corners.length < 4) return;
        const pts = corners.map((c) => `${formatMetric(c[0], 3)},${formatMetric(c[1], 3)}`).join(" ");
        let cx = 0;
        let cy = 0;
        corners.forEach((c) => {
          cx += Number(c[0]);
          cy += Number(c[1]);
        });
        cx /= corners.length;
        cy /= corners.length;

        const anglesDeg = m?.angles_deg ?? m?.anglesDeg;
        const cornerChildren = [];
        if (arucoSvgLayers.cornerVerts) {
          corners.forEach((c, ci) => {
            const x = Number(c[0]);
            const y = Number(c[1]);
            if (!Number.isFinite(x) || !Number.isFinite(y)) return;
            cornerChildren.push(
              <circle
                key={`cv-${ci}`}
                cx={x}
                cy={y}
                r="5"
                fill="rgba(168, 85, 247, 0.95)"
                stroke="rgba(255,255,255,0.9)"
                strokeWidth="1.5"
              />
            );
          });
        }
        if (arucoSvgLayers.cornerAngles && Array.isArray(anglesDeg)) {
          corners.forEach((c, ci) => {
            const deg = anglesDeg[ci];
            if (deg == null || !Number.isFinite(Number(deg))) return;
            const x = Number(c[0]);
            const y = Number(c[1]);
            if (!Number.isFinite(x) || !Number.isFinite(y)) return;
            const dx = x - cx;
            const dy = y - cy;
            const len = Math.hypot(dx, dy) || 1;
            const ox = x + (dx / len) * 22;
            const oy = y + (dy / len) * 22;
            cornerChildren.push(
              <text
                key={`ca-${ci}`}
                x={ox}
                y={oy}
                fill="rgba(147, 51, 234, 0.98)"
                fontSize="11"
                fontWeight="700"
                textAnchor="middle"
                dominantBaseline="middle"
                stroke="rgba(255,255,255,0.9)"
                strokeWidth="2.5"
                paintOrder="stroke"
              >
                {`${formatMetric(Number(deg), 0)}°`}
              </text>
            );
          });
        }

        const showFrameOrId = arucoSvgLayers.markerFrames || arucoSvgLayers.markerIds;
        const showCornersOnly = arucoSvgLayers.cornerVerts || arucoSvgLayers.cornerAngles;
        if (!showFrameOrId && !showCornersOnly) return;

        markerNodes.push(
          <g key={`mk-${m?.id ?? idx}`}>
            {arucoSvgLayers.markerFrames && (
              <polygon points={pts} fill={fill} stroke={stroke} strokeWidth="2" />
            )}
            {arucoSvgLayers.markerIds && (
              <text
                x={cx}
                y={cy}
                fill="rgba(15, 23, 42, 0.95)"
                fontSize="14"
                fontWeight="700"
                textAnchor="middle"
                dominantBaseline="middle"
                stroke="rgba(255,255,255,0.85)"
                strokeWidth="3"
                paintOrder="stroke"
              >
                {String(m?.id ?? "")}
              </text>
            )}
            {cornerChildren}
          </g>
        );
      });
    }

    const centerNodes = [];
    if (Array.isArray(imgPts) && imgPts.length >= 2 && arucoSvgLayers.orderedCenters) {
      imgPts.forEach((p, i) => {
        if (!Array.isArray(p) || p.length < 2) return;
        const x = Number(p[0]);
        const y = Number(p[1]);
        if (!Number.isFinite(x) || !Number.isFinite(y)) return;
        centerNodes.push(
          <circle key={`oc-${i}`} cx={x} cy={y} r="5" fill="rgba(250, 204, 21, 0.95)" stroke="rgba(15,23,42,0.5)" strokeWidth="1" />
        );
      });
    }

    let quadLine = null;
    if (Array.isArray(imgPts) && imgPts.length >= 4 && arucoSvgLayers.orderedQuad) {
      const pts = imgPts
        .slice(0, 4)
        .map((p) => (Array.isArray(p) && p.length >= 2 ? `${formatMetric(p[0], 3)},${formatMetric(p[1], 3)}` : null))
        .filter(Boolean);
      if (pts.length === 4) {
        quadLine = (
          <polyline
            points={pts.join(" ")}
            fill="none"
            stroke="rgba(234, 179, 8, 0.95)"
            strokeWidth="2"
            strokeDasharray="6 4"
          />
        );
      }
    }

    return (
      <svg className="cvPreviewSvg cvPreviewSvg--aruco" viewBox={`0 0 ${W} ${H}`} width={W} height={H} aria-hidden="true">
        {quadLine}
        {centerNodes}
        {markerNodes}
      </svg>
    );
  }, [
    arucoResult,
    arucoSvgLayers.markerFrames,
    arucoSvgLayers.markerIds,
    arucoSvgLayers.orderedCenters,
    arucoSvgLayers.orderedQuad,
    arucoSvgLayers.cornerVerts,
    arucoSvgLayers.cornerAngles,
    previewFit.naturalH,
    previewFit.naturalW,
    previewMode,
    svgArucoOverlayOn,
  ]);

  const load = useCallback(async () => {
    setBusy(true);
    setStatus("Читаю папку openCV/videos…");
    try {
      const files = await invoke("list_cv_videos");
      const normalized = Array.isArray(files) ? files : [];
      setVideoCatalog(normalized);
      patchCvSession((base) => {
        const keepLine = Array.isArray(base.data?.frames) && base.data.frames.length > 0;
        if (!keepLine) {
          return { ui: { statusLine: normalized.length ? `Файлов: ${normalized.length}` : "Папка пустая." } };
        }
        return {};
      });
    } catch (e) {
      setVideoCatalog([]);
      setStatus(`Ошибка: ${String(e?.message ?? e)}`);
    } finally {
      setBusy(false);
    }
  }, [patchCvSession, setStatus, setVideoCatalog]);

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
      setSelectedVideoPaths([]);
      setBulkActive(false);
    };
    window.addEventListener("pointerdown", onPointerDown, true);
    return () => window.removeEventListener("pointerdown", onPointerDown, true);
  }, [setSelectedVideoPaths]);

  const sortedItems = useMemo(() => {
    return [...items].sort((a, b) => String(a?.name ?? "").localeCompare(String(b?.name ?? "")));
  }, [items]);

  const bulkLabel = bulkActive ? "bulk: клики добавляют/убирают" : "клик выбирает один";

  const showThumbStripModeSwitch = lastAnalyzeVideoPaths.length > 1 && frames.length > 0;

  const thumbStripGroups = useMemo(() => {
    if (!frames.length) return [];
    if (!showThumbStripModeSwitch || thumbStripMode !== "perVideo") {
      return [{ key: "__all__", label: "", indices: frames.map((_, i) => i) }];
    }
    const order = new Map();
    lastAnalyzeVideoPaths.forEach((p, i) => {
      const base = String(p).split(/[/\\]/).pop() || String(p);
      if (!order.has(base)) order.set(base, i);
    });
    const bucket = new Map();
    for (let i = 0; i < frames.length; i++) {
      const vf = getFrameVideoFile(frames[i]);
      const key = vf || "__unknown__";
      if (!bucket.has(key)) bucket.set(key, []);
      bucket.get(key).push(i);
    }
    const keys = [...bucket.keys()];
    keys.sort((a, b) => {
      const ia = order.has(a) ? order.get(a) : 9999;
      const ib = order.has(b) ? order.get(b) : 9999;
      if (ia !== ib) return ia - ib;
      return String(a).localeCompare(String(b));
    });
    return keys.map((key) => ({
      key,
      label: key === "__unknown__" ? "видео не указано" : key,
      indices: bucket.get(key),
    }));
  }, [frames, lastAnalyzeVideoPaths, showThumbStripModeSwitch, thumbStripMode]);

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
    const toPreload = frames.map((f) => f?.rawFramePath || f?.debugFramePath).filter(Boolean);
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

  useEffect(() => {
    if (!analyzeBusy) return;
    const id = setInterval(() => setAnalyzeUiTick((n) => n + 1), 8000);
    return () => clearInterval(id);
  }, [analyzeBusy]);

  const analyzeStallHint =
    analyzeBusy &&
    cvAnalysisJob?.lastEventMs &&
    Date.now() - cvAnalysisJob.lastEventMs > 120000;

  const lastHandledCompletedRunId = useRef(null);
  useEffect(() => {
    if (cvAnalysisJob?.phase !== "completed") return;
    const rid = cvAnalysisJob?.runId;
    if (!rid || lastHandledCompletedRunId.current === rid) return;
    lastHandledCompletedRunId.current = rid;
    setActiveFrameIdx(0);
    dispatchPreviewTransform({ type: "reset" });
  }, [cvAnalysisJob?.phase, cvAnalysisJob?.runId, setActiveFrameIdx, dispatchPreviewTransform]);

  const handleAnalyze = useCallback(async () => {
    const selectedPaths = Array.from(selected);
    if (!selectedPaths.length) {
      setStatusLine("Нужно выбрать хотя бы один файл для анализа.");
      return;
    }

    setCvAnalysisStatus("loading");
    setCvAnalysisError(null);
    patchCvSession({
      ui: {
        statusLine: "Запускаю анализ выбранных видео…",
        thumbStripMode: "combined",
      },
      data: {
        frames: [],
        lastAnalyzeVideoPaths: selectedPaths,
        arucoResultByFrame: {},
        arucoVideoSampleResult: null,
      },
    });
    setPreviewSrc("");
    setActiveFrameIdx(0);
    setPreviewMode("raw");
    dispatchPreviewTransform({ type: "reset" });
    imageCacheRef.current = new Map();
    setThumbVersion((v) => v + 1);
    try {
      const request = {
        selectedPaths,
        ...analyzeSettings,
      };
      const started = await invoke("start_cv_analysis", { request });
      setCvAnalysisJob({
        phase: "running",
        runId: typeof started?.runId === "string" ? started.runId : null,
        outDir: typeof started?.outDir === "string" ? started.outDir : null,
        message: "Ожидание процесса Python…",
        lastEventMs: Date.now(),
      });
    } catch (e) {
      const msg = String(e?.message ?? e);
      setFrames([]);
      resetCvAnalysisJob();
      patchCvSession({
        data: {
          lastAnalyzeVideoPaths: [],
          outDir: "",
        },
        ui: {
          statusLine: `Ошибка запуска анализа: ${msg}`,
        },
      });
      setActiveRunId(null);
      setPreviewSrc("");
      setCvAnalysisStatus("error");
      setError(msg);
    }
  }, [
    selected,
    analyzeSettings,
    patchCvSession,
    resetCvAnalysisJob,
    setActiveRunId,
    setActiveFrameIdx,
    setCvAnalysisError,
    setCvAnalysisStatus,
    setCvAnalysisJob,
    setError,
    setFrames,
    setStatusLine,
  ]);

  const arucoParamsBase = useMemo(
    () => ({
      markerSizeMm: analyzeSettings.markerSizeMm,
      gapMm: analyzeSettings.gapMm,
      expectedMarkers: analyzeSettings.expectedMarkers,
      arucoDictName: analyzeSettings.arucoDictName,
    }),
    [
      analyzeSettings.markerSizeMm,
      analyzeSettings.gapMm,
      analyzeSettings.expectedMarkers,
      analyzeSettings.arucoDictName,
    ]
  );

  /** Только текущий кадр во вьювере (raw); после успеха — SVG ArUco и режим Raw. */
  const handleArucoDetect = useCallback(async () => {
    const imagePath = activeFrame?.rawFramePath;
    if (!imagePath) {
      setStatusLine("Для Aruco нужен оригинальный кадр (raw): сначала запустите анализ видео.");
      return;
    }
    setArucoBusyMode("frame");
    setStatusLine("Aruco: детекция маркеров на текущем кадре…");
    try {
      const result = await invoke("detect_aruco_on_frame", {
        request: {
          imagePath,
          ...arucoParamsBase,
        },
      });
      setArucoResultByFrame({
        ...(cv.data?.arucoResultByFrame || {}),
        [activeFrameKey]: result,
      });
      const ok = !!result?.ok;
      const msg = typeof result?.message === "string" ? result.message : "";
      if (ok) {
        setPreviewMode("raw");
        setSvgArucoOverlayOn(true);
      }
      setStatusLine(ok ? `Aruco: OK • ${msg}` : `Aruco: ошибка • ${msg || "детекция не выполнена"}`);
    } catch (e) {
      setStatusLine(`Aruco: ошибка вызова • ${String(e?.message ?? e)}`);
    } finally {
      setArucoBusyMode(null);
    }
  }, [activeFrame?.rawFramePath, activeFrameKey, arucoParamsBase, cv.data?.arucoResultByFrame, setArucoResultByFrame, setStatusLine]);

  /** Обход всех видео последнего анализа (каждый N-й кадр) — отдельная кнопка. */
  const handleArucoVideoSampled = useCallback(async () => {
    if (lastAnalyzeVideoPaths.length === 0) return;
    setArucoBusyMode("video");
    setArucoVideoSampleResult(null);
    setStatusLine(`Aruco: обход видео (каждый 10-й кадр), файлов: ${lastAnalyzeVideoPaths.length}…`);
    try {
      const outJson =
        lastAnalyzeOutDir && typeof lastAnalyzeOutDir === "string"
          ? `${lastAnalyzeOutDir.replace(/[/\\]+$/, "")}/aruco_video_sample.json`
          : undefined;
      const result = await invoke("detect_aruco_video_sampled", {
        request: {
          videoPaths: lastAnalyzeVideoPaths,
          frameStride: 10,
          ...arucoParamsBase,
          ...(outJson ? { outputJsonPath: outJson } : {}),
        },
      });
      setArucoVideoSampleResult(result);
      const ok = !!result?.ok;
      const msg = typeof result?.message === "string" ? result.message : "";
      const nv = Array.isArray(result?.videos) ? result.videos.length : 0;
      const aggAll = pickAruco(result, "aggregateAllVideos", "aggregate_all_videos");
      const bk = aggAll?.by_key ?? aggAll?.byKey;
      const nKeys = bk && typeof bk === "object" ? Object.keys(bk).length : 0;
      setStatusLine(
        ok
          ? `Aruco (видео): OK • ${msg} • видео: ${nv} • метрик в сводке: ${nKeys}${outJson ? ` • JSON: aruco_video_sample.json` : ""}`
          : `Aruco (видео): ${msg || "ошибка"}`
      );
    } catch (e) {
      setStatusLine(`Aruco (видео): ошибка • ${String(e?.message ?? e)}`);
    } finally {
      setArucoBusyMode(null);
    }
  }, [arucoParamsBase, lastAnalyzeOutDir, lastAnalyzeVideoPaths, setArucoVideoSampleResult, setStatusLine]);

  useEffect(() => {
    const active = frames?.[activeFrameIdx];
    if (!active) {
      setPreviewSrc("");
      return;
    }
    let path = "";
    if (previewMode === "raw") path = active?.rawFramePath || active?.debugFramePath;
    else if (previewMode === "mask") path = active?.debugMaskPath || active?.debugFramePath;
    else path = active?.debugFramePath || active?.rawFramePath;
    if (!path) {
      setPreviewSrc("");
      return;
    }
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

  useEffect(() => {
    dispatchPreviewTransform({ type: "reset" });
  }, [previewSrc]);

  useEffect(() => {
    setSvgOverlayOn(false);
    setSvgArucoOverlayOn(false);
  }, [activeFrameIdx, previewMode]);

  useEffect(() => {
    const el = previewFrameRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => {
      const r = el.getBoundingClientRect();
      setPreviewFit((prev) => ({ ...prev, wrapW: r.width, wrapH: r.height }));
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    setPreviewFit((prev) => {
      const { wrapW, wrapH, naturalW, naturalH } = prev;
      if (!(wrapW > 0 && wrapH > 0 && naturalW > 0 && naturalH > 0)) return prev;
      const scale = Math.min(wrapW / naturalW, wrapH / naturalH);
      const drawW = naturalW * scale;
      const drawH = naturalH * scale;
      const baseX = (wrapW - drawW) / 2;
      const baseY = (wrapH - drawH) / 2;
      return { ...prev, baseScale: scale, baseX, baseY };
    });
  }, [previewFit.wrapW, previewFit.wrapH, previewFit.naturalW, previewFit.naturalH]);

  const handlePreviewWheel = useCallback((e) => {
    if (!previewSrc) return;
    const frameEl = previewFrameRef.current;
    if (!frameEl) return;
    e.preventDefault();

    const rect = frameEl.getBoundingClientRect();
    const cx = e.clientX - rect.left;
    const cy = e.clientY - rect.top;

    dispatchPreviewTransform({
      type: "wheel",
      cx,
      cy,
      deltaY: e.deltaY,
      fit: previewFit,
    });
  }, [previewFit, previewSrc]);

  const handlePreviewPointerDown = useCallback(
    (e) => {
      if (!previewSrc) return;
      if (e.button !== 0) return;

      if (e.ctrlKey) {
        const coords = getImageCoordsFromPointer(e);
        if (!coords) return;
        e.preventDefault();
        setManualCenters({
          ...(cv.catalog?.manualCenters || {}),
          [activeFrameKey]: { x: coords.x, y: coords.y },
        });
        return;
      }

      if (!(previewTransform.zoom > 1.00001)) return;
      const el = previewFrameRef.current;
      if (!el) return;
      e.preventDefault();
      el.setPointerCapture?.(e.pointerId);
      previewPanningRef.current = {
        pointerId: e.pointerId,
        startX: e.clientX,
        startY: e.clientY,
        startPanX: previewTransform.pan.x,
        startPanY: previewTransform.pan.y,
      };
      setPreviewPanning(true);
    },
    [activeFrameKey, cv.catalog?.manualCenters, getImageCoordsFromPointer, previewSrc, previewTransform.pan.x, previewTransform.pan.y, previewTransform.zoom, setManualCenters]
  );

  const handlePreviewPointerMove = useCallback(
    (e) => {
      if (e.ctrlKey && previewSrc) {
        const coords = getImageCoordsFromPointer(e);
        if (coords) {
          setCtrlHover(coords);
        }
      } else if (ctrlHover) {
        setCtrlHover(null);
      }

    const session = previewPanningRef.current;
    if (!session || session.pointerId !== e.pointerId) return;
    e.preventDefault();
    const dx = e.clientX - session.startX;
    const dy = e.clientY - session.startY;
    // We want absolute pan relative to start (avoid drift from repeated adds)
    const nextX = session.startPanX + dx;
    const nextY = session.startPanY + dy;
    dispatchPreviewTransform({ type: "panSet", x: nextX, y: nextY });
    },
    [ctrlHover, getImageCoordsFromPointer, previewSrc]
  );

  const endPreviewPan = useCallback((e) => {
    const session = previewPanningRef.current;
    if (!session || session.pointerId !== e.pointerId) return;
    previewPanningRef.current = null;
    setPreviewPanning(false);
  }, []);

  const applySelection = useCallback(
    (path) => {
      if (!path) return;
      const prev = new Set(cv.ui?.selectedVideoPaths ?? []);
      const next = new Set(prev);
      if (dragModeRef.current === "remove") next.delete(path);
      else next.add(path);
      setSelectedVideoPaths([...next]);
    },
    [cv.ui?.selectedVideoPaths, setSelectedVideoPaths]
  );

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
          const prev = new Set(cv.ui?.selectedVideoPaths ?? []);
          const next = new Set(prev);
          if (next.has(session.path)) next.delete(session.path);
          else next.add(session.path);
          setSelectedVideoPaths([...next]);
          return;
        }

        setSelectedVideoPaths([session.path]);
        setBulkActive(false);
      };

      window.addEventListener("pointermove", onMove, true);
      window.addEventListener("pointerup", onUp, true);
      window.addEventListener("pointercancel", onUp, true);
    },
    [applySelection, cv.ui?.selectedVideoPaths, selected, setSelectedVideoPaths]
  );

  const handleItemPointerEnter = useCallback(
    (item) => {
      if (!draggingRef.current) return;
      applySelection(item?.path);
    },
    [applySelection]
  );

  const canGoPrevFrame = frames.length > 0 && activeFrameIdx > 0;
  const canGoNextFrame = frames.length > 0 && activeFrameIdx < frames.length - 1;

  const goPrevFrame = useCallback(() => {
    setActiveFrameIdx((idx) => Math.max(0, idx - 1));
  }, []);

  const goNextFrame = useCallback(() => {
    setActiveFrameIdx((idx) => Math.min(Math.max(0, frames.length - 1), idx + 1));
  }, [frames.length]);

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
          {analyzeBusy && cvAnalysisJob?.message ? (
            <div className="cvSubtitle" style={{ marginTop: 4 }}>
              <span className="cvMono">{cvAnalysisJob.stage || "…"}</span> • {cvAnalysisJob.message}
              {cvAnalysisJob.progress != null &&
              cvAnalysisJob.progress.total != null &&
              cvAnalysisJob.progress.current != null
                ? ` (${cvAnalysisJob.progress.current}/${cvAnalysisJob.progress.total})`
                : ""}
            </div>
          ) : null}
          {analyzeStallHint ? (
            <div className="cvSubtitle" style={{ marginTop: 2, color: "#b45309" }}>
              Долго нет событий прогресса — возможна тяжёлая фаза (калибровка / длинное видео).
            </div>
          ) : null}
          <details className="cvAnalyzeSettings">
            <summary className="cvAnalyzeSettingsSummary">Параметры анализа (ROI, пороги, события, отладка)</summary>
            <div className="cvAnalyzeSettingsGrid">
              <label className="cvField">
                <span>Ширина ROI по центру, % ширины кадра</span>
                <input
                  type="number"
                  min={5}
                  max={100}
                  step={1}
                  value={analyzeSettings.roiCenterWidthPercent}
                  onChange={(e) =>
                    setCvAnalyzeSettings((p) => ({ ...p, roiCenterWidthPercent: Number(e.target.value) }))
                  }
                />
              </label>
              <label className="cvField">
                <span>Верх границы по Y, % (0 = верх кадра)</span>
                <input
                  type="number"
                  min={0}
                  max={100}
                  step={1}
                  value={analyzeSettings.roiYStartPercent}
                  onChange={(e) =>
                    setCvAnalyzeSettings((p) => ({ ...p, roiYStartPercent: Number(e.target.value) }))
                  }
                />
              </label>
              <label className="cvField">
                <span>Низ границы по Y, % (100 = низ кадра)</span>
                <input
                  type="number"
                  min={0}
                  max={100}
                  step={1}
                  value={analyzeSettings.roiYEndPercent}
                  onChange={(e) =>
                    setCvAnalyzeSettings((p) => ({ ...p, roiYEndPercent: Number(e.target.value) }))
                  }
                />
              </label>
              <label className="cvField">
                <span>MIN_G (мин. зелёный)</span>
                <input
                  type="number"
                  min={0}
                  max={255}
                  value={analyzeSettings.minG}
                  onChange={(e) => setCvAnalyzeSettings((p) => ({ ...p, minG: Number(e.target.value) }))}
                />
              </label>
              <label className="cvField">
                <span>Порог ExG</span>
                <input
                  type="number"
                  min={0}
                  max={500}
                  value={analyzeSettings.exgThreshold}
                  onChange={(e) =>
                    setCvAnalyzeSettings((p) => ({ ...p, exgThreshold: Number(e.target.value) }))
                  }
                />
              </label>
              <label className="cvField">
                <span>Мин. пикселей маски</span>
                <input
                  type="number"
                  min={1}
                  max={1000000}
                  value={analyzeSettings.minMaskPixels}
                  onChange={(e) =>
                    setCvAnalyzeSettings((p) => ({ ...p, minMaskPixels: Number(e.target.value) }))
                  }
                />
              </label>
              <label className="cvField">
                <span>MAX_GAP_FRAMES</span>
                <input
                  type="number"
                  min={0}
                  max={120}
                  value={analyzeSettings.maxGapFrames}
                  onChange={(e) =>
                    setCvAnalyzeSettings((p) => ({ ...p, maxGapFrames: Number(e.target.value) }))
                  }
                />
              </label>
              <label className="cvField">
                <span>MIN_EVENT_FRAMES</span>
                <input
                  type="number"
                  min={1}
                  max={1000}
                  value={analyzeSettings.minEventFrames}
                  onChange={(e) =>
                    setCvAnalyzeSettings((p) => ({ ...p, minEventFrames: Number(e.target.value) }))
                  }
                />
              </label>
              <label className="cvField">
                <span>MIN_GOOD_FRAMES</span>
                <input
                  type="number"
                  min={1}
                  max={1000}
                  value={analyzeSettings.minGoodFrames}
                  onChange={(e) =>
                    setCvAnalyzeSettings((p) => ({ ...p, minGoodFrames: Number(e.target.value) }))
                  }
                />
              </label>
              <label className="cvToggle">
                <input
                  type="checkbox"
                  checked={analyzeSettings.saveDebugPngOk}
                  onChange={(e) =>
                    setCvAnalyzeSettings((p) => ({ ...p, saveDebugPngOk: e.target.checked }))
                  }
                />
                <span>Сохранять PNG при OK</span>
              </label>
              <label className="cvToggle">
                <input
                  type="checkbox"
                  checked={analyzeSettings.saveDebugPngBad}
                  onChange={(e) =>
                    setCvAnalyzeSettings((p) => ({ ...p, saveDebugPngBad: e.target.checked }))
                  }
                />
                <span>Сохранять PNG при BAD</span>
              </label>
              <label className="cvToggle">
                <input
                  type="checkbox"
                  checked={analyzeSettings.saveDebugMask}
                  onChange={(e) =>
                    setCvAnalyzeSettings((p) => ({ ...p, saveDebugMask: e.target.checked }))
                  }
                />
                <span>Сохранять MASK</span>
              </label>
              <label className="cvToggle">
                <input
                  type="checkbox"
                  checked={analyzeSettings.saveDebugVideo}
                  onChange={(e) =>
                    setCvAnalyzeSettings((p) => ({ ...p, saveDebugVideo: e.target.checked }))
                  }
                />
                <span>Отладочное видео (overlay по кадрам)</span>
              </label>
              <label className="cvField">
                <span>Маркер, мм (гомография)</span>
                <input
                  type="number"
                  min={1}
                  max={500}
                  step={0.1}
                  value={analyzeSettings.markerSizeMm}
                  onChange={(e) =>
                    setCvAnalyzeSettings((p) => ({ ...p, markerSizeMm: Number(e.target.value) }))
                  }
                />
              </label>
              <label className="cvField">
                <span>Шаг сетки, мм</span>
                <input
                  type="number"
                  min={1}
                  max={500}
                  step={1}
                  value={analyzeSettings.gapMm}
                  onChange={(e) =>
                    setCvAnalyzeSettings((p) => ({ ...p, gapMm: Number(e.target.value) }))
                  }
                />
              </label>
              <label className="cvField">
                <span>Ожидается маркеров</span>
                <input
                  type="number"
                  min={1}
                  max={50}
                  value={analyzeSettings.expectedMarkers}
                  onChange={(e) =>
                    setCvAnalyzeSettings((p) => ({ ...p, expectedMarkers: Number(e.target.value) }))
                  }
                />
              </label>
              <label className="cvField">
                <span>Кадров на калибровку</span>
                <input
                  type="number"
                  min={1}
                  max={200}
                  value={analyzeSettings.initialCalibrationFrameCount}
                  onChange={(e) =>
                    setCvAnalyzeSettings((p) => ({
                      ...p,
                      initialCalibrationFrameCount: Number(e.target.value),
                    }))
                  }
                />
              </label>
              <label className="cvField">
                <span>Допуск MAE центров, мм</span>
                <input
                  type="number"
                  min={0.0001}
                  max={10}
                  step={0.001}
                  value={analyzeSettings.maxMeanAbsErrorCenterDistanceMm}
                  onChange={(e) =>
                    setCvAnalyzeSettings((p) => ({
                      ...p,
                      maxMeanAbsErrorCenterDistanceMm: Number(e.target.value),
                    }))
                  }
                />
              </label>
              <label className="cvField">
                <span>Словарь ArUco (DICT_4X4_50 …)</span>
                <input
                  type="text"
                  value={analyzeSettings.arucoDictName}
                  onChange={(e) =>
                    setCvAnalyzeSettings((p) => ({ ...p, arucoDictName: e.target.value.trim() || "DICT_4X4_50" }))
                  }
                />
              </label>
            </div>
          </details>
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
                className={previewMode === "raw" ? "miniModeBtn miniModeBtn--active" : "miniModeBtn"}
                onClick={() => setPreviewMode("raw")}
                disabled={!activeFrame?.rawFramePath && !activeFrame?.debugFramePath}
              >
                Raw
              </button>
              <button
                type="button"
                className={previewMode === "overlay" ? "miniModeBtn miniModeBtn--active" : "miniModeBtn"}
                onClick={() => setPreviewMode("overlay")}
                disabled={!activeFrame?.debugFramePath && !activeFrame?.rawFramePath}
              >
                Overlay
              </button>
              <button
                type="button"
                className={previewMode === "mask" ? "miniModeBtn miniModeBtn--active" : "miniModeBtn"}
                onClick={() => setPreviewMode("mask")}
                disabled={!activeFrame?.debugMaskPath}
              >
                Mask
              </button>
              <button
                type="button"
                className={arucoBusy ? "miniModeBtn miniModeBtn--active" : "miniModeBtn"}
                onClick={handleArucoDetect}
                disabled={arucoBusy || !activeFrame?.rawFramePath}
                title="ArUco на текущем кадре во вьювере (raw). После OK включается SVG на Raw."
              >
                {arucoBusyMode === "frame" ? "Aruco…" : "Aruco"}
              </button>
              <button
                type="button"
                className={arucoBusy ? "miniModeBtn miniModeBtn--active" : "miniModeBtn"}
                onClick={handleArucoVideoSampled}
                disabled={arucoBusy || lastAnalyzeVideoPaths.length === 0}
                title="ArUco: каждый 10-й кадр по всем видео последнего анализа + сводка (JSON в папке прогона)"
              >
                {arucoBusyMode === "video" ? "Видео…" : "Видео"}
              </button>
            </div>
          )}
          <div className="cvPreviewRow">
            <div
              className="cvPreviewFrame"
              aria-label="Окно предпросмотра"
              ref={previewFrameRef}
              onWheel={handlePreviewWheel}
              onPointerDown={handlePreviewPointerDown}
              onPointerMove={handlePreviewPointerMove}
              onPointerUp={endPreviewPan}
              onPointerCancel={endPreviewPan}
              onPointerLeave={() => setCtrlHover(null)}
              onDoubleClick={() => {
                dispatchPreviewTransform({ type: "reset" });
              }}
              style={{
                cursor: ctrlHover ? "default" : previewTransform.zoom > 1 ? (previewPanning ? "grabbing" : "grab") : "default",
              }}
            >
              {previewSrc ? (
                <>
                  {frames.length > 1 && (
                    <>
                      <button
                        type="button"
                        className="cvPreviewNav cvPreviewNav--left"
                        onPointerDown={(e) => e.stopPropagation()}
                        onClick={goPrevFrame}
                        disabled={!canGoPrevFrame}
                        aria-label="Предыдущий кадр"
                        title="Предыдущий кадр"
                      >
                        ‹
                      </button>
                      <button
                        type="button"
                        className="cvPreviewNav cvPreviewNav--right"
                        onPointerDown={(e) => e.stopPropagation()}
                        onClick={goNextFrame}
                        disabled={!canGoNextFrame}
                        aria-label="Следующий кадр"
                        title="Следующий кадр"
                      >
                        ›
                      </button>
                    </>
                  )}
                  <img
                    className="cvPreviewImg"
                    alt="preview"
                    src={previewSrc}
                    ref={previewImgRef}
                    style={{
                      width: previewFit.naturalW ? `${previewFit.naturalW}px` : undefined,
                      height: previewFit.naturalH ? `${previewFit.naturalH}px` : undefined,
                      transform: `matrix(${previewFit.baseScale * previewTransform.zoom}, 0, 0, ${previewFit.baseScale * previewTransform.zoom}, ${previewFit.baseX + previewTransform.pan.x}, ${previewFit.baseY + previewTransform.pan.y})`,
                    }}
                    onLoad={(ev) => {
                      const img = ev.currentTarget;
                      if (img?.naturalWidth && img?.naturalHeight) {
                        setPreviewFit((prev) => ({
                          ...prev,
                          naturalW: img.naturalWidth,
                          naturalH: img.naturalHeight,
                        }));
                      }
                    }}
                  />
                  {previewSrc && (overlaySvg || arucoOverlaySvg) && (
                    <div
                      className="cvPreviewSvgWrap"
                      style={{
                        transform: `matrix(${previewFit.baseScale * previewTransform.zoom}, 0, 0, ${previewFit.baseScale * previewTransform.zoom}, ${previewFit.baseX + previewTransform.pan.x}, ${previewFit.baseY + previewTransform.pan.y})`,
                      }}
                    >
                      {overlaySvg}
                      {arucoOverlaySvg}
                    </div>
                  )}
                  {ctrlHover && (
                    <div className="cvCursorReadout" style={{ left: ctrlHover.cx + 12, top: ctrlHover.cy - 10 }}>
                      y={formatMetric(ctrlHover.y, 1)} x={formatMetric(ctrlHover.x, 1)}
                    </div>
                  )}
                </>
              ) : (
                <div className="cvPreviewPlaceholder">
                  {analyzeBusy
                    ? "Идёт анализ… Кадры появятся после обработки."
                    : "Нажми «Анализ», чтобы получить кадры и увидеть предпросмотр."}
                </div>
              )}
            </div>
            <div className="cvFrameMetaColumns" aria-label="Метрики кадра и ArUco">
              <div className="cvFrameMeta cvFrameMeta--laser" aria-label="Метрики лазера">
                <div className="cvFrameMetaTitleRow">
                  <div className="cvFrameMetaTitle">Данные кадра</div>
                  <button
                    type="button"
                    className={svgOverlayOn ? "miniModeBtn miniModeBtn--active" : "miniModeBtn"}
                    disabled={!activeFrame || !previewSrc || !(previewMode === "raw" || previewMode === "overlay")}
                    onClick={() => {
                      setSvgOverlayOn((v) => !v);
                    }}
                    title="SVG overlay (лазер): Raw / Overlay"
                  >
                    SVG
                  </button>
                </div>
                <div className="cvFrameToggles" aria-label="Слои SVG overlay лазера">
                  <label className="cvToggle">
                    <input
                      type="checkbox"
                      checked={!!svgLayers.roi}
                      onChange={(e) => setSvgLayers((p) => ({ ...p, roi: e.target.checked }))}
                      disabled={!svgOverlayOn}
                    />
                    <span>ROI</span>
                  </label>
                  <label className="cvToggle">
                    <input
                      type="checkbox"
                      checked={!!svgLayers.bbox}
                      onChange={(e) => setSvgLayers((p) => ({ ...p, bbox: e.target.checked }))}
                      disabled={!svgOverlayOn}
                    />
                    <span>bbox</span>
                  </label>
                  <label className="cvToggle">
                    <input
                      type="checkbox"
                      checked={!!svgLayers.line}
                      onChange={(e) => setSvgLayers((p) => ({ ...p, line: e.target.checked }))}
                      disabled={!svgOverlayOn}
                    />
                    <span>line</span>
                  </label>
                  <label className="cvToggle">
                    <input
                      type="checkbox"
                      checked={!!svgLayers.lineCenter}
                      onChange={(e) => setSvgLayers((p) => ({ ...p, lineCenter: e.target.checked }))}
                      disabled={!svgOverlayOn}
                    />
                    <span className="cvLegendDot cvLegendDot--lc" /> <span>line center</span>
                  </label>
                  <label className="cvToggle">
                    <input
                      type="checkbox"
                      checked={!!svgLayers.yWeighted}
                      onChange={(e) => setSvgLayers((p) => ({ ...p, yWeighted: e.target.checked }))}
                      disabled={!svgOverlayOn}
                    />
                    <span className="cvLegendDot cvLegendDot--w" /> <span>weighted</span>
                  </label>
                  <label className="cvToggle">
                    <input
                      type="checkbox"
                      checked={!!svgLayers.yMaskMedian}
                      onChange={(e) => setSvgLayers((p) => ({ ...p, yMaskMedian: e.target.checked }))}
                      disabled={!svgOverlayOn}
                    />
                    <span className="cvLegendDot cvLegendDot--m" /> <span>mask median</span>
                  </label>
                  <label className="cvToggle">
                    <input
                      type="checkbox"
                      checked={!!svgLayers.manualCenter}
                      onChange={(e) => setSvgLayers((p) => ({ ...p, manualCenter: e.target.checked }))}
                      disabled={!svgOverlayOn}
                    />
                    <span className="cvLegendDot cvLegendDot--mc" /> <span>manual</span>
                  </label>
                </div>
                <div className="cvFrameMetaRow">
                  <span className="cvFrameMetaKey">ROI x0</span>
                  <span className="cvFrameMetaVal">{formatMetric(activeFrame?.roiX0, 0)}</span>
                </div>
                <div className="cvFrameMetaRow">
                  <span className="cvFrameMetaKey">ROI x1</span>
                  <span className="cvFrameMetaVal">{formatMetric(activeFrame?.roiX1, 0)}</span>
                </div>
                <div className="cvFrameMetaRow">
                  <span className="cvFrameMetaKey">ROI y0</span>
                  <span className="cvFrameMetaVal">{formatMetric(activeFrame?.roiY0, 0)}</span>
                </div>
                <div className="cvFrameMetaRow">
                  <span className="cvFrameMetaKey">ROI y1</span>
                  <span className="cvFrameMetaVal">{formatMetric(activeFrame?.roiY1, 0)}</span>
                </div>
                <div className="cvFrameMetaRow">
                  <span className="cvFrameMetaKey">H source</span>
                  <span className="cvFrameMetaVal">
                    {homographyOk ? (activeFrame?.hSource || "centers") : "—"}
                  </span>
                </div>
                <div className="cvFrameMetaRow">
                  <span className="cvFrameMetaKey">mean error</span>
                  <span className="cvFrameMetaVal">
                    {homographyOk && activeFrame?.calibrationMaeMm != null
                      ? formatMeanErrorMm(activeFrame?.calibrationMaeMm)
                      : "—"}
                  </span>
                </div>
                <div className="cvFrameMetaRow cvFrameMetaRow--hint">
                  <span className="cvFrameMetaVal cvFrameMetaVal--hint" title="Гомография переводит пиксель в мм в плоскости печати; высота над полом — по модели по углам (вертикаль от пола).">
                    (x,y) мм — в плоскости мишени; «высота над полом» — вертикально от пола. Если лазер не
                    лежит в этой плоскости (только пол), оценка может смещаться.
                  </span>
                </div>
                <div className="cvFrameMetaRow">
                  <span className="cvFrameMetaKey">y_weighted_exg</span>
                  <span className="cvFrameMetaVal">
                    {formatYMetricWithMm(
                      activeFrame?.yWeightedExg,
                      activeFrame?.roiX0,
                      activeFrame?.roiX1,
                      homographyH,
                      homographyOk,
                      activeFrame?.yWeightedExgFloorMm
                    )}
                  </span>
                </div>
                <div className="cvFrameMetaRow">
                  <span className="cvFrameMetaKey">y_mask_median</span>
                  <span className="cvFrameMetaVal">
                    {formatYMetricWithMm(
                      activeFrame?.yMaskMedian,
                      activeFrame?.roiX0,
                      activeFrame?.roiX1,
                      homographyH,
                      homographyOk,
                      activeFrame?.yMaskMedianFloorMm
                    )}
                  </span>
                </div>
                <div className="cvFrameMetaRow">
                  <span className="cvFrameMetaKey">manual center</span>
                  <span className="cvFrameMetaVal">
                    {manualCenter
                      ? formatManualCenterWithMm(manualCenter, homographyH, homographyOk, floorPlane)
                      : "—"}
                  </span>
                </div>
                <div className="cvFrameMetaRow">
                  <span className="cvFrameMetaKey">k (line)</span>
                  <span className="cvFrameMetaVal">
                    {formatKLineWithMm(
                      activeFrame?.lineK,
                      activeFrame?.lineB,
                      activeFrame?.roiX0,
                      activeFrame?.roiX1,
                      homographyH,
                      homographyOk
                    )}
                  </span>
                </div>
                <div className="cvFrameMetaRow">
                  <span className="cvFrameMetaKey">b (line)</span>
                  <span className="cvFrameMetaVal">
                    {formatBLineWithMm(activeFrame?.lineB, activeFrame?.roiX0, homographyH, homographyOk)}
                  </span>
                </div>
                <div className="cvFrameMetaRow">
                  <span className="cvFrameMetaKey">line center</span>
                  <span className="cvFrameMetaVal">{formatLineCenterWithMm(activeFrame, homographyH, homographyOk)}</span>
                </div>
                <div className="cvFrameMetaRow">
                  <span className="cvFrameMetaKey">bbox</span>
                  <span className="cvFrameMetaVal">
                    {activeFrame?.bboxX0 !== null &&
                    activeFrame?.bboxX0 !== undefined &&
                    activeFrame?.bboxY0 !== null &&
                    activeFrame?.bboxY0 !== undefined &&
                    activeFrame?.bboxX1 !== null &&
                    activeFrame?.bboxX1 !== undefined &&
                    activeFrame?.bboxY1 !== null &&
                    activeFrame?.bboxY1 !== undefined
                      ? `${formatMetric(activeFrame?.bboxX0, 1)}, ${formatMetric(activeFrame?.bboxY0, 1)}; ${formatMetric(activeFrame?.bboxX1, 1)}, ${formatMetric(activeFrame?.bboxY1, 1)}`
                      : "—"}
                  </span>
                </div>
              </div>

              <div className="cvFrameMeta cvFrameMeta--aruco" aria-label="ArUco">
                <div className="cvFrameMetaTitleRow">
                  <div className="cvFrameMetaTitle">ArUco</div>
                  <button
                    type="button"
                    className={svgArucoOverlayOn ? "miniModeBtn miniModeBtn--active" : "miniModeBtn"}
                    disabled={!arucoResult || !previewSrc || previewMode !== "raw"}
                    onClick={() => setSvgArucoOverlayOn((v) => !v)}
                    title="SVG overlay ArUco (только на Raw, после детекции кнопкой Aruco)"
                  >
                    SVG
                  </button>
                </div>
                {arucoVideoSampleResult && (
                  <div className="cvFrameMetaRow">
                    <span className="cvFrameMetaKey">видео (все кадры)</span>
                    <span
                      className="cvFrameMetaVal cvFrameMetaVal--clip"
                      title={JSON.stringify(
                        pickAruco(arucoVideoSampleResult, "aggregateAllVideos", "aggregate_all_videos") ?? null
                      )}
                    >
                      {arucoVideoSampleResult?.ok ? "OK" : "fail"} • stride{" "}
                      {pickAruco(arucoVideoSampleResult, "frameStride", "frame_stride") ?? "—"} •{" "}
                      {(() => {
                        const agg = pickAruco(
                          arucoVideoSampleResult,
                          "aggregateAllVideos",
                          "aggregate_all_videos"
                        );
                        const bk = agg?.by_key ?? agg?.byKey;
                        return bk && typeof bk === "object"
                          ? `${Object.keys(bk).length} метрик`
                          : "—";
                      })()}
                    </span>
                  </div>
                )}
                <div className="cvFrameToggles" aria-label="Слои SVG ArUco">
                  <label className="cvToggle">
                    <input
                      type="checkbox"
                      checked={!!arucoSvgLayers.markerFrames}
                      onChange={(e) => setArucoSvgLayers((p) => ({ ...p, markerFrames: e.target.checked }))}
                      disabled={!svgArucoOverlayOn}
                    />
                    <span className="cvLegendDot cvLegendDot--arucoFrame" /> <span>рамки</span>
                  </label>
                  <label className="cvToggle">
                    <input
                      type="checkbox"
                      checked={!!arucoSvgLayers.markerIds}
                      onChange={(e) => setArucoSvgLayers((p) => ({ ...p, markerIds: e.target.checked }))}
                      disabled={!svgArucoOverlayOn}
                    />
                    <span>id</span>
                  </label>
                  <label className="cvToggle">
                    <input
                      type="checkbox"
                      checked={!!arucoSvgLayers.orderedCenters}
                      onChange={(e) => setArucoSvgLayers((p) => ({ ...p, orderedCenters: e.target.checked }))}
                      disabled={!svgArucoOverlayOn}
                    />
                    <span className="cvLegendDot cvLegendDot--arucoCenter" /> <span>центры</span>
                  </label>
                  <label className="cvToggle">
                    <input
                      type="checkbox"
                      checked={!!arucoSvgLayers.orderedQuad}
                      onChange={(e) => setArucoSvgLayers((p) => ({ ...p, orderedQuad: e.target.checked }))}
                      disabled={!svgArucoOverlayOn}
                    />
                    <span>TL→BL</span>
                  </label>
                  <label className="cvToggle">
                    <input
                      type="checkbox"
                      checked={!!arucoSvgLayers.cornerVerts}
                      onChange={(e) => setArucoSvgLayers((p) => ({ ...p, cornerVerts: e.target.checked }))}
                      disabled={!svgArucoOverlayOn}
                    />
                    <span className="cvLegendDot cvLegendDot--arucoCorner" /> <span>углы</span>
                  </label>
                  <label className="cvToggle">
                    <input
                      type="checkbox"
                      checked={!!arucoSvgLayers.cornerAngles}
                      onChange={(e) => setArucoSvgLayers((p) => ({ ...p, cornerAngles: e.target.checked }))}
                      disabled={!svgArucoOverlayOn}
                    />
                    <span>∠°</span>
                  </label>
                </div>
                <div className="cvFrameMetaRow">
                  <span className="cvFrameMetaKey">ok</span>
                  <span className="cvFrameMetaVal">{arucoResult ? (arucoResult?.ok ? "true" : "false") : "—"}</span>
                </div>
                <div className="cvFrameMetaRow">
                  <span className="cvFrameMetaKey">message</span>
                  <span className="cvFrameMetaVal cvFrameMetaVal--clip" title={pickAruco(arucoResult, "message", "message") || ""}>
                    {pickAruco(arucoResult, "message", "message") != null ? String(pickAruco(arucoResult, "message", "message")) : "—"}
                  </span>
                </div>
                <div className="cvFrameMetaRow">
                  <span className="cvFrameMetaKey">detected_ids</span>
                  <span className="cvFrameMetaVal">
                    {Array.isArray(pickAruco(arucoResult, "detectedIds", "detected_ids"))
                      ? pickAruco(arucoResult, "detectedIds", "detected_ids").join(", ")
                      : "—"}
                  </span>
                </div>
                <div className="cvFrameMetaRow">
                  <span className="cvFrameMetaKey">ordered_ids</span>
                  <span className="cvFrameMetaVal">
                    {Array.isArray(pickAruco(arucoResult, "orderedIdsTlTrBrBl", "ordered_ids_tl_tr_br_bl"))
                      ? pickAruco(arucoResult, "orderedIdsTlTrBrBl", "ordered_ids_tl_tr_br_bl").join(", ")
                      : "—"}
                  </span>
                </div>
                <div className="cvFrameMetaRow">
                  <span className="cvFrameMetaKey">image_points_px</span>
                  <span className="cvFrameMetaVal cvFrameMetaVal--clip" title={formatPointsPxShort(pickAruco(arucoResult, "imagePointsPxTlTrBrBl", "image_points_px_tl_tr_br_bl"))}>
                    {formatPointsPxShort(pickAruco(arucoResult, "imagePointsPxTlTrBrBl", "image_points_px_tl_tr_br_bl"))}
                  </span>
                </div>
                <div className="cvFrameMetaRow">
                  <span className="cvFrameMetaKey">world_points_mm</span>
                  <span className="cvFrameMetaVal cvFrameMetaVal--clip" title={formatPointsPxShort(pickAruco(arucoResult, "worldPointsMmTlTrBrBl", "world_points_mm_tl_tr_br_bl"))}>
                    {formatPointsPxShort(pickAruco(arucoResult, "worldPointsMmTlTrBrBl", "world_points_mm_tl_tr_br_bl"))}
                  </span>
                </div>
                <div className="cvFrameMetaRow">
                  <span className="cvFrameMetaKey">marker_size_mm</span>
                  <span className="cvFrameMetaVal">{formatMetric(pickAruco(arucoResult, "markerSizeMm", "marker_size_mm"), 2)}</span>
                </div>
                <div className="cvFrameMetaRow">
                  <span className="cvFrameMetaKey">gap_mm</span>
                  <span className="cvFrameMetaVal">{formatMetric(pickAruco(arucoResult, "gapMm", "gap_mm"), 2)}</span>
                </div>
                <div className="cvFrameMetaRow">
                  <span className="cvFrameMetaKey">first_frame_size</span>
                  <span className="cvFrameMetaVal">
                    {Array.isArray(pickAruco(arucoResult, "firstFrameSize", "first_frame_size"))
                      ? pickAruco(arucoResult, "firstFrameSize", "first_frame_size").join(" × ")
                      : "—"}
                  </span>
                </div>
                <div className="cvFrameMetaRow">
                  <span className="cvFrameMetaKey">markers</span>
                  <span className="cvFrameMetaVal">
                    {Array.isArray(pickAruco(arucoResult, "markers", "markers"))
                      ? `${pickAruco(arucoResult, "markers", "markers").length} шт.`
                      : "—"}
                  </span>
                </div>
                <div className="cvFrameMetaRow">
                  <span className="cvFrameMetaKey">size_px (до H)</span>
                  <span
                    className="cvFrameMetaVal cvFrameMetaVal--clip"
                    title={formatMarkersPxBeforeH(pickAruco(arucoResult, "markers", "markers"))}
                  >
                    {formatMarkersPxBeforeH(pickAruco(arucoResult, "markers", "markers"))}
                  </span>
                </div>
                <div className="cvFrameMetaRow">
                  <span className="cvFrameMetaKey">angles_deg</span>
                  <span
                    className="cvFrameMetaVal cvFrameMetaVal--clip"
                    title={formatMarkersAnglesDeg(pickAruco(arucoResult, "markers", "markers"))}
                  >
                    {formatMarkersAnglesDeg(pickAruco(arucoResult, "markers", "markers"))}
                  </span>
                </div>
                <div className="cvFrameMetaRow">
                  <span className="cvFrameMetaKey">corners</span>
                  <span
                    className="cvFrameMetaVal cvFrameMetaVal--clip"
                    title={
                      Array.isArray(pickAruco(arucoResult, "markers", "markers"))
                        ? JSON.stringify(pickAruco(arucoResult, "markers", "markers"))
                        : ""
                    }
                  >
                    {Array.isArray(pickAruco(arucoResult, "markers", "markers"))
                      ? pickAruco(arucoResult, "markers", "markers")
                          .map((m) => {
                            const named = m?.corners_named ?? m?.cornersNamed;
                            if (named && typeof named === "object") return `id${m.id}: ${JSON.stringify(named)}`;
                            return `id${m.id}: ${JSON.stringify(m?.corners)}`;
                          })
                          .join(" | ")
                      : "—"}
                  </span>
                </div>
                <div className="cvFrameMetaRow">
                  <span className="cvFrameMetaKey">H i→w</span>
                  <span className="cvFrameMetaVal cvFrameMetaVal--clip" title={formatMatrix3(pickAruco(arucoResult, "homographyImageToWorld", "homography_image_to_world"))}>
                    {formatMatrix3(pickAruco(arucoResult, "homographyImageToWorld", "homography_image_to_world"))}
                  </span>
                </div>
                <div className="cvFrameMetaRow">
                  <span className="cvFrameMetaKey">H w→i</span>
                  <span className="cvFrameMetaVal cvFrameMetaVal--clip" title={formatMatrix3(pickAruco(arucoResult, "homographyWorldToImage", "homography_world_to_image"))}>
                    {formatMatrix3(pickAruco(arucoResult, "homographyWorldToImage", "homography_world_to_image"))}
                  </span>
                </div>
              </div>
            </div>
          </div>

          <div className="cvThumbsHeader">
            <div className="cvThumbsTitle">Кадры</div>
            {showThumbStripModeSwitch ? (
              <div className="cvThumbsViewSwitch" role="group" aria-label="Вид ленты кадров при нескольких видео">
                <button
                  type="button"
                  className={
                    thumbStripMode === "combined" ? "cvThumbsViewBtn cvThumbsViewBtn--active" : "cvThumbsViewBtn"
                  }
                  onClick={() => setThumbStripMode("combined")}
                >
                  Общая лента
                </button>
                <button
                  type="button"
                  className={
                    thumbStripMode === "perVideo" ? "cvThumbsViewBtn cvThumbsViewBtn--active" : "cvThumbsViewBtn"
                  }
                  onClick={() => setThumbStripMode("perVideo")}
                >
                  По видео
                </button>
              </div>
            ) : null}
          </div>
          {frames.length === 0 ? (
            <div className="cvThumbs cvThumbs--empty" aria-label="Лента thumbnail кадров">
              <div className="cvThumbsPlaceholder">
                {analyzeBusy ? "Ожидание первых кадров…" : "Кадры появятся здесь после «Анализ»."}
              </div>
            </div>
          ) : (
            <div className="cvThumbsStack" aria-label="Ленты thumbnail кадров">
              {thumbStripGroups.map((g) => (
                <div key={g.key} className="cvThumbsBlock">
                  {thumbStripMode === "perVideo" && thumbStripGroups.length > 1 && g.label ? (
                    <div className="cvThumbsVideoCaption" title={g.label}>
                      {g.label}
                    </div>
                  ) : null}
                  <div className="cvThumbs">
                    {g.indices.map((idx) => {
                      const frame = frames[idx];
                      const active = idx === activeFrameIdx;
                      const framePath = frame?.rawFramePath || frame?.debugFramePath;
                      const title = frame?.label ? String(frame.label) : `#${idx + 1}`;
                      const cached = framePath ? imageCacheRef.current.get(framePath) : "";
                      const thumbKey = framePath || `idx-${idx}`;
                      return (
                        <button
                          key={thumbKey}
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
                    })}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}

