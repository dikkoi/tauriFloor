import React, { Suspense, useCallback, useEffect, useMemo, useReducer, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
} from "recharts";
import { useWorkspaceStore, emptyCvAnalysis } from "@/stores/workspaceStore";
import { useUserPrefsStore } from "@/stores/userPrefsStore";
import {
  CV_HISTOGRAM_METRICS,
  CV_HISTOGRAM_METRIC_VALUES,
  buildHistogramCacheKey,
  clampHistBins,
  formatParquetSnapshotId,
  getHistogramRunKey,
  CV_DISTRIBUTION_METRICS,
  CV_DISTRIBUTION_METRIC_VALUES,
  CV_SCATTER_PIXEL_METRICS,
  CV_SCATTER_PIXEL_METRIC_VALUES,
  buildDistCacheKey,
  buildScatterCacheKey,
  clampDistMaxPoints,
  clampScatterMaxPoints,
  ENABLE_DIST_BATCH,
} from "@/cvHistogramMetrics";

const Plot = React.lazy(() => import("./PlotlyLazy"));
const ReactECharts = React.lazy(() => import("./EChartsLazy"));

const PR_ECHARTS_COLORS = [
  "#ef4444",
  "#2563eb",
  "#16a34a",
  "#ca8a04",
  "#9333ea",
  "#0891b2",
  "#ea580c",
  "#db2777",
  "#4f46e5",
  "#0d9488",
  "#65a30d",
  "#c2410c",
  "#7c3aed",
];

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
  const resetCvTransientCatalog = useWorkspaceStore((state) => state.resetCvTransientCatalog);
  const setManualPolylines = useWorkspaceStore((state) => state.setManualPolylines);
  const setManualCenters = useWorkspaceStore((state) => state.setManualCenters);
  const setArucoResultByFrame = useWorkspaceStore((state) => state.setArucoResultByFrame);
  const setArucoVideoSampleResult = useWorkspaceStore((state) => state.setArucoVideoSampleResult);
  const setCvAnalysisStatus = useWorkspaceStore((state) => state.setCvAnalysisStatus);
  const setCvAnalysisError = useWorkspaceStore((state) => state.setCvAnalysisError);
  const activeRunId = useWorkspaceStore((state) => state.activeRunId);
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
  const lastAnalyzeRunId = cv.data?.runId ?? null;
  const arucoResultByFrame = cv.data?.arucoResultByFrame ?? {};
  const arucoVideoSampleResult = cv.data?.arucoVideoSampleResult;
  const thumbStripMode = cv.ui?.thumbStripMode ?? "combined";
  const selected = useMemo(() => new Set(cv.ui?.selectedVideoPaths ?? []), [cv.ui?.selectedVideoPaths]);
  const manualCenters = cv.catalog?.manualCenters ?? {};
  const manualPolylines = cv.catalog?.manualPolylines ?? {};
  const manualPolygonsCount = useMemo(
    () =>
      Object.values(manualPolylines).filter((poly) => {
        const pts = Array.isArray(poly?.points) ? poly.points : [];
        return pts.length > 0;
      }).length,
    [manualPolylines]
  );

  const setStatusLine = useCallback(
    (msg) => setStatus(msg),
    [setStatus]
  );

  const refreshParquetStat = useCallback(async () => {
    if (!lastAnalyzeOutDir) {
      setParquetStat(null);
      return;
    }
    try {
      const s = await invoke("stat_cv_parquet_file", {
        runDir: lastAnalyzeOutDir,
        parquetFileName: "points_analysis.parquet",
      });
      setParquetStat({
        modifiedMs: Number(s.modifiedMs),
        sizeBytes: Number(s.sizeBytes),
      });
    } catch {
      setParquetStat(null);
    }
  }, [lastAnalyzeOutDir]);

  const [busy, setBusy] = useState(false);
  const [bulkActive, setBulkActive] = useState(false);
  const analyzeBusy = cvAnalysisJob?.phase === "running";
  /** Подсветка «занято» только у кнопки, которая запустила прогон (Тюнер vs Анализ). */
  const tunerRunBusy = analyzeBusy && cvAnalysisJob?.jobKind === "tuner";
  const analyzeRunBusy = analyzeBusy && !tunerRunBusy;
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
  const [manualActivePointIdx, setManualActivePointIdx] = useState(null);
  const [runPickerId, setRunPickerId] = useState("");
  const [runRows, setRunRows] = useState([]);
  const [runRowsStatus, setRunRowsStatus] = useState("idle");
  const [savedRoiHint, setSavedRoiHint] = useState(null); // {centerWidthPercent,yStartPercent,yEndPercent}
  /** analysis: Ctrl+ЛКМ — manual center по eventId; tuner: Ctrl+ЛКМ — полигон */
  const [cvPointerMode, setCvPointerMode] = useState("analysis");
  const [histLoading, setHistLoading] = useState(false);
  const [histBatchLoading, setHistBatchLoading] = useState(false);
  const [histBins, setHistBins] = useState(128);
  const [histMetric, setHistMetric] = useState("exg");
  const [histShowLaser, setHistShowLaser] = useState(true);
  const [histShowBg, setHistShowBg] = useState(true);
  const [histNormalize, setHistNormalize] = useState(true);
  /** Кеш гистограмм: ключ buildHistogramCacheKey → { status, data?, error? } */
  const [histCache, setHistCache] = useState(() => ({}));
  const [parquetStat, setParquetStat] = useState(null);

  const runKey = useMemo(
    () => getHistogramRunKey(lastAnalyzeRunId, lastAnalyzeOutDir),
    [lastAnalyzeRunId, lastAnalyzeOutDir]
  );
  const snapshotId = useMemo(
    () => formatParquetSnapshotId(parquetStat?.modifiedMs, parquetStat?.sizeBytes),
    [parquetStat]
  );
  const histBinsClamped = useMemo(() => clampHistBins(histBins), [histBins]);
  const histFullKey = useMemo(
    () => buildHistogramCacheKey(runKey, snapshotId, histMetric, histBinsClamped),
    [runKey, snapshotId, histMetric, histBinsClamped]
  );
  const histCacheEntry = histCache[histFullKey];
  const histResult = histCacheEntry?.status === "success" ? histCacheEntry.data : null;
  const histError = histCacheEntry?.status === "error" ? histCacheEntry.error : "";

  const [distExpanded, setDistExpanded] = useState(false);
  const [distLoading, setDistLoading] = useState(false);
  const [distBatchLoading, setDistBatchLoading] = useState(false);
  const [distMetric, setDistMetric] = useState("exg");
  const [distPlotType, setDistPlotType] = useState("box");
  const [distShowLaser, setDistShowLaser] = useState(true);
  const [distShowBg, setDistShowBg] = useState(true);
  const [distMaxPoints, setDistMaxPoints] = useState(120000);
  /** Кеш распределений: ключ buildDistCacheKey → { status, data?, error? } */
  const [distCache, setDistCache] = useState(() => ({}));
  const [scatterExpanded, setScatterExpanded] = useState(false);
  const [scatterLoading, setScatterLoading] = useState(false);
  const [scatterXMetric, setScatterXMetric] = useState("exg");
  const [scatterYMetric, setScatterYMetric] = useState("g_norm");
  const [scatterMaxPoints, setScatterMaxPoints] = useState(100000);
  const [scatterShowLaser, setScatterShowLaser] = useState(true);
  const [scatterShowBg, setScatterShowBg] = useState(true);
  /** Кеш scatter: ключ buildScatterCacheKey → { status, data?, error? } */
  const [scatterCache, setScatterCache] = useState(() => ({}));

  const distMaxPointsClamped = useMemo(
    () => clampDistMaxPoints(distMaxPoints, distPlotType),
    [distMaxPoints, distPlotType]
  );
  const scatterMaxPointsClamped = useMemo(() => clampScatterMaxPoints(scatterMaxPoints), [scatterMaxPoints]);
  const distFullKey = useMemo(
    () => buildDistCacheKey(runKey, snapshotId, distMetric, distPlotType, distMaxPointsClamped),
    [runKey, snapshotId, distMetric, distPlotType, distMaxPointsClamped]
  );
  const scatterFullKey = useMemo(
    () => buildScatterCacheKey(runKey, snapshotId, scatterXMetric, scatterYMetric, scatterMaxPointsClamped),
    [runKey, snapshotId, scatterXMetric, scatterYMetric, scatterMaxPointsClamped]
  );
  const distCacheEntry = distCache[distFullKey];
  const distResult = distCacheEntry?.status === "success" ? distCacheEntry.data : null;
  const distError = distCacheEntry?.status === "error" ? distCacheEntry.error : "";
  const scatterCacheEntry = scatterCache[scatterFullKey];
  const scatterResult = scatterCacheEntry?.status === "success" ? scatterCacheEntry.data : null;
  const scatterError = scatterCacheEntry?.status === "error" ? scatterCacheEntry.error : "";

  const [rocPrExpanded, setRocPrExpanded] = useState(false);
  const [rocPrLoading, setRocPrLoading] = useState(false);
  const [rocPrResult, setRocPrResult] = useState(null);
  /** metric value -> показывать ли кривую PR на графике */
  const [prSeriesVisible, setPrSeriesVisible] = useState(() => ({}));

  const [dtreeExpanded, setDtreeExpanded] = useState(false);
  const [dtreeLoading, setDtreeLoading] = useState(false);
  const [dtreeResult, setDtreeResult] = useState(null);
  const [dtreeMaxDepth, setDtreeMaxDepth] = useState(3);
  const [dtreeMinLeaf, setDtreeMinLeaf] = useState(100);
  const [dtreeBalanced, setDtreeBalanced] = useState(false);
  const [dtreeRuleMode, setDtreeRuleMode] = useState("balanced");
  const [dtreeMetricSelected, setDtreeMetricSelected] = useState(() => {
    const o = {};
    for (const m of CV_SCATTER_PIXEL_METRICS) {
      o[m.value] = true;
    }
    return o;
  });

  const [ruleEvalText, setRuleEvalText] = useState("");
  const [ruleEvalSplit, setRuleEvalSplit] = useState("full");
  const [ruleEvalLoading, setRuleEvalLoading] = useState(false);
  const [ruleEvalResult, setRuleEvalResult] = useState(null);

  const shellRef = useRef(null);
  const previewFrameRef = useRef(null);
  const previewImgRef = useRef(null);
  const previewPanningRef = useRef(null); // { pointerId, startX, startY, startPanX, startPanY }
  const pointDragRef = useRef(null); // { pointerId, pointIndex }
  const draggingRef = useRef(false);
  const dragModeRef = useRef("add"); // "add" | "remove"
  const bulkActiveRef = useRef(false);
  const pointerSessionRef = useRef(null); // { pointerId, path, startX, startY, didDrag, startWasSelected }
  const imageCacheRef = useRef(new Map()); // path -> dataUrl
  const polylineClipboardRef = useRef(null);
  const polylineHistoryRef = useRef({}); // { [frameKey]: { undo: [...], redo: [...] } }
  const autoSaveDirtyRef = useRef(false);
  const autoSaveTimerRef = useRef(null);
  const histCacheRef = useRef({});
  const histReqGenRef = useRef(0);
  const histBatchReqGenRef = useRef(0);
  const histViewKeyRef = useRef("");
  const distCacheRef = useRef({});
  const distReqGenRef = useRef(0);
  const distBatchReqGenRef = useRef(0);
  const distViewKeyRef = useRef("");
  const scatterCacheRef = useRef({});
  const scatterReqGenRef = useRef(0);
  const scatterViewKeyRef = useRef("");

  const toFrameBaseKey = useCallback(
    (frame, fallback = "") => frame?.label || frame?.rawFramePath || frame?.debugFramePath || fallback,
    []
  );

  const toRunScopedFrameKey = useCallback((frameBaseKey, runIdHint) => {
    const base = typeof frameBaseKey === "string" ? frameBaseKey : "";
    if (!base) return "";
    const rid = typeof runIdHint === "string" ? runIdHint.trim() : "";
    if (!rid) return base;
    const prefix = `${rid}::`;
    return base.startsWith(prefix) ? base : `${prefix}${base}`;
  }, []);

  const resetTransientViewerState = useCallback(() => {
    resetCvTransientCatalog();
    autoSaveDirtyRef.current = false;
    polylineHistoryRef.current = {};
    polylineClipboardRef.current = null;
    setManualActivePointIdx(null);
    setCtrlHover(null);
    setSvgOverlayOn(false);
    setSvgArucoOverlayOn(false);
  }, [resetCvTransientCatalog]);

  useEffect(() => {
    histCacheRef.current = histCache;
  }, [histCache]);

  useEffect(() => {
    distCacheRef.current = distCache;
  }, [distCache]);

  useEffect(() => {
    scatterCacheRef.current = scatterCache;
  }, [scatterCache]);

  useEffect(() => {
    histViewKeyRef.current = histFullKey;
  }, [histFullKey]);

  useEffect(() => {
    distViewKeyRef.current = distFullKey;
  }, [distFullKey]);

  useEffect(() => {
    scatterViewKeyRef.current = scatterFullKey;
  }, [scatterFullKey]);

  useEffect(() => {
    void refreshParquetStat();
  }, [refreshParquetStat]);

  useEffect(() => {
    setHistCache({});
    setDistCache({});
    setScatterCache({});
    setRocPrResult(null);
    setPrSeriesVisible({});
    setDtreeResult(null);
  }, [lastAnalyzeOutDir, lastAnalyzeRunId]);

  /** Очистка status при смене ключа dist/scatter, если для нового ключа нет успешной записи в кеше. */
  useEffect(() => {
    const e = distCache[distFullKey];
    if (!e || e.status !== "success") {
      setStatusLine("");
    }
  }, [distFullKey, distCache, setStatusLine]);

  useEffect(() => {
    const e = scatterCache[scatterFullKey];
    if (!e || e.status !== "success") {
      setStatusLine("");
    }
  }, [scatterFullKey, scatterCache, setStatusLine]);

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
  const activeFrameBaseKey = toFrameBaseKey(activeFrame, String(activeFrameIdx));
  const activeFrameKey = toRunScopedFrameKey(activeFrameBaseKey, lastAnalyzeRunId);
  const activeEventId =
    typeof activeFrame?.eventId === "string" && activeFrame.eventId.trim().length > 0
      ? activeFrame.eventId.trim()
      : "";
  const manualCenter =
    activeEventId && manualCenters?.[activeEventId] != null
      ? manualCenters[activeEventId]
      : null;
  const manualPolyline = manualPolylines?.[activeFrameKey] ?? null;
  const manualPolylinePoints = Array.isArray(manualPolyline?.points) ? manualPolyline.points : [];
  const hasManualPolyline = manualPolylinePoints.length > 0;
  const isManualPolylineComplete = !!manualPolyline?.isComplete;
  const arucoResult = arucoResultByFrame?.[activeFrameKey] ?? null;

  const homographyH = activeFrame?.homographyImageToWorld;
  const homographyOk = activeFrame?.homographyOk === true;
  const floorPlane = {
    a: activeFrame?.floorHeightA,
    b: activeFrame?.floorHeightB,
    c: activeFrame?.floorHeightC,
  };

  useEffect(() => {
    setManualActivePointIdx(null);
  }, [activeFrameKey]);

  const pushPolylineUndoSnapshot = useCallback(
    (fk) => {
      if (!fk) return;
      const h = polylineHistoryRef.current;
      if (!h[fk]) h[fk] = { undo: [], redo: [] };
      const cur = (cv.catalog?.manualPolylines || {})[fk] || null;
      h[fk].undo.push(cur ? JSON.parse(JSON.stringify(cur)) : null);
      if (h[fk].undo.length > 50) h[fk].undo.shift();
      h[fk].redo = [];
    },
    [cv.catalog?.manualPolylines]
  );

  const annotatedFrameKeys = useMemo(() => {
    const set = new Set();
    for (const [key, poly] of Object.entries(manualPolylines)) {
      if (Array.isArray(poly?.points) && poly.points.length > 0) {
        set.add(key);
      }
    }
    return set;
  }, [manualPolylines]);

  const annotationProgress = useMemo(() => {
    const total = frames.length;
    const done = annotatedFrameKeys.size;
    return { done, total };
  }, [annotatedFrameKeys, frames.length]);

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

    const roiX0Raw = Number(activeFrame?.roiX0);
    const roiX1Raw = Number(activeFrame?.roiX1);
    const roiY0Raw = Number(activeFrame?.roiY0 ?? 0);
    const roiY1Raw = Number(activeFrame?.roiY1 != null ? activeFrame?.roiY1 : H);
    const hasRoiRaw =
      Number.isFinite(roiX0Raw) &&
      Number.isFinite(roiX1Raw) &&
      roiX1Raw > roiX0Raw &&
      Number.isFinite(roiY0Raw) &&
      Number.isFinite(roiY1Raw) &&
      roiY1Raw > roiY0Raw;
    const roiHint = savedRoiHint || {
      centerWidthPercent: analyzeSettings.roiCenterWidthPercent ?? 40,
      yStartPercent: analyzeSettings.roiYStartPercent ?? 0,
      yEndPercent: analyzeSettings.roiYEndPercent ?? 100,
    };
    const hintWFrac = Math.max(0.05, Math.min(1, Number(roiHint?.centerWidthPercent ?? 40) / 100));
    const hintY0Frac = Math.max(0, Math.min(1, Number(roiHint?.yStartPercent ?? 0) / 100));
    const hintY1Frac = Math.max(0, Math.min(1, Number(roiHint?.yEndPercent ?? 100) / 100));
    const hintX0 = Math.max(0, Math.floor((W * (1 - hintWFrac)) / 2));
    const hintX1 = Math.min(W, Math.ceil(hintX0 + W * hintWFrac));
    const hintY0 = Math.max(0, Math.floor(H * Math.min(hintY0Frac, hintY1Frac)));
    const hintY1 = Math.min(H, Math.ceil(H * Math.max(hintY0Frac, hintY1Frac)));
    const roiX0 = hasRoiRaw ? roiX0Raw : hintX0;
    const roiX1 = hasRoiRaw ? roiX1Raw : hintX1;
    const roiY0 = hasRoiRaw ? roiY0Raw : hintY0;
    const roiY1 = hasRoiRaw ? roiY1Raw : hintY1;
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
  }, [activeFrame, analyzeSettings.roiCenterWidthPercent, analyzeSettings.roiYEndPercent, analyzeSettings.roiYStartPercent, manualCenter, previewFit.naturalH, previewFit.naturalW, previewMode, savedRoiHint, svgLayers, svgOverlayOn]);


  const annotationSvg = useMemo(() => {
    if (!previewFit?.naturalW || !previewFit?.naturalH) return null;
    if (!previewSrc) return null;
    const W = Number(previewFit.naturalW);
    const H = Number(previewFit.naturalH);
    if (!(W > 0 && H > 0)) return null;
    if (!hasManualPolyline) return null;
    const pts = manualPolylinePoints
      .map((p) => {
        const x = Number(p?.x);
        const y = Number(p?.y);
        if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
        return [x, y];
      })
      .filter(Boolean);
    if (!pts.length) return null;
    const polyPoints = pts.map((p) => `${formatMetric(p[0], 3)},${formatMetric(p[1], 3)}`).join(" ");
    return (
      <svg className="cvPreviewSvg" viewBox={`0 0 ${W} ${H}`} width={W} height={H} aria-hidden="true">
        {pts.length >= 2 && (
          <polygon
            points={polyPoints}
            fill={isManualPolylineComplete ? "rgba(34,197,94,0.10)" : "rgba(250,204,21,0.08)"}
            stroke={isManualPolylineComplete ? "rgba(34,197,94,0.95)" : "rgba(250,204,21,0.95)"}
            strokeWidth="2"
          />
        )}
        {pts.map((p, i) => (
          <circle
            key={`manual-poly-${i}`}
            cx={p[0]}
            cy={p[1]}
            r={i === 0 ? "5.5" : "4.5"}
            fill={i === 0 ? "rgba(249,115,22,0.98)" : "rgba(250,204,21,0.98)"}
            stroke="rgba(15,23,42,0.65)"
            strokeWidth="1.2"
          />
        ))}
      </svg>
    );
  }, [hasManualPolyline, isManualPolylineComplete, manualPolylinePoints, previewFit.naturalH, previewFit.naturalW, previewSrc]);

  const manualActionAnchor = useMemo(() => {
    if (!hasManualPolyline) return null;
    const points = manualPolylinePoints;
    let idx = Number.isInteger(manualActivePointIdx) ? manualActivePointIdx : points.length - 1;
    if (!(idx >= 0 && idx < points.length)) idx = points.length - 1;
    const p = points[idx];
    const x = Number(p?.x);
    const y = Number(p?.y);
    if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
    const s = (previewFit.baseScale || 1) * (previewTransform.zoom || 1);
    const tx = (previewFit.baseX || 0) + (previewTransform.pan?.x || 0);
    const ty = (previewFit.baseY || 0) + (previewTransform.pan?.y || 0);
    if (!(s > 1e-9)) return null;
    return { idx, x, y, cx: tx + x * s, cy: ty + y * s };
  }, [
    hasManualPolyline,
    manualActivePointIdx,
    manualPolylinePoints,
    previewFit.baseScale,
    previewFit.baseX,
    previewFit.baseY,
    previewTransform.pan?.x,
    previewTransform.pan?.y,
    previewTransform.zoom,
  ]);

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

  const refreshRuns = useCallback(async () => {
    setRunRowsStatus("loading");
    try {
      const rows = await invoke("list_cv_runs_for_viewer");
      const normalized = Array.isArray(rows) ? rows : [];
      setRunRows(normalized);
      setRunRowsStatus("ready");
      if (!runPickerId && normalized.length > 0) {
        const firstId = String(normalized[0]?.runId || "");
        setRunPickerId(firstId);
        setActiveRunId(firstId || null);
      }
    } catch (e) {
      setRunRows([]);
      setRunRowsStatus("error");
    }
  }, [runPickerId, setActiveRunId]);

  useEffect(() => {
    load();
  }, [load]);

  useEffect(() => {
    refreshRuns();
  }, [refreshRuns]);

  useEffect(() => {
    if (activeRunId && activeRunId !== runPickerId) {
      setRunPickerId(activeRunId);
    }
  }, [activeRunId, runPickerId]);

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
    resetTransientViewerState();
    setSavedRoiHint({
      centerWidthPercent: analyzeSettings.roiCenterWidthPercent ?? 40,
      yStartPercent: analyzeSettings.roiYStartPercent ?? 0,
      yEndPercent: analyzeSettings.roiYEndPercent ?? 100,
    });
    setPreviewSrc("");
    setActiveFrameIdx(0);
    setPreviewMode("raw");
    dispatchPreviewTransform({ type: "reset" });
    imageCacheRef.current = new Map();
    setThumbVersion((v) => v + 1);
    try {
      const ruleTrim = (analyzeSettings.laserPixelRule || "").trim();
      const fbTrim = (analyzeSettings.laserFallbackRule || "").trim();
      if (ruleTrim || fbTrim) {
        try {
          const vr = await invoke("validate_cv_laser_rule", {
            request: { ruleText: ruleTrim, fallbackRuleText: fbTrim },
          });
          if (vr && vr.ok === false) {
            resetCvAnalysisJob();
            setCvAnalysisStatus("error");
            setStatusLine(`Правило маски: ошибка • ${String(vr.error || "parse")}`);
            return;
          }
        } catch (ve) {
          resetCvAnalysisJob();
          setCvAnalysisStatus("error");
          setStatusLine(`Проверка правила: ${String(ve?.message ?? ve)}`);
          return;
        }
      }
      const request = {
        selectedPaths,
        ...analyzeSettings,
      };
      const started = await invoke("start_cv_analysis", { request });
      setCvAnalysisJob({
        phase: "running",
        jobKind: "analyze",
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
    resetTransientViewerState,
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

  const handleTuner = useCallback(async () => {
    const selectedPaths = Array.from(selected);
    if (!selectedPaths.length) {
      setStatusLine("Нужно выбрать хотя бы один файл для раскадровки.");
      return;
    }

    setCvAnalysisStatus("loading");
    setCvAnalysisError(null);
    patchCvSession({
      ui: {
        statusLine: "Запускаю раскадровку выбранных видео…",
        thumbStripMode: "combined",
      },
      data: {
        frames: [],
        lastAnalyzeVideoPaths: selectedPaths,
        arucoResultByFrame: {},
        arucoVideoSampleResult: null,
      },
    });
    resetTransientViewerState();
    setSavedRoiHint({
      centerWidthPercent: analyzeSettings.roiCenterWidthPercent ?? 40,
      yStartPercent: analyzeSettings.roiYStartPercent ?? 0,
      yEndPercent: analyzeSettings.roiYEndPercent ?? 100,
    });
    setPreviewSrc("");
    setActiveFrameIdx(0);
    setPreviewMode("raw");
    dispatchPreviewTransform({ type: "reset" });
    imageCacheRef.current = new Map();
    setThumbVersion((v) => v + 1);
    try {
      const ruleTrim = (analyzeSettings.laserPixelRule || "").trim();
      const fbTrim = (analyzeSettings.laserFallbackRule || "").trim();
      if (ruleTrim || fbTrim) {
        try {
          const vr = await invoke("validate_cv_laser_rule", {
            request: { ruleText: ruleTrim, fallbackRuleText: fbTrim },
          });
          if (vr && vr.ok === false) {
            resetCvAnalysisJob();
            setCvAnalysisStatus("error");
            setStatusLine(`Правило маски: ошибка • ${String(vr.error || "parse")}`);
            return;
          }
        } catch (ve) {
          resetCvAnalysisJob();
          setCvAnalysisStatus("error");
          setStatusLine(`Проверка правила: ${String(ve?.message ?? ve)}`);
          return;
        }
      }
      const request = {
        selectedPaths,
        ...analyzeSettings,
      };
      const started = await invoke("start_cv_tuner", { request });
      setCvAnalysisJob({
        phase: "running",
        jobKind: "tuner",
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
          statusLine: `Ошибка запуска раскадровки: ${msg}`,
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
    resetTransientViewerState,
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

  const handleSavePointsJson = useCallback(async () => {
    if (!lastAnalyzeOutDir) {
      setStatusLine("Нет папки run: сначала запусти «Тюнер» или «Анализ».");
      return;
    }
    const polygons = Object.entries(manualPolylines)
      .map(([frameKey, poly]) => {
        const points = Array.isArray(poly?.points)
          ? poly.points
              .map((p) => ({ x: Number(p?.x), y: Number(p?.y) }))
              .filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y))
          : [];
        return {
          frameKey,
          isComplete: !!poly?.isComplete,
          points,
        };
      })
      .filter((poly) => poly.points.length > 0);
    if (!polygons.length) {
      setStatusLine("Нет точек для сохранения.");
      return;
    }
    const framesPayload = frames.map((f) => ({
      frameKey: toRunScopedFrameKey(toFrameBaseKey(f, ""), lastAnalyzeRunId),
      label: f?.label || "",
      rawFramePath: f?.rawFramePath || "",
      videoFile: f?.videoFile || null,
    }));
    try {
      const result = await invoke("save_cv_tuner_points_json", {
        request: {
          outDir: lastAnalyzeOutDir,
          runId: lastAnalyzeRunId,
          frameStride: analyzeSettings.frameStride ?? 1,
          roiCenterWidthPercent: analyzeSettings.roiCenterWidthPercent ?? 40,
          roiYStartPercent: analyzeSettings.roiYStartPercent ?? 0,
          roiYEndPercent: analyzeSettings.roiYEndPercent ?? 100,
          videoPaths: lastAnalyzeVideoPaths,
          frames: framesPayload,
          polygons,
        },
      });
      const outPath = typeof result?.outputPath === "string" ? result.outputPath : "";
      const framesCount = Number(result?.framesCount ?? framesPayload.length);
      const polygonsCount = Number(result?.polygonsCount ?? polygons.length);
      autoSaveDirtyRef.current = false;
      setStatusLine(
        `Точки сохранены: polygons=${Number.isFinite(polygonsCount) ? polygonsCount : polygons.length}, frames=${Number.isFinite(framesCount) ? framesCount : framesPayload.length}${outPath ? ` • ${outPath}` : ""}`
      );
    } catch (e) {
      setStatusLine(`Ошибка сохранения точек: ${String(e?.message ?? e)}`);
    }
  }, [
    analyzeSettings.frameStride,
    frames,
    lastAnalyzeOutDir,
    lastAnalyzeRunId,
    lastAnalyzeVideoPaths,
    manualPolylines,
    setStatusLine,
    toFrameBaseKey,
    toRunScopedFrameKey,
  ]);

  useEffect(() => {
    if (!autoSaveDirtyRef.current) return;
    if (!lastAnalyzeOutDir || !frames.length) return;
    clearTimeout(autoSaveTimerRef.current);
    autoSaveTimerRef.current = setTimeout(async () => {
      if (!autoSaveDirtyRef.current) return;
      const polygons = Object.entries(manualPolylines)
        .map(([frameKey, poly]) => ({
          frameKey,
          isComplete: !!poly?.isComplete,
          points: (Array.isArray(poly?.points) ? poly.points : [])
            .map((p) => ({ x: Number(p?.x), y: Number(p?.y) }))
            .filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y)),
        }))
        .filter((p) => p.points.length > 0);
      if (!polygons.length) return;
      try {
        await invoke("save_cv_tuner_points_json", {
          request: {
            outDir: lastAnalyzeOutDir,
            runId: lastAnalyzeRunId,
            frameStride: analyzeSettings.frameStride ?? 1,
            roiCenterWidthPercent: analyzeSettings.roiCenterWidthPercent ?? 40,
            roiYStartPercent: analyzeSettings.roiYStartPercent ?? 0,
            roiYEndPercent: analyzeSettings.roiYEndPercent ?? 100,
            videoPaths: lastAnalyzeVideoPaths,
            frames: frames.map((f) => ({
              frameKey: toRunScopedFrameKey(toFrameBaseKey(f, ""), lastAnalyzeRunId),
              label: f?.label || "",
              rawFramePath: f?.rawFramePath || "",
              videoFile: f?.videoFile || null,
            })),
            polygons,
          },
        });
        autoSaveDirtyRef.current = false;
      } catch { /* silent */ }
    }, 3000);
    return () => clearTimeout(autoSaveTimerRef.current);
  }, [analyzeSettings, frames, lastAnalyzeOutDir, lastAnalyzeRunId, lastAnalyzeVideoPaths, manualPolylines, toFrameBaseKey, toRunScopedFrameKey]);

  const handlePointsAnalysis = useCallback(async () => {
    if (!lastAnalyzeOutDir) {
      setStatusLine("Нет папки run: сначала запусти «Тюнер» или «Анализ».");
      return;
    }
    try {
      setStatusLine("Анализ точек: читаю разметку, считаю метрики…");
      const result = await invoke("export_cv_points_analysis_parquet", {
        request: {
          runDir: lastAnalyzeOutDir,
          runId: lastAnalyzeRunId,
          annotationsFileName: "tuner_points_annotations.json",
          outputFileName: "points_analysis.parquet",
        },
      });
      const outPath = typeof result?.outputPath === "string" ? result.outputPath : "";
      const total = Number(result?.framesTotal ?? 0);
      const laser = Number(result?.framesWithLaser ?? 0);
      const bg = Number(result?.framesBackground ?? 0);
      setStatusLine(
        `Анализ точек: готово • кадров: ${total} (лазер: ${laser}, фон: ${bg})${outPath ? ` • ${outPath}` : ""}`
      );
      await refreshParquetStat();
    } catch (e) {
      setStatusLine(`Анализ точек: ошибка • ${String(e?.message ?? e)}`);
    }
  }, [lastAnalyzeOutDir, lastAnalyzeRunId, refreshParquetStat, setStatusLine]);

  const buildHistogramSingle = useCallback(
    async (forceRecalculate) => {
      if (!lastAnalyzeOutDir) {
        setStatusLine("Нет папки run: сначала открой или запусти прогон.");
        return;
      }
      if (!snapshotId) {
        setStatusLine("Нет points_analysis.parquet в папке run — сначала «Анализ точек».");
        return;
      }
      const key = buildHistogramCacheKey(runKey, snapshotId, histMetric, histBinsClamped);
      if (!forceRecalculate && histCacheRef.current[key]?.status === "success") {
        setStatusLine(
          `Гистограмма ${String(histMetric).toUpperCase()}: уже в кеше • bins=${histBinsClamped}`
        );
        return;
      }
      const gen = ++histReqGenRef.current;
      setHistLoading(true);
      try {
        setHistCache((prev) => {
          const next = { ...prev };
          delete next[key];
          return next;
        });
        setStatusLine(`Гистограмма ${String(histMetric).toUpperCase()}: читаю Parquet и считаю бины…`);
        const result = await invoke("build_cv_exg_histogram", {
          request: {
            runDir: lastAnalyzeOutDir,
            parquetFileName: "points_analysis.parquet",
            metric: histMetric,
            bins: histBinsClamped,
          },
        });
        if (gen !== histReqGenRef.current) return;
        setHistCache((prev) => ({
          ...prev,
          [key]: { status: "success", data: result },
        }));
        if (histViewKeyRef.current !== key) return;
        if (result?.histogramAvailable === false) {
          setStatusLine(
            `Гистограмма ${String(histMetric).toUpperCase()}: n/a • ${String(result?.reason || "метрика не поддерживает гистограмму")}`
          );
        } else {
          const laserN = Number(result?.laserN ?? 0);
          const bgN = Number(result?.bgN ?? 0);
          const binsOut = Number(result?.bins ?? histBinsClamped);
          setStatusLine(
            `Гистограмма ${String(histMetric).toUpperCase()}: готово • bins=${binsOut} • laser=${laserN} • bg=${bgN}`
          );
        }
      } catch (e) {
        if (gen !== histReqGenRef.current) return;
        const msg = String(e?.message ?? e);
        setHistCache((prev) => ({
          ...prev,
          [key]: { status: "error", error: msg },
        }));
        if (histViewKeyRef.current === key) {
          setStatusLine(`Гистограмма ${String(histMetric).toUpperCase()}: ошибка • ${msg}`);
        }
      } finally {
        if (gen === histReqGenRef.current) setHistLoading(false);
      }
    },
    [
      lastAnalyzeOutDir,
      runKey,
      snapshotId,
      histMetric,
      histBinsClamped,
      setStatusLine,
    ]
  );

  const handleBuildHistogram = useCallback(() => buildHistogramSingle(false), [buildHistogramSingle]);

  const handleRecalculateHistogram = useCallback(() => buildHistogramSingle(true), [buildHistogramSingle]);

  const handleBuildAllHistograms = useCallback(async () => {
    if (!lastAnalyzeOutDir) {
      setStatusLine("Нет папки run: сначала открой или запусти прогон.");
      return;
    }
    if (!snapshotId) {
      setStatusLine("Нет points_analysis.parquet в папке run — сначала «Анализ точек».");
      return;
    }
    const gen = ++histBatchReqGenRef.current;
    setHistBatchLoading(true);
    try {
      setStatusLine("Гистограммы: пакетный расчёт…");
      const batch = await invoke("build_cv_histograms_batch", {
        request: {
          runDir: lastAnalyzeOutDir,
          parquetFileName: "points_analysis.parquet",
          bins: histBinsClamped,
          metrics: CV_HISTOGRAM_METRIC_VALUES,
        },
      });
      if (gen !== histBatchReqGenRef.current) return;
      const results = batch?.results || {};
      const updates = {};
      let okN = 0;
      let errN = 0;
      for (const metric of CV_HISTOGRAM_METRIC_VALUES) {
        const r = results[metric];
        if (!r) continue;
        const k = buildHistogramCacheKey(runKey, snapshotId, metric, histBinsClamped);
        if (r.ok && r.data) {
          updates[k] = { status: "success", data: r.data };
          okN += 1;
        } else {
          const err =
            typeof r.error === "string" && r.error.length
              ? r.error
              : "ошибка метрики";
          updates[k] = { status: "error", error: err };
          errN += 1;
        }
      }
      setHistCache((prev) => ({ ...prev, ...updates }));
      setStatusLine(
        `Гистограммы (пакет): готово ${okN}, ошибок ${errN} • bins=${histBinsClamped}`
      );
    } catch (e) {
      if (gen !== histBatchReqGenRef.current) return;
      const msg = String(e?.message ?? e);
      setStatusLine(`Гистограммы (пакет): ошибка • ${msg}`);
    } finally {
      if (gen === histBatchReqGenRef.current) setHistBatchLoading(false);
    }
  }, [lastAnalyzeOutDir, runKey, snapshotId, histBinsClamped, setStatusLine]);

  const DIST_CACHE_MAX = 25;

  const mergeDistCacheSuccess = useCallback((prev, key, data) => {
    const next = { ...prev, [key]: { status: "success", data } };
    let ks = Object.keys(next);
    while (ks.length > DIST_CACHE_MAX) {
      const drop = ks[0];
      delete next[drop];
      ks = Object.keys(next);
    }
    return next;
  }, []);

  const buildDistributionSingle = useCallback(
    async (forceRecalculate) => {
      if (!lastAnalyzeOutDir) {
        setStatusLine("Нет папки run: сначала открой или запусти прогон.");
        return;
      }
      if (!snapshotId) {
        setStatusLine("Нет points_analysis.parquet в папке run — сначала «Анализ точек».");
        return;
      }
      const key = buildDistCacheKey(runKey, snapshotId, distMetric, distPlotType, distMaxPointsClamped);
      if (!forceRecalculate && distCacheRef.current[key]?.status === "success") {
        setStatusLine(
          `${String(distPlotType).toUpperCase()} ${String(distMetric).toUpperCase()}: уже в кеше • maxPts=${distMaxPointsClamped}`
        );
        return;
      }
      const gen = ++distReqGenRef.current;
      setDistLoading(true);
      try {
        setDistCache((prev) => {
          const next = { ...prev };
          delete next[key];
          return next;
        });
        setStatusLine(`${String(distPlotType).toUpperCase()} ${String(distMetric).toUpperCase()}: читаю Parquet…`);
        const result = await invoke("build_cv_distribution_plot", {
          request: {
            runDir: lastAnalyzeOutDir,
            parquetFileName: "points_analysis.parquet",
            metric: distMetric,
            plotType: distPlotType,
            maxPointsPerClass: distMaxPointsClamped,
          },
        });
        if (gen !== distReqGenRef.current) return;
        setDistCache((prev) => mergeDistCacheSuccess(prev, key, result));
        if (distViewKeyRef.current !== key) return;
        if (result?.plotAvailable === false) {
          setStatusLine(
            `${String(distPlotType).toUpperCase()} ${String(distMetric).toUpperCase()}: n/a • ${String(result?.reasonMessage || result?.reasonCode || "not available")}`
          );
        } else {
          const laserN = Number(result?.laserNSampled ?? 0);
          const bgN = Number(result?.bgNSampled ?? 0);
          setStatusLine(
            `${String(distPlotType).toUpperCase()} ${String(distMetric).toUpperCase()}: готово • laser=${laserN} • bg=${bgN}`
          );
        }
      } catch (e) {
        if (gen !== distReqGenRef.current) return;
        const msg = String(e?.message ?? e);
        setDistCache((prev) => ({
          ...prev,
          [key]: { status: "error", error: msg },
        }));
        if (distViewKeyRef.current === key) {
          setStatusLine(`${String(distPlotType).toUpperCase()} ${String(distMetric).toUpperCase()}: ошибка • ${msg}`);
        }
      } finally {
        if (gen === distReqGenRef.current) setDistLoading(false);
      }
    },
    [
      lastAnalyzeOutDir,
      runKey,
      snapshotId,
      distMetric,
      distPlotType,
      distMaxPointsClamped,
      mergeDistCacheSuccess,
      setStatusLine,
    ]
  );

  const handleBuildDistribution = useCallback(() => buildDistributionSingle(false), [buildDistributionSingle]);

  const handleRecalculateDistribution = useCallback(() => buildDistributionSingle(true), [buildDistributionSingle]);

  const handleBuildAllDistributions = useCallback(async () => {
    if (!ENABLE_DIST_BATCH || distPlotType !== "box") return;
    if (!lastAnalyzeOutDir) {
      setStatusLine("Нет папки run: сначала открой или запусти прогон.");
      return;
    }
    if (!snapshotId) {
      setStatusLine("Нет points_analysis.parquet в папке run — сначала «Анализ точек».");
      return;
    }
    const gen = ++distBatchReqGenRef.current;
    setDistBatchLoading(true);
    try {
      setStatusLine("Распределения (пакет, box): считаю метрики…");
      const batch = await invoke("build_cv_distribution_batch", {
        request: {
          runDir: lastAnalyzeOutDir,
          parquetFileName: "points_analysis.parquet",
          metrics: CV_DISTRIBUTION_METRIC_VALUES,
          maxPointsPerClass: distMaxPointsClamped,
        },
      });
      if (gen !== distBatchReqGenRef.current) return;
      const results = batch?.results || {};
      const updates = {};
      let okN = 0;
      let errN = 0;
      for (const metric of CV_DISTRIBUTION_METRIC_VALUES) {
        const r = results[metric];
        if (!r) continue;
        const k = buildDistCacheKey(runKey, snapshotId, metric, "box", distMaxPointsClamped);
        if (r.ok && r.data) {
          updates[k] = { status: "success", data: r.data };
          okN += 1;
        } else {
          const err =
            typeof r.error === "string" && r.error.length ? r.error : "ошибка метрики";
          updates[k] = { status: "error", error: err };
          errN += 1;
        }
      }
      setDistCache((prev) => {
        let next = { ...prev, ...updates };
        let ks = Object.keys(next);
        while (ks.length > DIST_CACHE_MAX) {
          const drop = ks[0];
          delete next[drop];
          ks = Object.keys(next);
        }
        return next;
      });
      setStatusLine(`Распределения (пакет, box): готово ${okN}, ошибок ${errN} • maxPts=${distMaxPointsClamped}`);
    } catch (e) {
      if (gen !== distBatchReqGenRef.current) return;
      const msg = String(e?.message ?? e);
      setStatusLine(`Распределения (пакет): ошибка • ${msg}`);
    } finally {
      if (gen === distBatchReqGenRef.current) setDistBatchLoading(false);
    }
  }, [
    lastAnalyzeOutDir,
    runKey,
    snapshotId,
    distMaxPointsClamped,
    distPlotType,
    setStatusLine,
  ]);

  const buildScatterSingle = useCallback(
    async (forceRecalculate) => {
      if (!lastAnalyzeOutDir) {
        setStatusLine("Нет папки run: сначала открой или запусти прогон.");
        return;
      }
      if (!snapshotId) {
        setStatusLine("Нет points_analysis.parquet в папке run — сначала «Анализ точек».");
        return;
      }
      if (!scatterXMetric || !scatterYMetric) {
        setStatusLine("Выбери X и Y метрики для scatter.");
        return;
      }
      const key = buildScatterCacheKey(
        runKey,
        snapshotId,
        scatterXMetric,
        scatterYMetric,
        scatterMaxPointsClamped
      );
      if (!forceRecalculate && scatterCacheRef.current[key]?.status === "success") {
        setStatusLine(
          `SCATTER ${String(scatterXMetric).toUpperCase()} vs ${String(scatterYMetric).toUpperCase()}: уже в кеше • maxPts=${scatterMaxPointsClamped}`
        );
        return;
      }
      const gen = ++scatterReqGenRef.current;
      setScatterLoading(true);
      try {
        setScatterCache((prev) => {
          const next = { ...prev };
          delete next[key];
          return next;
        });
        setStatusLine(
          `SCATTER ${String(scatterXMetric).toUpperCase()} vs ${String(scatterYMetric).toUpperCase()}: читаю Parquet…`
        );
        const result = await invoke("build_cv_scatter2d", {
          request: {
            runDir: lastAnalyzeOutDir,
            parquetFileName: "points_analysis.parquet",
            xMetric: scatterXMetric,
            yMetric: scatterYMetric,
            maxPointsPerClass: scatterMaxPointsClamped,
          },
        });
        if (gen !== scatterReqGenRef.current) return;
        setScatterCache((prev) => ({ ...prev, [key]: { status: "success", data: result } }));
        if (scatterViewKeyRef.current !== key) return;
        if (result?.plotAvailable === false) {
          setStatusLine(
            `SCATTER ${String(scatterXMetric).toUpperCase()} vs ${String(scatterYMetric).toUpperCase()}: n/a • ${String(result?.reasonMessage || result?.reasonCode || "not available")}`
          );
        } else {
          const laserN = Number(result?.laserNSampled ?? 0);
          const bgN = Number(result?.bgNSampled ?? 0);
          setStatusLine(
            `SCATTER ${String(scatterXMetric).toUpperCase()} vs ${String(scatterYMetric).toUpperCase()}: готово • laser=${laserN} • bg=${bgN}`
          );
        }
      } catch (e) {
        if (gen !== scatterReqGenRef.current) return;
        const msg = String(e?.message ?? e);
        setScatterCache((prev) => ({
          ...prev,
          [key]: { status: "error", error: msg },
        }));
        if (scatterViewKeyRef.current === key) {
          setStatusLine(
            `SCATTER ${String(scatterXMetric).toUpperCase()} vs ${String(scatterYMetric).toUpperCase()}: ошибка • ${msg}`
          );
        }
      } finally {
        if (gen === scatterReqGenRef.current) setScatterLoading(false);
      }
    },
    [
      lastAnalyzeOutDir,
      runKey,
      snapshotId,
      scatterMaxPointsClamped,
      scatterXMetric,
      scatterYMetric,
      setStatusLine,
    ]
  );

  const handleBuildScatter = useCallback(() => buildScatterSingle(false), [buildScatterSingle]);

  const handleRecalculateScatter = useCallback(() => buildScatterSingle(true), [buildScatterSingle]);

  const metricLabelFromHistogram = useCallback((value) => {
    const m = CV_HISTOGRAM_METRICS.find((x) => x.value === value);
    return m?.label ?? value;
  }, []);

  const handleComputeRocPr = useCallback(async () => {
    if (!lastAnalyzeOutDir) {
      setStatusLine("Нет папки run: сначала открой или запусти прогон.");
      return;
    }
    if (!snapshotId) {
      setStatusLine("Нет points_analysis.parquet в папке run — сначала «Анализ точек».");
      return;
    }
    setRocPrLoading(true);
    try {
      const r = await invoke("build_cv_metrics_roc_pr", {
        request: {
          runDir: lastAnalyzeOutDir,
          parquetFileName: "points_analysis.parquet",
        },
      });
      setRocPrResult(r);
      const vis = {};
      const rows = Array.isArray(r?.metrics) ? r.metrics : [];
      for (const row of rows) {
        if (row?.ok && Array.isArray(row.precision) && row.precision.length > 0) {
          vis[row.metric] = true;
        }
      }
      setPrSeriesVisible(vis);
      setStatusLine(`ROC / PR: готово • строк: ${rows.length}`);
    } catch (e) {
      setRocPrResult(null);
      setPrSeriesVisible({});
      setStatusLine(`ROC / PR: ошибка • ${String(e?.message ?? e)}`);
    } finally {
      setRocPrLoading(false);
    }
  }, [lastAnalyzeOutDir, snapshotId, setStatusLine]);

  const handleBuildDecisionTree = useCallback(async () => {
    if (!lastAnalyzeOutDir) {
      setStatusLine("Нет папки run: сначала открой или запусти прогон.");
      return;
    }
    if (!snapshotId) {
      setStatusLine("Нет points_analysis.parquet в папке run — сначала «Анализ точек».");
      return;
    }
    const metrics = CV_SCATTER_PIXEL_METRICS.filter((m) => dtreeMetricSelected[m.value]).map((m) => m.value);
    if (metrics.length < 2) {
      setStatusLine("Дерево решений: выбери минимум 2 метрики.");
      return;
    }
    setDtreeLoading(true);
    try {
      const r = await invoke("build_cv_decision_tree", {
        request: {
          runDir: lastAnalyzeOutDir,
          parquetFileName: "points_analysis.parquet",
          seed: 42,
          metrics,
          maxDepth: dtreeMaxDepth,
          minSamplesLeaf: dtreeMinLeaf,
          classWeight: dtreeBalanced ? "balanced" : "none",
          ruleSelectionMode: dtreeRuleMode,
        },
      });
      setDtreeResult(r);
      const acc = r?.accuracy != null && Number.isFinite(Number(r.accuracy)) ? Number(r.accuracy).toFixed(4) : "—";
      setStatusLine(`Дерево решений: готово • accuracy (test) ${acc}`);
    } catch (e) {
      setDtreeResult(null);
      setStatusLine(`Дерево решений: ошибка • ${String(e?.message ?? e)}`);
    } finally {
      setDtreeLoading(false);
    }
  }, [
    lastAnalyzeOutDir,
    snapshotId,
    dtreeMetricSelected,
    dtreeMaxDepth,
    dtreeMinLeaf,
    dtreeBalanced,
    dtreeRuleMode,
    setStatusLine,
  ]);

  const handleEvaluateRule = useCallback(async () => {
    if (!lastAnalyzeOutDir) {
      setStatusLine("Нет папки run: сначала открой или запусти прогон.");
      return;
    }
    if (!snapshotId) {
      setStatusLine("Нет points_analysis.parquet в папке run — сначала «Анализ точек».");
      return;
    }
    const text = (ruleEvalText || "").trim();
    if (!text) {
      setStatusLine("Введите правило для оценки.");
      return;
    }
    setRuleEvalLoading(true);
    try {
      const r = await invoke("evaluate_cv_parquet_rule", {
        request: {
          runDir: lastAnalyzeOutDir,
          parquetFileName: "points_analysis.parquet",
          seed: 42,
          ruleText: text,
          evalSplit: ruleEvalSplit,
        },
      });
      setRuleEvalResult(r);
      const p = r?.precision != null && Number.isFinite(Number(r.precision)) ? Number(r.precision).toFixed(4) : "—";
      const rec = r?.recall != null && Number.isFinite(Number(r.recall)) ? Number(r.recall).toFixed(4) : "—";
      setStatusLine(`Правило: готово • P=${p} R=${rec} (${ruleEvalSplit === "test" ? "test 20%" : "полная выборка"})`);
    } catch (e) {
      setRuleEvalResult(null);
      setStatusLine(`Правило: ошибка • ${String(e?.message ?? e)}`);
    } finally {
      setRuleEvalLoading(false);
    }
  }, [lastAnalyzeOutDir, snapshotId, ruleEvalText, ruleEvalSplit, setStatusLine]);

  const rocPrEchartsOption = useMemo(() => {
    if (!rocPrResult?.metrics?.length) return null;
    const series = [];
    let colorIdx = 0;
    for (const row of rocPrResult.metrics) {
      if (!row?.ok || !Array.isArray(row.recall) || !Array.isArray(row.precision)) continue;
      if (prSeriesVisible[row.metric] === false) continue;
      const r = row.recall;
      const p = row.precision;
      if (r.length !== p.length || r.length === 0) continue;
      const data = r.map((rv, i) => [Number(rv), Number(p[i])]);
      series.push({
        name: metricLabelFromHistogram(row.metric),
        type: "line",
        smooth: false,
        showSymbol: false,
        data,
        lineStyle: { width: 1.5 },
        itemStyle: { color: PR_ECHARTS_COLORS[colorIdx % PR_ECHARTS_COLORS.length] },
      });
      colorIdx += 1;
    }
    if (series.length === 0) return null;
    return {
      grid: { left: 56, right: 24, top: 32, bottom: 72 },
      tooltip: { trigger: "axis" },
      legend: { show: false },
      xAxis: {
        type: "value",
        name: "Recall",
        min: 0,
        max: 1,
        nameLocation: "middle",
        nameGap: 28,
      },
      yAxis: {
        type: "value",
        name: "Precision",
        min: 0,
        max: 1,
        nameLocation: "middle",
      },
      series,
    };
  }, [rocPrResult, prSeriesVisible, metricLabelFromHistogram]);

  useEffect(() => {
    if (Boolean(histResult?.singleSeries)) {
      setHistShowBg(false);
    }
  }, [histResult]);

  useEffect(() => {
    if (!CV_SCATTER_PIXEL_METRIC_VALUES.includes(scatterXMetric)) {
      setScatterXMetric(CV_SCATTER_PIXEL_METRIC_VALUES[0] ?? "exg");
    }
  }, [scatterXMetric]);

  useEffect(() => {
    if (!CV_SCATTER_PIXEL_METRIC_VALUES.includes(scatterYMetric)) {
      const first = CV_SCATTER_PIXEL_METRIC_VALUES[0] ?? "exg";
      const second = CV_SCATTER_PIXEL_METRIC_VALUES[1] ?? first;
      setScatterYMetric(scatterXMetric === first ? second : first);
    }
  }, [scatterYMetric, scatterXMetric]);

  const histChartData = useMemo(() => {
    if (!histResult) return [];
    const edges = Array.isArray(histResult?.edges) ? histResult.edges : [];
    const laserCounts = Array.isArray(histResult?.laserCounts) ? histResult.laserCounts : [];
    const bgCounts = Array.isArray(histResult?.bgCounts) ? histResult.bgCounts : [];
    const n = Math.min(edges.length - 1, laserCounts.length, bgCounts.length);
    if (n <= 0) return [];
    const out = [];
    for (let i = 0; i < n; i++) {
      const x0 = Number(edges[i]);
      const x1 = Number(edges[i + 1]);
      const laser = Number(laserCounts[i] ?? 0);
      const bg = Number(bgCounts[i] ?? 0);
      const laserN = Math.max(1, Number(histResult?.laserN ?? 0));
      const bgN = Math.max(1, Number(histResult?.bgN ?? 0));
      out.push({
        i,
        x0,
        x1,
        xCenter: Number.isFinite(x0) && Number.isFinite(x1) ? 0.5 * (x0 + x1) : i,
        label: Number.isFinite(x0) && Number.isFinite(x1) ? `${x0.toFixed(2)}..${x1.toFixed(2)}` : `bin ${i}`,
        laser,
        bg,
        laserNorm: laser / laserN,
        bgNorm: bg / bgN,
      });
    }
    return out;
  }, [histResult]);

  const histSeriesKeyLaser = histNormalize ? "laserNorm" : "laser";
  const histSeriesKeyBg = histNormalize ? "bgNorm" : "bg";
  const histSingleSeries = Boolean(histResult?.singleSeries);

  const distSingleSeries = Boolean(distResult?.singleSeries);
  const distSupportedPlotTypes = Array.isArray(distResult?.supportedPlotTypes) ? distResult.supportedPlotTypes : ["box", "violin"];

  useEffect(() => {
    if (!distSupportedPlotTypes.includes(distPlotType)) {
      setDistPlotType(distSupportedPlotTypes[0] || "box");
    }
  }, [distPlotType, distSupportedPlotTypes]);

  useEffect(() => {
    if (distSingleSeries) {
      setDistShowBg(false);
    }
  }, [distSingleSeries]);

  useEffect(() => {
    if (distPlotType === "violin" && distMaxPoints === 120000) {
      setDistMaxPoints(100000);
    } else if (distPlotType === "box" && distMaxPoints === 100000) {
      setDistMaxPoints(120000);
    }
  }, [distMaxPoints, distPlotType]);

  const distPlotData = useMemo(() => {
    if (!distResult?.plotAvailable) return [];
    const out = [];
    if (distShowLaser) {
      const y = Array.isArray(distResult?.laserValues) ? distResult.laserValues : [];
      out.push({
        type: distPlotType === "violin" ? "violin" : "box",
        name: "Лазер",
        y,
        boxpoints: false,
        points: false,
        meanline: { visible: true },
        box: { visible: true },
        marker: { color: "rgba(239,68,68,0.75)" },
        line: { color: "rgba(239,68,68,0.95)" },
      });
    }
    if (distShowBg && !distSingleSeries) {
      const y = Array.isArray(distResult?.bgValues) ? distResult.bgValues : [];
      out.push({
        type: distPlotType === "violin" ? "violin" : "box",
        name: "Фон",
        y,
        boxpoints: false,
        points: false,
        meanline: { visible: true },
        box: { visible: true },
        marker: { color: "rgba(37,99,235,0.75)" },
        line: { color: "rgba(37,99,235,0.95)" },
      });
    }
    return out;
  }, [distPlotType, distResult, distShowBg, distShowLaser, distSingleSeries]);

  const scatterOption = useMemo(() => {
    if (!scatterResult?.plotAvailable) return null;
    const laserRaw = Array.isArray(scatterResult?.laserPoints) ? scatterResult.laserPoints : [];
    const bgRaw = Array.isArray(scatterResult?.bgPoints) ? scatterResult.bgPoints : [];
    const laserPoints = scatterShowLaser ? laserRaw : [];
    const bgPoints = scatterShowBg ? bgRaw : [];
    return {
      animation: false,
      backgroundColor: "#f8fbff",
      legend: {
        top: 4,
        data: ["Лазер", "Фон"],
      },
      grid: {
        left: 52,
        right: 20,
        top: 36,
        bottom: 42,
      },
      xAxis: {
        type: "value",
        name: String(scatterResult?.xMetric || scatterXMetric).toUpperCase(),
        nameLocation: "middle",
        nameGap: 30,
      },
      yAxis: {
        type: "value",
        name: String(scatterResult?.yMetric || scatterYMetric).toUpperCase(),
        nameLocation: "middle",
        nameGap: 38,
      },
      tooltip: {
        show: false,
      },
      series: [
        {
          name: "Фон",
          type: "scatter",
          data: bgPoints,
          symbolSize: 3,
          large: true,
          largeThreshold: 2000,
          progressive: 8000,
          progressiveThreshold: 3000,
          itemStyle: { color: "rgba(37,99,235,0.38)" },
          emphasis: { disabled: true },
        },
        {
          name: "Лазер",
          type: "scatter",
          data: laserPoints,
          symbolSize: 3,
          large: true,
          largeThreshold: 2000,
          progressive: 8000,
          progressiveThreshold: 3000,
          itemStyle: { color: "rgba(239,68,68,0.50)" },
          emphasis: { disabled: true },
        },
      ],
    };
  }, [scatterResult, scatterShowLaser, scatterShowBg, scatterXMetric, scatterYMetric]);

  const handleOpenRun = useCallback(async () => {
    const rid = (runPickerId || "").trim();
    if (!rid) {
      setStatusLine("Выбери прогон из списка.");
      return;
    }
    setCvAnalysisStatus("loading");
    setCvAnalysisError(null);
    try {
      const result = await invoke("load_cv_run_frames", { runId: rid });
      const loadedFrames = Array.isArray(result?.frames) ? result.frames : [];
      const savedAnnotations = result?.savedAnnotations ?? null;
      const outDir = typeof result?.outDir === "string" ? result.outDir : "";
      const runId = typeof result?.runId === "string" ? result.runId : rid;
      const videoPaths = [
        ...new Set(
          loadedFrames
            .map((f) => f?.videoFile)
            .filter((v) => typeof v === "string" && v.length)
        ),
      ];
      patchCvSession({
        data: {
          frames: loadedFrames,
          runId,
          outDir,
          lastAnalyzeVideoPaths: videoPaths,
          cvAnalysisStatus: "ready",
          cvAnalysisError: null,
        },
        ui: {
          statusLine: loadedFrames.length
            ? `Открыт прогон ${runId} • кадров: ${loadedFrames.length}`
            : `Открыт прогон ${runId}, но кадры не найдены`,
        },
      });
      setActiveRunId(runId);
      setPreviewSrc("");
      setActiveFrameIdx(0);
      setPreviewMode("raw");
      dispatchPreviewTransform({ type: "reset" });
      imageCacheRef.current = new Map();
      setThumbVersion((v) => v + 1);
      resetTransientViewerState();

      const restoredPolylines = {};
      let nextSavedRoiHint = null;
      const metaRoi = savedAnnotations?.meta?.roi;
      if (metaRoi && typeof metaRoi === "object") {
        const cw = Number(metaRoi.centerWidthPercent);
        const ys = Number(metaRoi.yStartPercent);
        const ye = Number(metaRoi.yEndPercent);
        if (Number.isFinite(cw) && Number.isFinite(ys) && Number.isFinite(ye)) {
          nextSavedRoiHint = { centerWidthPercent: cw, yStartPercent: ys, yEndPercent: ye };
        }
      }
      if (
        savedAnnotations &&
        typeof savedAnnotations === "object" &&
        Array.isArray(savedAnnotations.frames) &&
        Array.isArray(savedAnnotations.polygons)
      ) {
        const frameKeyById = new Map();
        for (const f of savedAnnotations.frames) {
          if (!f || typeof f !== "object") continue;
          const id = Number(f.id);
          const rawFrameKey = typeof f.frameKey === "string" ? f.frameKey : "";
          const frameKey = toRunScopedFrameKey(rawFrameKey, runId);
          if (Number.isFinite(id) && frameKey) {
            frameKeyById.set(id, frameKey);
          }
        }
        for (const p of savedAnnotations.polygons) {
          if (!p || typeof p !== "object") continue;
          const frameId = Number(p.frameId);
          const frameKey = frameKeyById.get(frameId);
          if (!frameKey) continue;
          const pointsRaw = Array.isArray(p.points) ? p.points : [];
          const points = pointsRaw
            .map((pt) => {
              if (!Array.isArray(pt) || pt.length < 2) return null;
              const x = Number(pt[0]);
              const y = Number(pt[1]);
              if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
              return { x, y };
            })
            .filter(Boolean);
          if (!points.length) continue;
          restoredPolylines[frameKey] = { points, isComplete: !!p.isComplete };
        }
      }
      setSavedRoiHint(nextSavedRoiHint);
      setManualPolylines(restoredPolylines);
    } catch (e) {
      const msg = String(e?.message ?? e);
      setCvAnalysisStatus("error");
      setCvAnalysisError(msg);
      setStatusLine(`Ошибка открытия прогона: ${msg}`);
    }
  }, [
    patchCvSession,
    resetTransientViewerState,
    runPickerId,
    setActiveFrameIdx,
    setActiveRunId,
    setCvAnalysisError,
    setCvAnalysisStatus,
    setManualPolylines,
    setSavedRoiHint,
    setStatusLine,
    toRunScopedFrameKey,
  ]);

  /** После правки manifest: перезагрузка кадров и выбор индекса по eventId либо fallback. */
  const reloadRunPreserveSelection = useCallback(
    async (preferredEventId, fallbackFrameIdx) => {
      const rid = (lastAnalyzeRunId || "").trim();
      if (!rid) {
        setStatusLine("Нет открытого прогона для перезагрузки.");
        return;
      }
      setCvAnalysisStatus("loading");
      setCvAnalysisError(null);
      try {
        const result = await invoke("load_cv_run_frames", { runId: rid });
        const loadedFrames = Array.isArray(result?.frames) ? result.frames : [];
        const outDir = typeof result?.outDir === "string" ? result.outDir : "";
        const runId = typeof result?.runId === "string" ? result.runId : rid;
        const videoPaths = [
          ...new Set(
            loadedFrames.map((f) => f?.videoFile).filter((v) => typeof v === "string" && v.length)
          ),
        ];
        patchCvSession({
          data: {
            frames: loadedFrames,
            runId,
            outDir,
            lastAnalyzeVideoPaths: videoPaths,
            cvAnalysisStatus: "ready",
            cvAnalysisError: null,
          },
          catalog: {
            manualCenters: {},
            manualPolylines: {},
          },
          ui: {
            statusLine: loadedFrames.length
              ? `Прогон ${runId} • кадров: ${loadedFrames.length}`
              : `Прогон ${runId}, кадры не найдены`,
          },
        });
        let nextIdx = 0;
        if (preferredEventId) {
          const i = loadedFrames.findIndex((f) => f?.eventId === preferredEventId);
          if (i >= 0) nextIdx = i;
          else if (Number.isFinite(fallbackFrameIdx)) {
            const fb = Math.floor(fallbackFrameIdx);
            nextIdx = Math.min(Math.max(0, fb), Math.max(0, loadedFrames.length - 1));
          }
        } else if (Number.isFinite(fallbackFrameIdx)) {
          const fb = Math.floor(fallbackFrameIdx);
          nextIdx = Math.min(Math.max(0, fb), Math.max(0, loadedFrames.length - 1));
        }
        setActiveFrameIdx(nextIdx);
        setPreviewSrc("");
        imageCacheRef.current = new Map();
        setThumbVersion((v) => v + 1);
        resetTransientViewerState();
      } catch (e) {
        const msg = String(e?.message ?? e);
        setCvAnalysisStatus("error");
        setCvAnalysisError(msg);
        setStatusLine(`Ошибка перезагрузки прогона: ${msg}`);
      }
    },
    [
      lastAnalyzeRunId,
      patchCvSession,
      setActiveFrameIdx,
      setCvAnalysisError,
      setCvAnalysisStatus,
      setStatusLine,
    ]
  );

  const handleApplyManualCenterToManifest = useCallback(async () => {
    const rid = (lastAnalyzeRunId || "").trim();
    if (!rid || !activeEventId || !manualCenter || !Number.isFinite(Number(manualCenter.y))) {
      setStatusLine("Нужны прогон, событие и manual center (Y).");
      return;
    }
    const y = Number(manualCenter.y);
    const idxBefore = activeFrameIdx;
    try {
      await invoke("patch_cv_manifest_event_center_y", {
        runId: rid,
        eventId: activeEventId,
        manualYpx: y,
      });
      await reloadRunPreserveSelection(activeEventId, idxBefore);
      setStatusLine("Манифест: Y перезаписан (weightedExg, maskMedian, lineCenter).");
    } catch (e) {
      setStatusLine(`Ошибка: ${String(e?.message ?? e)}`);
    }
  }, [
    activeEventId,
    activeFrameIdx,
    lastAnalyzeRunId,
    manualCenter,
    reloadRunPreserveSelection,
    setStatusLine,
  ]);

  const handlePatchEventStatus = useCallback(
    async (status) => {
      const rid = (lastAnalyzeRunId || "").trim();
      if (!rid || !activeEventId) {
        setStatusLine("Нужны прогон и событие.");
        return;
      }
      const idxBefore = activeFrameIdx;
      try {
        await invoke("patch_cv_manifest_event_status", {
          runId: rid,
          eventId: activeEventId,
          status,
        });
        await reloadRunPreserveSelection(activeEventId, idxBefore);
        setStatusLine(`Статус события: ${status}.`);
      } catch (e) {
        setStatusLine(`Ошибка: ${String(e?.message ?? e)}`);
      }
    },
    [activeEventId, activeFrameIdx, lastAnalyzeRunId, reloadRunPreserveSelection, setStatusLine]
  );

  const handleDeleteManifestEvent = useCallback(async () => {
    const rid = (lastAnalyzeRunId || "").trim();
    if (!rid || !activeEventId) {
      setStatusLine("Нужны прогон и событие.");
      return;
    }
    const idxBefore = activeFrameIdx;
    try {
      await invoke("delete_cv_manifest_event", { runId: rid, eventId: activeEventId });
      await reloadRunPreserveSelection(null, idxBefore);
      setStatusLine("Событие удалено из манифеста.");
    } catch (e) {
      setStatusLine(`Ошибка: ${String(e?.message ?? e)}`);
    }
  }, [activeEventId, activeFrameIdx, lastAnalyzeRunId, reloadRunPreserveSelection, setStatusLine]);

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

  useEffect(() => {
    const handler = (e) => {
      const tag = e.target?.tagName;
      const mod = e.ctrlKey || e.metaKey;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;

      if (mod && e.code === "KeyC") {
        if (!activeFrameKey) return;
        const poly = (cv.catalog?.manualPolylines || {})[activeFrameKey];
        if (poly && Array.isArray(poly.points) && poly.points.length > 0) {
          polylineClipboardRef.current = JSON.parse(JSON.stringify(poly));
          setStatusLine(`Скопировано ${poly.points?.length ?? 0} точек в буфер`);
        }
        return;
      }

      if (mod && e.code === "KeyV") {
        if (!activeFrameKey || !polylineClipboardRef.current) return;
        const clip = polylineClipboardRef.current;
        if (!Array.isArray(clip.points) || !clip.points.length) return;
        e.preventDefault();
        pushPolylineUndoSnapshot(activeFrameKey);
        const prevAll = cv.catalog?.manualPolylines || {};
        setManualPolylines({ ...prevAll, [activeFrameKey]: JSON.parse(JSON.stringify(clip)) });
        setStatusLine(`Вставлено ${clip.points?.length ?? 0} точек из буфера`);
        autoSaveDirtyRef.current = true;
        return;
      }

      if (mod && !e.shiftKey && e.code === "KeyZ") {
        if (!activeFrameKey) return;
        const h = polylineHistoryRef.current[activeFrameKey];
        if (!h || !h.undo.length) return;
        e.preventDefault();
        const prevAll = cv.catalog?.manualPolylines || {};
        const cur = prevAll[activeFrameKey] || null;
        h.redo.push(cur ? JSON.parse(JSON.stringify(cur)) : null);
        const restored = h.undo.pop();
        setManualPolylines({ ...prevAll, [activeFrameKey]: restored });
        autoSaveDirtyRef.current = true;
        return;
      }

      if (mod && e.shiftKey && e.code === "KeyZ") {
        if (!activeFrameKey) return;
        const h = polylineHistoryRef.current[activeFrameKey];
        if (!h || !h.redo.length) return;
        e.preventDefault();
        const prevAll = cv.catalog?.manualPolylines || {};
        const cur = prevAll[activeFrameKey] || null;
        h.undo.push(cur ? JSON.parse(JSON.stringify(cur)) : null);
        const restored = h.redo.pop();
        setManualPolylines({ ...prevAll, [activeFrameKey]: restored });
        autoSaveDirtyRef.current = true;
        return;
      }
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [activeFrameKey, cv.catalog?.manualPolylines, pushPolylineUndoSnapshot, setManualPolylines, setStatusLine]);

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
      if (e.ctrlKey) {
        if (cvPointerMode === "analysis") {
          if (e.button !== 0) return;
          const coords = getImageCoordsFromPointer(e);
          if (!coords || !activeEventId) return;
          e.preventDefault();
          const prevMc = cv.catalog?.manualCenters || {};
          setManualCenters({
            ...prevMc,
            [activeEventId]: { x: coords.x, y: coords.y },
          });
          return;
        }
        const coords = getImageCoordsFromPointer(e);
        if (!coords) return;
        e.preventDefault();
        const prevAll = cv.catalog?.manualPolylines || {};
        const prevForFrame = prevAll?.[activeFrameKey];
        const prevPoints = Array.isArray(prevForFrame?.points) ? prevForFrame.points : [];
        const scalePx = Math.max(1e-6, (previewFit.baseScale || 1) * (previewTransform.zoom || 1));
        const hitRadiusImgPx = Math.max(3, Math.min(20, 10 / scalePx));
        const hitIndex = prevPoints.findIndex((p) => {
          const dx = Number(p?.x) - coords.x;
          const dy = Number(p?.y) - coords.y;
          return Number.isFinite(dx) && Number.isFinite(dy) && dx * dx + dy * dy <= hitRadiusImgPx * hitRadiusImgPx;
        });
        if (e.button === 2) {
          if (hitIndex >= 0) {
            pushPolylineUndoSnapshot(activeFrameKey);
            const nextPoints = prevPoints.filter((_, i) => i !== hitIndex);
            setManualPolylines({
              ...prevAll,
              [activeFrameKey]: {
                points: nextPoints,
                isComplete: nextPoints.length >= 2 ? !!prevForFrame?.isComplete : false,
              },
            });
            autoSaveDirtyRef.current = true;
            setManualActivePointIdx((curr) => {
              if (!Number.isInteger(curr)) return null;
              if (curr === hitIndex) return null;
              if (curr > hitIndex) return curr - 1;
              return curr;
            });
          }
          return;
        }
        if (e.button !== 0) return;
        if (hitIndex >= 0) {
          pushPolylineUndoSnapshot(activeFrameKey);
          const el = previewFrameRef.current;
          el?.setPointerCapture?.(e.pointerId);
          pointDragRef.current = { pointerId: e.pointerId, pointIndex: hitIndex };
          setManualActivePointIdx(hitIndex);
          return;
        }
        pushPolylineUndoSnapshot(activeFrameKey);
        setManualPolylines({
          ...prevAll,
          [activeFrameKey]: {
            points: [...prevPoints, { x: coords.x, y: coords.y }],
            isComplete: false,
          },
        });
        autoSaveDirtyRef.current = true;
        setManualActivePointIdx(prevPoints.length);
        return;
      }

      if (e.button !== 0) return;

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
    [
      activeEventId,
      activeFrameKey,
      cv.catalog?.manualCenters,
      cv.catalog?.manualPolylines,
      cvPointerMode,
      getImageCoordsFromPointer,
      previewFit.baseScale,
      pushPolylineUndoSnapshot,
      previewSrc,
      previewTransform.pan.x,
      previewTransform.pan.y,
      previewTransform.zoom,
      setManualActivePointIdx,
      setManualCenters,
      setManualPolylines,
    ]
  );

  const handleCompleteManualPolyline = useCallback(() => {
    if (!activeFrameKey) return;
    pushPolylineUndoSnapshot(activeFrameKey);
    const prevAll = cv.catalog?.manualPolylines || {};
    const prevForFrame = prevAll?.[activeFrameKey];
    const prevPoints = Array.isArray(prevForFrame?.points) ? prevForFrame.points : [];
    if (prevPoints.length < 2) return;
    setManualPolylines({
      ...prevAll,
      [activeFrameKey]: {
        points: prevPoints,
        isComplete: true,
      },
    });
    autoSaveDirtyRef.current = true;
  }, [activeFrameKey, cv.catalog?.manualPolylines, pushPolylineUndoSnapshot, setManualPolylines]);

  const handlePreviewPointerMove = useCallback(
    (e) => {
      const dragSession = pointDragRef.current;
      if (dragSession && dragSession.pointerId === e.pointerId && previewSrc) {
        const coords = getImageCoordsFromPointer(e);
        if (coords) {
          e.preventDefault();
          const prevAll = cv.catalog?.manualPolylines || {};
          const prevForFrame = prevAll?.[activeFrameKey];
          const prevPoints = Array.isArray(prevForFrame?.points) ? prevForFrame.points : [];
          if (dragSession.pointIndex >= 0 && dragSession.pointIndex < prevPoints.length) {
            const nextPoints = prevPoints.map((p, i) =>
              i === dragSession.pointIndex ? { x: coords.x, y: coords.y } : p
            );
            setManualPolylines({
              ...prevAll,
              [activeFrameKey]: {
                points: nextPoints,
                isComplete: !!prevForFrame?.isComplete,
              },
            });
            setManualActivePointIdx(dragSession.pointIndex);
            setCtrlHover(coords);
            autoSaveDirtyRef.current = true;
          }
        }
        return;
      }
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
    [activeFrameKey, ctrlHover, cv.catalog?.manualPolylines, getImageCoordsFromPointer, previewSrc, setManualActivePointIdx, setManualPolylines]
  );

  const endPreviewPan = useCallback((e) => {
    const dragSession = pointDragRef.current;
    if (dragSession && dragSession.pointerId === e.pointerId) {
      pointDragRef.current = null;
      return;
    }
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
          <label className="cvField" style={{ minWidth: 220 }}>
            <span>Прогон</span>
            <select
              value={runPickerId}
              onChange={(e) => {
                setRunPickerId(e.target.value);
                setActiveRunId(e.target.value || null);
              }}
                disabled={runRowsStatus === "loading" || analyzeBusy}
            >
              <option value="">— выбрать прогон —</option>
              {runRows.map((r) => (
                <option key={r.runId} value={r.runId}>
                  {`${r.runId} • frames:${Number(r.framesCount ?? 0)}${r.hasManifest ? "" : " • no-manifest"}`}
                </option>
              ))}
            </select>
          </label>
          <button
            type="button"
            className="actionBtn actionBtn--ghost"
            onClick={refreshRuns}
            disabled={analyzeBusy || runRowsStatus === "loading"}
            title="Обновить список прошлых прогонов"
          >
            {runRowsStatus === "loading" ? "Прогоны…" : "Прогоны"}
          </button>
          <button
            type="button"
            className="actionBtn actionBtn--ghost"
            onClick={handleOpenRun}
            disabled={analyzeBusy || !runPickerId}
            title="Открыть выбранный прогон в текущем вьювере"
          >
            Открыть прогон
          </button>
          <button
            type="button"
            className={
              analyzeRunBusy ? "actionBtn actionBtn--ghost actionBtn--cvBusy" : "actionBtn actionBtn--ghost"
            }
            onClick={handleAnalyze}
            disabled={analyzeBusy || busy || selectedCount === 0}
            title={selectedCount === 0 ? "Сначала выдели видео слева" : "Запустить анализ выделенных видео"}
          >
            {analyzeRunBusy ? "Анализ…" : "Анализ"}
          </button>
          <button
            type="button"
            className={
              tunerRunBusy ? "actionBtn actionBtn--ghost actionBtn--cvBusy" : "actionBtn actionBtn--ghost"
            }
            onClick={handleTuner}
            disabled={analyzeBusy || busy || selectedCount === 0}
            title={selectedCount === 0 ? "Сначала выдели видео слева" : "Разложить выбранные видео на кадры"}
          >
            {tunerRunBusy ? "Тюнер…" : "Тюнер"}
          </button>
          <button
            type="button"
            className="actionBtn actionBtn--ghost"
            onClick={handleSavePointsJson}
            disabled={analyzeBusy || busy || !lastAnalyzeOutDir || manualPolygonsCount === 0}
            title={manualPolygonsCount === 0 ? "Нет размеченных точек для экспорта" : "Сохранить точки в JSON в папку текущего run"}
          >
            Сохранить точки (.json)
          </button>
          <button
            type="button"
            className="actionBtn actionBtn--ghost"
            onClick={handlePointsAnalysis}
            disabled={analyzeBusy || busy || !lastAnalyzeOutDir}
            title="Собрать базовый Parquet из analysis_manifest.json текущего run"
          >
            Анализ точек
          </button>
          {frames.length > 0 && (
            <span className="cvAnnotationProgress" title="Размечено кадров">
              {annotationProgress.done}/{annotationProgress.total}
            </span>
          )}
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
                <span>FRAME_STRIDE (каждый N-й кадр)</span>
                <input
                  type="number"
                  min={1}
                  max={300}
                  step={1}
                  value={analyzeSettings.frameStride ?? 1}
                  onChange={(e) =>
                    setCvAnalyzeSettings((p) => ({ ...p, frameStride: Math.max(1, Number(e.target.value) || 1) }))
                  }
                />
              </label>
              <div className="cvLaserRulesRow" style={{ gridColumn: "1 / -1" }}>
                <div className="cvLaserRulesRow__fields cvField">
                  <span style={{ display: "block", marginBottom: 6, fontWeight: 600 }}>Основное правило маски</span>
                  <textarea
                    value={analyzeSettings.laserPixelRule ?? ""}
                    onChange={(e) =>
                      setCvAnalyzeSettings((p) => ({ ...p, laserPixelRule: e.target.value }))
                    }
                    placeholder=""
                    rows={4}
                    style={{
                      width: "100%",
                      boxSizing: "border-box",
                      fontSize: 13,
                      fontFamily: "inherit",
                    }}
                  />
                  <span style={{ display: "block", marginTop: 12, marginBottom: 6, fontWeight: 600 }}>
                    Запасное правило (если основное пустое или не применилось)
                  </span>
                  <textarea
                    value={analyzeSettings.laserFallbackRule ?? ""}
                    onChange={(e) =>
                      setCvAnalyzeSettings((p) => ({ ...p, laserFallbackRule: e.target.value }))
                    }
                    placeholder=""
                    rows={4}
                    style={{
                      width: "100%",
                      boxSizing: "border-box",
                      fontSize: 13,
                      fontFamily: "inherit",
                    }}
                  />
                </div>
                <aside
                  className="cvLaserRulesRow__help"
                  style={{
                    fontSize: 12,
                    lineHeight: 1.45,
                    color: "var(--cv-muted, #64748b)",
                    borderLeft: "1px solid var(--cv-border, rgba(148,163,184,0.35))",
                    overflowY: "auto",
                  }}
                >
                  <div style={{ fontWeight: 600, color: "inherit", marginBottom: 8 }}>Справка по правилам</div>
                  <p style={{ margin: "0 0 8px" }}>
                    Сначала пробуется основное правило, затем запасное. Если оба не сработали — аварийная маска{" "}
                    <code style={{ fontSize: 11 }}>(minG + порог ExG | ядро)</code> по числам minG и exgThreshold ниже.
                  </p>
                  <div style={{ fontWeight: 600, marginBottom: 4 }}>Метрики (Parquet)</div>
                  <p style={{ margin: "0 0 8px", fontFamily: "ui-monospace, monospace", fontSize: 11 }}>
                    exg, g, gmaxrb, local_contrast_g, local_contrast_exg, hue, g_norm, lab_a, intensity, grad_mag
                  </p>
                  <div style={{ fontWeight: 600, marginBottom: 4 }}>Только анализ ROI (видео)</div>
                  <p style={{ margin: "0 0 8px", fontFamily: "ui-monospace, monospace", fontSize: 11 }}>r, b</p>
                  <div style={{ fontWeight: 600, marginBottom: 4 }}>Человеческий ввод</div>
                  <p style={{ margin: "0 0 8px" }}>
                    Префикс <code>IF</code>, связки <code>AND</code> / <code>OR</code>, символы ≤ ≥. Подстановки: LAB a*, HSV Hue, ExG, G (raw), Intensity, … — как в дереве решений.
                  </p>
                  <div style={{ fontWeight: 600, marginBottom: 4 }}>Синтаксис</div>
                  <p style={{ margin: "0 0 8px" }}>
                    Скобки, сравнения <code>&lt;= &gt;= &lt; &gt; == !=</code>, логика <code>&amp;</code> (И), <code>|</code>{" "}
                    (ИЛИ). Число справа: <code>(exg &gt;= 60)</code>. Две метрики: <code>(g &gt;= r)</code>,{" "}
                    <code>(g &gt;= b)</code>.
                  </p>
                </aside>
              </div>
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
              <span className="cvPointerModeSep" aria-hidden="true" />
              <button
                type="button"
                className={cvPointerMode === "analysis" ? "miniModeBtn miniModeBtn--active" : "miniModeBtn"}
                onClick={() => setCvPointerMode("analysis")}
                disabled={frames.length === 0}
                title="Ctrl+ЛКМ: черновик manual center (по eventId)"
              >
                Центр
              </button>
              <button
                type="button"
                className={cvPointerMode === "tuner" ? "miniModeBtn miniModeBtn--active" : "miniModeBtn"}
                onClick={() => setCvPointerMode("tuner")}
                disabled={frames.length === 0}
                title="Ctrl+ЛКМ: полигон тюнера"
              >
                Тюнер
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
            <div className="cvPreviewCol">
            <div
              className="cvPreviewFrame"
              aria-label="Окно предпросмотра"
              ref={previewFrameRef}
              onWheel={handlePreviewWheel}
              onPointerDown={handlePreviewPointerDown}
              onPointerMove={handlePreviewPointerMove}
              onPointerUp={endPreviewPan}
              onPointerCancel={endPreviewPan}
              onContextMenu={(e) => {
                if (e.ctrlKey) e.preventDefault();
              }}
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
                  {Number.isFinite(activeFrame?.videoTimeS) &&
                    (previewMode === "overlay" ||
                      previewMode === "mask" ||
                      (previewMode === "raw" && !activeFrame?.rawFramePath)) && (
                      <div className="cvVideoTimeBadge" title="Время в хронологии исходного видео">
                        t = {Number(activeFrame.videoTimeS).toFixed(3)} s
                      </div>
                    )}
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
                  {previewSrc && (overlaySvg || arucoOverlaySvg || annotationSvg) && (
                    <div
                      className="cvPreviewSvgWrap"
                      style={{
                        transform: `matrix(${previewFit.baseScale * previewTransform.zoom}, 0, 0, ${previewFit.baseScale * previewTransform.zoom}, ${previewFit.baseX + previewTransform.pan.x}, ${previewFit.baseY + previewTransform.pan.y})`,
                      }}
                    >
                      {annotationSvg}
                      {overlaySvg}
                      {arucoOverlaySvg}
                    </div>
                  )}
                  {ctrlHover && (
                    <div className="cvCursorReadout" style={{ left: ctrlHover.cx + 12, top: ctrlHover.cy - 10 }}>
                      y={formatMetric(ctrlHover.y, 1)} x={formatMetric(ctrlHover.x, 1)}
                    </div>
                  )}
                  {ctrlHover && manualActionAnchor && cvPointerMode === "tuner" && (
                    <button
                      type="button"
                      className="miniModeBtn miniModeBtn--active"
                      onPointerDown={(e) => e.stopPropagation()}
                      onClick={handleCompleteManualPolyline}
                      title="Завершить выделение (замкнуть контур)"
                      style={{
                        position: "absolute",
                        left: manualActionAnchor.cx + 12,
                        top: manualActionAnchor.cy - 10,
                        zIndex: 20,
                        width: 24,
                        minWidth: 24,
                        maxWidth: 24,
                        height: 24,
                        padding: 0,
                        lineHeight: "22px",
                        display: "inline-flex",
                        alignItems: "center",
                        justifyContent: "center",
                      }}
                      disabled={manualPolylinePoints.length < 2}
                    >
                      ✓
                    </button>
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
            {frames.length > 0 && (
              <div className="cvEventActionsBar" role="group" aria-label="Событие в манифесте">
                <span className="cvEventActionsMeta" title="eventId и статус из analysis_manifest.json">
                  {activeEventId ? activeEventId : "—"}
                  {activeFrame?.eventStatus ? ` • ${activeFrame.eventStatus}` : ""}
                </span>
                <button
                  type="button"
                  className="miniModeBtn"
                  disabled={!activeEventId || !lastAnalyzeRunId}
                  onClick={() => handlePatchEventStatus("ok")}
                >
                  OK
                </button>
                <button
                  type="button"
                  className="miniModeBtn"
                  disabled={!activeEventId || !lastAnalyzeRunId}
                  onClick={() => handlePatchEventStatus("bad")}
                >
                  BAD
                </button>
                <button
                  type="button"
                  className="miniModeBtn"
                  disabled={!activeEventId || !lastAnalyzeRunId}
                  onClick={handleDeleteManifestEvent}
                >
                  Удалить
                </button>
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
                  <div className="cvFrameMetaVal cvFrameMetaVal--split">
                    <span className="cvFrameMetaValText">
                      {manualCenter
                        ? formatManualCenterWithMm(manualCenter, homographyH, homographyOk, floorPlane)
                        : "—"}
                    </span>
                    <button
                      type="button"
                      className="miniModeBtn"
                      disabled={!manualCenter || !activeEventId || !lastAnalyzeRunId}
                      onClick={handleApplyManualCenterToManifest}
                      title="Перезаписать Y в result.weightedExg, maskMedian, lineCenter"
                    >
                      В манифест
                    </button>
                  </div>
                </div>
                <div className="cvFrameMetaRow">
                  <span className="cvFrameMetaKey">manual polygon</span>
                  <span className="cvFrameMetaVal">
                    {manualPolylinePoints.length
                      ? `${manualPolylinePoints.length} pts${isManualPolylineComplete ? " • complete" : " • draft"}`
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
                {analyzeBusy ? "Ожидание первых кадров…" : "Кадры появятся здесь после «Анализ» или «Тюнер»."}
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
                      const fk = toRunScopedFrameKey(toFrameBaseKey(frame, String(idx)), lastAnalyzeRunId);
                      const thumbPoly = manualPolylines?.[fk];
                      const thumbHasAnnotation = thumbPoly && Array.isArray(thumbPoly.points) && thumbPoly.points.length > 0;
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
                          {thumbHasAnnotation && (
                            <span
                              className="cvThumbDot cvThumbDot--poly"
                              aria-label="размечен"
                            />
                          )}
                        </button>
                      );
                    })}
                  </div>
                </div>
              ))}
            </div>
          )}

          <div className="cvHistogramPanel">
            <div className="cvHistogramHeader">
              <div className="cvThumbsTitle">Гистограмма метрики</div>
              <div className="cvHistogramControls">
                <label className="cvField cvHistogramMetric">
                  <span>Метрика</span>
                  <select value={histMetric} onChange={(e) => setHistMetric(e.target.value)}>
                    {CV_HISTOGRAM_METRICS.map((m) => (
                      <option key={m.value} value={m.value}>
                        {m.label}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="cvToggle">
                  <input
                    type="checkbox"
                    checked={histShowLaser}
                    onChange={(e) => setHistShowLaser(e.target.checked)}
                  />
                  <span>Лазер</span>
                </label>
                <label className="cvToggle">
                  <input
                    type="checkbox"
                    checked={histShowBg}
                    disabled={histSingleSeries}
                    onChange={(e) => setHistShowBg(e.target.checked)}
                  />
                  <span>{histSingleSeries ? "Фон (n/a)" : "Фон"}</span>
                </label>
                <label className="cvToggle">
                  <input
                    type="checkbox"
                    checked={histNormalize}
                    onChange={(e) => setHistNormalize(e.target.checked)}
                  />
                  <span>Нормализовать</span>
                </label>
                <label className="cvField cvHistogramBins">
                  <span>bins</span>
                  <input
                    type="number"
                    min={8}
                    max={1024}
                    step={8}
                    value={histBins}
                    onChange={(e) => setHistBins(clampHistBins(e.target.value))}
                  />
                </label>
                <button
                  type="button"
                  className="actionBtn actionBtn--ghost"
                  onClick={handleBuildHistogram}
                  disabled={
                    histLoading || histBatchLoading || !lastAnalyzeOutDir || !snapshotId
                  }
                >
                  {histLoading ? "Строю…" : "Гистограмма"}
                </button>
                <button
                  type="button"
                  className="actionBtn actionBtn--ghost"
                  onClick={handleRecalculateHistogram}
                  disabled={
                    histLoading || histBatchLoading || !lastAnalyzeOutDir || !snapshotId
                  }
                  title="Пересчитать текущую метрику и bins, не используя кеш"
                >
                  Пересчитать
                </button>
                <button
                  type="button"
                  className="actionBtn actionBtn--ghost"
                  onClick={handleBuildAllHistograms}
                  disabled={
                    histLoading || histBatchLoading || !lastAnalyzeOutDir || !snapshotId
                  }
                >
                  {histBatchLoading ? "Пакет…" : "Все метрики"}
                </button>
              </div>
            </div>
            <div className="cvHistogramStatus">
              Источник: <span className="cvMono">{lastAnalyzeOutDir ? `${lastAnalyzeOutDir}/points_analysis.parquet` : "—"}</span>
            </div>
            <div className="cvHistogramChart">
              {histChartData.length === 0 ? (
                <div className="cvThumbsPlaceholder">
                  {histLoading
                    ? "Обработка Parquet…"
                    : histResult?.histogramAvailable === false
                      ? `N/A: ${String(histResult?.reason || "Для этой метрики гистограмма не поддерживается.")}`
                    : histError
                      ? `Ошибка: ${histError}`
                      : !snapshotId
                        ? "Нет points_analysis.parquet — сначала выполни «Анализ точек»."
                        : "Нажми «Гистограмма», чтобы построить распределение выбранной метрики (или «Все метрики»)."}
                </div>
              ) : (
                <ResponsiveContainer width="100%" height={360}>
                  <BarChart data={histChartData} margin={{ top: 12, right: 18, left: 8, bottom: 30 }} barCategoryGap={0}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis
                      type="number"
                      dataKey="i"
                      domain={[0, Math.max(0, histChartData.length - 1)]}
                      ticks={(() => {
                        const n = histChartData.length;
                        if (n <= 1) return [0];
                        const step = Math.max(1, Math.floor(n / 8));
                        const arr = [];
                        for (let i = 0; i < n; i += step) arr.push(i);
                        if (arr[arr.length - 1] !== n - 1) arr.push(n - 1);
                        return arr;
                      })()}
                      tickFormatter={(idx) => {
                        const i = Math.max(0, Math.min(histChartData.length - 1, Number(idx)));
                        const d = histChartData[i];
                        return d ? Number(d.xCenter).toFixed(1) : "";
                      }}
                      label={{ value: histMetric.toUpperCase(), position: "insideBottom", offset: -10 }}
                    />
                    <YAxis
                      tickFormatter={(v) => (histNormalize ? `${(Number(v) * 100).toFixed(2)}%` : Number(v).toLocaleString("ru-RU"))}
                      label={{
                        value: histNormalize ? "Доля пикселей (%)" : "Количество пикселей",
                        angle: -90,
                        position: "insideLeft",
                      }}
                    />
                    <Tooltip
                      formatter={(value, name, item) => {
                        const v = Number(value ?? 0);
                        const row = item?.payload || {};
                        const raw = name === histSeriesKeyLaser ? Number(row.laser ?? 0) : Number(row.bg ?? 0);
                        const label = name === histSeriesKeyLaser ? "Лазер" : "Фон";
                        if (histNormalize) {
                          return [`${(v * 100).toFixed(3)}% (raw: ${raw.toLocaleString("ru-RU")})`, label];
                        }
                        return [v.toLocaleString("ru-RU"), label];
                      }}
                      labelFormatter={(_, payload) => {
                        const p = payload?.[0]?.payload;
                        if (!p) return "";
                        return `${histMetric.toUpperCase()}: ${p.label}`;
                      }}
                    />
                    <Legend />
                    {histShowBg && !histSingleSeries && (
                      <Bar
                        dataKey={histSeriesKeyBg}
                        name="Фон"
                        fill="rgba(37,99,235,0.55)"
                        stroke="rgba(37,99,235,0.95)"
                        isAnimationActive={false}
                      />
                    )}
                    {histShowLaser && (
                      <Bar
                        dataKey={histSeriesKeyLaser}
                        name="Лазер"
                        fill="rgba(239,68,68,0.55)"
                        stroke="rgba(239,68,68,0.95)"
                        isAnimationActive={false}
                      />
                    )}
                  </BarChart>
                </ResponsiveContainer>
              )}
            </div>
            <div className="cvHistogramFoot">
              laserN={Number(histResult?.laserN ?? 0).toLocaleString("ru-RU")} • bgN={Number(histResult?.bgN ?? 0).toLocaleString("ru-RU")} •
              режим: {histNormalize ? "нормализованный (% от своей выборки)" : "абсолютные counts"} • диапазон: {Number.isFinite(Number(histResult?.minValue ?? histResult?.minExg)) ? Number(histResult?.minValue ?? histResult?.minExg).toFixed(2) : "—"}..{Number.isFinite(Number(histResult?.maxValue ?? histResult?.maxExg)) ? Number(histResult?.maxValue ?? histResult?.maxExg).toFixed(2) : "—"}
            </div>
          </div>

          <div className="cvHistogramPanel">
            <div className="cvHistogramHeader">
              <div className="cvThumbsTitle">ROC / PR по метрикам (лазер vs фон)</div>
              <div className="cvHistogramControls">
                <button
                  type="button"
                  className="actionBtn actionBtn--ghost"
                  onClick={() => setRocPrExpanded((v) => !v)}
                >
                  {rocPrExpanded ? "Свернуть" : "Развернуть"}
                </button>
              </div>
            </div>
            {rocPrExpanded && (
              <>
                <div className="cvHistogramControls" style={{ marginTop: 8 }}>
                  <button
                    type="button"
                    className="actionBtn actionBtn--ghost"
                    onClick={handleComputeRocPr}
                    disabled={rocPrLoading || !lastAnalyzeOutDir || !snapshotId}
                  >
                    {rocPrLoading ? "Считаю…" : "Вычислить ROC / пороги / PR"}
                  </button>
                </div>
                <div className="cvHistogramStatus" style={{ marginTop: 6 }}>
                  AUC после выравнивания полярности (max(auc, 1−auc)); пороги Youden/Otsu в исходных единицах метрики.
                  {rocPrResult?.subsampledGlobal && rocPrResult?.maxSamplesPerClass
                    ? ` • субсэмпл до ${Number(rocPrResult.maxSamplesPerClass).toLocaleString("ru-RU")} точек на класс`
                    : ""}
                </div>
                {Array.isArray(rocPrResult?.metrics) && rocPrResult.metrics.length > 0 ? (
                  <div style={{ marginTop: 10, overflowX: "auto" }}>
                    <table className="cvTable" style={{ width: "100%", borderCollapse: "collapse", fontSize: 13 }}>
                      <thead>
                        <tr>
                          <th style={{ textAlign: "left", padding: "4px 8px" }}>Метрика</th>
                          <th style={{ textAlign: "right", padding: "4px 8px" }}>AUC</th>
                          <th style={{ textAlign: "right", padding: "4px 8px" }}>Youden_thr</th>
                          <th style={{ textAlign: "right", padding: "4px 8px" }}>Otsu_thr</th>
                        </tr>
                      </thead>
                      <tbody>
                        {rocPrResult.metrics.map((row) => (
                          <tr key={row.metric}>
                            <td style={{ padding: "4px 8px" }}>{metricLabelFromHistogram(row.metric)}</td>
                            <td style={{ textAlign: "right", padding: "4px 8px" }}>
                              {row.ok && row.auc != null && Number.isFinite(Number(row.auc))
                                ? Number(row.auc).toFixed(4)
                                : "—"}
                            </td>
                            <td style={{ textAlign: "right", padding: "4px 8px" }}>
                              {row.ok && row.youdenThreshold != null && Number.isFinite(Number(row.youdenThreshold))
                                ? Number(row.youdenThreshold).toFixed(4)
                                : "—"}
                            </td>
                            <td style={{ textAlign: "right", padding: "4px 8px" }}>
                              {row.ok && row.otsuThreshold != null && Number.isFinite(Number(row.otsuThreshold))
                                ? Number(row.otsuThreshold).toFixed(4)
                                : "—"}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ) : null}
                <div className="cvHistogramChart" style={{ marginTop: 12 }}>
                  {!rocPrEchartsOption ? (
                    <div className="cvThumbsPlaceholder">
                      {rocPrLoading
                        ? "Считаю ROC и PR-кривые…"
                        : "Нажми «Вычислить», чтобы построить Precision–Recall для метрик с валидной парой laser/bg."}
                    </div>
                  ) : (
                    <Suspense fallback={<div className="cvThumbsPlaceholder">Загрузка ECharts…</div>}>
                      <ReactECharts
                        option={rocPrEchartsOption}
                        notMerge
                        lazyUpdate
                        style={{ width: "100%", height: "380px" }}
                      />
                    </Suspense>
                  )}
                </div>
                {Array.isArray(rocPrResult?.metrics) && rocPrResult.metrics.some((r) => r?.ok && r?.precision?.length) ? (
                  <div
                    className="cvHistogramControls"
                    style={{ marginTop: 8, flexWrap: "wrap", gap: "6px 12px", alignItems: "flex-start" }}
                  >
                    <span style={{ width: "100%", fontSize: 12, opacity: 0.85 }}>Кривые PR на графике:</span>
                    {rocPrResult.metrics
                      .filter((r) => r?.ok && Array.isArray(r.precision) && r.precision.length > 0)
                      .map((r) => (
                        <label key={r.metric} className="cvToggle" style={{ marginRight: 8 }}>
                          <input
                            type="checkbox"
                            checked={prSeriesVisible[r.metric] !== false}
                            onChange={() => {
                              setPrSeriesVisible((p) => ({
                                ...p,
                                [r.metric]: !(p[r.metric] !== false),
                              }));
                            }}
                          />
                          <span>{metricLabelFromHistogram(r.metric)}</span>
                        </label>
                      ))}
                  </div>
                ) : null}
              </>
            )}
          </div>

          <div className="cvHistogramPanel">
            <div className="cvHistogramHeader">
              <div className="cvThumbsTitle">Дерево решений (лазер vs фон)</div>
              <div className="cvHistogramControls">
                <button
                  type="button"
                  className="actionBtn actionBtn--ghost"
                  onClick={() => setDtreeExpanded((v) => !v)}
                >
                  {dtreeExpanded ? "Свернуть" : "Развернуть"}
                </button>
              </div>
            </div>
            {dtreeExpanded && (
              <>
                <div
                  className="cvHistogramControls"
                  style={{ marginTop: 8, flexWrap: "wrap", gap: "8px 12px", alignItems: "flex-end" }}
                >
                  <label className="cvField cvHistogramBins">
                    <span>max depth</span>
                    <select
                      value={dtreeMaxDepth}
                      onChange={(e) => setDtreeMaxDepth(Number(e.target.value))}
                    >
                      <option value={2}>2</option>
                      <option value={3}>3</option>
                      <option value={4}>4</option>
                    </select>
                  </label>
                  <label className="cvField cvHistogramBins">
                    <span>min samples leaf</span>
                    <input
                      type="number"
                      min={1}
                      max={100000}
                      step={1}
                      value={dtreeMinLeaf}
                      onChange={(e) =>
                        setDtreeMinLeaf(Math.max(1, Math.min(100000, Number(e.target.value) || 100)))
                      }
                    />
                  </label>
                  <label className="cvToggle">
                    <input
                      type="checkbox"
                      checked={dtreeBalanced}
                      onChange={(e) => setDtreeBalanced(e.target.checked)}
                    />
                    <span>Сбалансировать классы (balanced)</span>
                  </label>
                  <label className="cvField cvHistogramBins">
                    <span>Режим правил</span>
                    <select
                      value={dtreeRuleMode}
                      onChange={(e) => setDtreeRuleMode(e.target.value)}
                    >
                      <option value="precision">Precision (строгий)</option>
                      <option value="balanced">Balanced (F1)</option>
                      <option value="coverage">Coverage (P×R)</option>
                      <option value="pareto">Pareto (граница)</option>
                    </select>
                  </label>
                  <button
                    type="button"
                    className="actionBtn actionBtn--ghost"
                    onClick={handleBuildDecisionTree}
                    disabled={
                      dtreeLoading ||
                      !lastAnalyzeOutDir ||
                      !snapshotId ||
                      CV_SCATTER_PIXEL_METRICS.filter((m) => dtreeMetricSelected[m.value]).length < 2
                    }
                  >
                    {dtreeLoading ? "Считаю…" : "Обучить дерево"}
                  </button>
                </div>
                <div className="cvHistogramStatus" style={{ marginTop: 6 }}>
                  Многомерные признаки по выбранным метрикам; метрики качества на отложенной выборке (test).
                  {dtreeBalanced
                    ? " Включён class_weight=balanced (может сместить precision/recall)."
                    : ""}
                </div>
                <div style={{ marginTop: 8, fontSize: 12, opacity: 0.9 }}>
                  <span style={{ display: "block", marginBottom: 6 }}>Метрики (минимум 2):</span>
                  <div style={{ display: "flex", flexWrap: "wrap", gap: "6px 12px" }}>
                    {CV_SCATTER_PIXEL_METRICS.map((m) => (
                      <label key={m.value} className="cvToggle">
                        <input
                          type="checkbox"
                          checked={dtreeMetricSelected[m.value] !== false}
                          onChange={() =>
                            setDtreeMetricSelected((p) => ({ ...p, [m.value]: !(p[m.value] !== false) }))
                          }
                        />
                        <span>{m.label}</span>
                      </label>
                    ))}
                  </div>
                </div>
                {dtreeResult?.ok !== false && dtreeResult?.accuracy != null ? (
                  <div style={{ marginTop: 10, fontSize: 13 }}>
                    <div>
                      Глубина: {dtreeResult.maxDepthUsed ?? "—"} • min leaf:{" "}
                      {dtreeResult.minSamplesLeafUsed ?? "—"} • classWeight:{" "}
                      {dtreeResult.classWeight ?? "—"}
                      {dtreeResult.subsampled && dtreeResult.maxSamplesPerClass
                        ? ` • субсэмпл до ${Number(dtreeResult.maxSamplesPerClass).toLocaleString("ru-RU")} точек/класс`
                        : ""}
                    </div>
                    <div style={{ marginTop: 6 }}>
                      n_train={dtreeResult.nTrain ?? "—"} • n_test={dtreeResult.nTest ?? "—"} • eval:{" "}
                      {dtreeResult.evalSplit ?? "—"}
                    </div>
                    <div style={{ marginTop: 6 }}>
                      Accuracy: {formatMetric(dtreeResult.accuracy, 4)} • Precision:{" "}
                      {formatMetric(dtreeResult.precision, 4)} • Recall: {formatMetric(dtreeResult.recall, 4)} • F1:{" "}
                      {formatMetric(dtreeResult.f1, 4)}
                    </div>
                    {typeof dtreeResult.lengthMismatchFrames === "number" && dtreeResult.lengthMismatchFrames > 0 ? (
                      <div style={{ marginTop: 4, opacity: 0.85 }}>
                        Предупреждение: длины списков метрик по кадрам не совпали в {dtreeResult.lengthMismatchFrames}{" "}
                        случаях (см. stderr Python).
                      </div>
                    ) : null}
                  </div>
                ) : null}
                {Array.isArray(dtreeResult?.rules) && dtreeResult.rules.length > 0 ? (
                  <div style={{ marginTop: 12 }}>
                    {dtreeResult.rules.map((rule) => (
                      <div
                        key={rule.ruleIndex}
                        style={{
                          marginBottom: 12,
                          padding: "8px 10px",
                          border: "1px solid rgba(0,0,0,0.12)",
                          borderRadius: 6,
                          fontSize: 13,
                        }}
                      >
                        <div style={{ fontWeight: 600 }}>Rule {rule.ruleIndex}</div>
                        <pre
                          style={{
                            margin: "6px 0 0",
                            whiteSpace: "pre-wrap",
                            fontFamily: "inherit",
                            fontSize: 13,
                          }}
                        >
                          IF {rule.text}
                        </pre>
                        <div style={{ marginTop: 6, opacity: 0.9 }}>
                          Precision: {formatMetric(rule.leafPrecision, 4)} | Recall:{" "}
                          {formatMetric(rule.leafRecall, 4)} • support: {rule.support ?? "—"}
                          {rule.score != null && Number.isFinite(Number(rule.score)) ? (
                            <span>
                              {" "}
                              • score: {formatMetric(rule.score, 4)}
                            </span>
                          ) : null}
                        </div>
                        {rule.rankingExplanation ? (
                          <div style={{ marginTop: 4, fontSize: 12, opacity: 0.85 }}>
                            {rule.rankingExplanation}
                          </div>
                        ) : null}
                      </div>
                    ))}
                  </div>
                ) : dtreeResult && !dtreeLoading ? (
                  <div className="cvThumbsPlaceholder" style={{ marginTop: 10 }}>
                    Нет правил, прошедших фильтр precision/support, или ещё не обучали.
                  </div>
                ) : null}
                <div
                  style={{
                    marginTop: 16,
                    paddingTop: 12,
                    borderTop: "1px solid rgba(0,0,0,0.1)",
                  }}
                >
                  <div style={{ fontWeight: 600, marginBottom: 6 }}>Своё правило (precision / recall)</div>
                  <div style={{ fontSize: 12, opacity: 0.85, marginBottom: 8 }}>
                    Имена метрик: exg, hue, lab_a, g_norm, local_contrast_g, … Синонимы: ExG, Hue, LAB_a. Операторы:{" "}
                    <code className="cvMono">&amp;</code> (И), <code className="cvMono">|</code> (ИЛИ), скобки.
                  </div>
                  <textarea
                    className="cvMono"
                    value={ruleEvalText}
                    onChange={(e) => setRuleEvalText(e.target.value)}
                    placeholder={'(lab_a <= -0.5) & (hue > 31.5) & (exg > 2.5)'}
                    rows={3}
                    style={{
                      width: "100%",
                      boxSizing: "border-box",
                      fontSize: 13,
                      padding: "8px 10px",
                      borderRadius: 6,
                      border: "1px solid rgba(0,0,0,0.15)",
                      resize: "vertical",
                    }}
                  />
                  <div
                    className="cvHistogramControls"
                    style={{ marginTop: 8, flexWrap: "wrap", gap: "8px 12px", alignItems: "flex-end" }}
                  >
                    <label className="cvField cvHistogramBins">
                      <span>Оценка на</span>
                      <select value={ruleEvalSplit} onChange={(e) => setRuleEvalSplit(e.target.value)}>
                        <option value="full">полной выборке (после субсэмпла)</option>
                        <option value="test">test 20% (как у дерева)</option>
                      </select>
                    </label>
                    <button
                      type="button"
                      className="actionBtn actionBtn--ghost"
                      onClick={handleEvaluateRule}
                      disabled={ruleEvalLoading || !lastAnalyzeOutDir || !snapshotId}
                    >
                      {ruleEvalLoading ? "Считаю…" : "Оценить правило"}
                    </button>
                  </div>
                  {ruleEvalResult?.ok !== false &&
                  ruleEvalResult?.precision != null &&
                  Number.isFinite(Number(ruleEvalResult.precision)) ? (
                    <div style={{ marginTop: 10, fontSize: 13 }}>
                      <div>
                        Precision: {formatMetric(ruleEvalResult.precision, 4)} • Recall:{" "}
                        {formatMetric(ruleEvalResult.recall, 4)} • Accuracy: {formatMetric(ruleEvalResult.accuracy, 4)}{" "}
                        • F1: {formatMetric(ruleEvalResult.f1, 4)}
                      </div>
                      <div style={{ marginTop: 4, opacity: 0.9 }}>
                        n={ruleEvalResult.nSamples ?? "—"} • laser (y=1): {ruleEvalResult.nPositive ?? "—"} • pred
                        laser: {ruleEvalResult.nPredictedPositive ?? "—"} • eval: {ruleEvalResult.evalSplit ?? "—"}
                        {ruleEvalResult.subsampled && ruleEvalResult.maxSamplesPerClass
                          ? ` • субсэмпл до ${Number(ruleEvalResult.maxSamplesPerClass).toLocaleString("ru-RU")}/класс`
                          : ""}
                      </div>
                      <div style={{ marginTop: 4, fontSize: 12, opacity: 0.88 }}>
                        tp={ruleEvalResult.tp ?? "—"} fp={ruleEvalResult.fp ?? "—"} fn={ruleEvalResult.fn ?? "—"} tn=
                        {ruleEvalResult.tn ?? "—"}
                      </div>
                    </div>
                  ) : null}
                </div>
              </>
            )}
          </div>

          <div className="cvHistogramPanel">
            <div className="cvHistogramHeader">
              <div className="cvThumbsTitle">Распределение (Plotly, Box MVP)</div>
              <div className="cvHistogramControls">
                <button
                  type="button"
                  className="actionBtn actionBtn--ghost"
                  onClick={() => setDistExpanded((v) => !v)}
                >
                  {distExpanded ? "Свернуть" : "Развернуть"}
                </button>
              </div>
            </div>
            {distExpanded && (
              <>
                <div className="cvHistogramControls" style={{ marginTop: 8 }}>
                  <label className="cvField cvHistogramMetric">
                    <span>Метрика</span>
                    <select value={distMetric} onChange={(e) => setDistMetric(e.target.value)}>
                      {CV_DISTRIBUTION_METRICS.map((m) => (
                        <option key={m.value} value={m.value}>
                          {m.label}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className="cvField cvHistogramBins">
                    <span>Тип</span>
                    <select
                      value={distPlotType}
                      onChange={(e) => setDistPlotType(e.target.value)}
                    >
                      <option value="box">Box</option>
                      <option value="violin" disabled={!distSupportedPlotTypes.includes("violin")}>
                        Violin
                      </option>
                    </select>
                  </label>
                  <label className="cvField cvHistogramBins">
                    <span>max points</span>
                    <input
                      type="number"
                      min={1000}
                      max={200000}
                      step={1000}
                      value={distMaxPoints}
                      onChange={(e) => setDistMaxPoints(Math.max(1000, Math.min(200000, Number(e.target.value) || 120000)))}
                    />
                  </label>
                  <label className="cvToggle">
                    <input
                      type="checkbox"
                      checked={distShowLaser}
                      onChange={(e) => setDistShowLaser(e.target.checked)}
                    />
                    <span>Лазер</span>
                  </label>
                  <label className="cvToggle">
                    <input
                      type="checkbox"
                      checked={distShowBg}
                      disabled={distSingleSeries}
                      onChange={(e) => setDistShowBg(e.target.checked)}
                    />
                    <span>{distSingleSeries ? "Фон (n/a)" : "Фон"}</span>
                  </label>
                  <button
                    type="button"
                    className="actionBtn actionBtn--ghost"
                    onClick={handleBuildDistribution}
                    disabled={
                      distLoading || distBatchLoading || !lastAnalyzeOutDir || !snapshotId
                    }
                  >
                    {distLoading ? "Строю…" : "Построить график"}
                  </button>
                  <button
                    type="button"
                    className="actionBtn actionBtn--ghost"
                    onClick={handleRecalculateDistribution}
                    disabled={
                      distLoading || distBatchLoading || !lastAnalyzeOutDir || !snapshotId
                    }
                    title="Пересчитать текущие параметры, не используя кеш"
                  >
                    Пересчитать
                  </button>
                  <button
                    type="button"
                    className="actionBtn actionBtn--ghost"
                    onClick={handleBuildAllDistributions}
                    disabled={
                      !ENABLE_DIST_BATCH ||
                      distPlotType !== "box" ||
                      distLoading ||
                      distBatchLoading ||
                      !lastAnalyzeOutDir ||
                      !snapshotId
                    }
                    title={
                      distPlotType !== "box"
                        ? "Пакетный расчёт только для Box; одиночные графики — по «Построить график»."
                        : "Построить box для всех метрик списка (один проход по Parquet)"
                    }
                  >
                    {distBatchLoading ? "Пакет…" : "Все метрики"}
                  </button>
                </div>

                <div className="cvHistogramStatus">
                  Источник: <span className="cvMono">{lastAnalyzeOutDir ? `${lastAnalyzeOutDir}/points_analysis.parquet` : "—"}</span>
                </div>

                <div className="cvHistogramChart">
                  {!distResult?.plotAvailable || distPlotData.length === 0 ? (
                    <div className="cvThumbsPlaceholder">
                      {distLoading
                        ? "Обработка Parquet…"
                        : distError
                          ? `Ошибка: ${distError}`
                          : distResult?.plotAvailable === false
                            ? `N/A: ${String(distResult?.reasonMessage || distResult?.reasonCode || "Для этой метрики график недоступен.")}`
                            : !snapshotId
                              ? "Нет points_analysis.parquet — сначала выполни «Анализ точек»."
                              : "Нажми «Построить график» для выбранной метрики (или «Все метрики» при типе Box)."}
                    </div>
                  ) : (
                    <Suspense fallback={<div className="cvThumbsPlaceholder">Загрузка Plotly…</div>}>
                      <Plot
                        data={distPlotData}
                        layout={{
                          autosize: true,
                          margin: { l: 48, r: 16, t: 20, b: 40 },
                          paper_bgcolor: "#f8fbff",
                          plot_bgcolor: "#f8fbff",
                          showlegend: true,
                        }}
                        config={{ responsive: true, displaylogo: false }}
                        useResizeHandler
                        style={{ width: "100%", height: "360px" }}
                      />
                    </Suspense>
                  )}
                </div>
                <div className="cvHistogramFoot">
                  raw: laser={Number(distResult?.laserNRaw ?? 0).toLocaleString("ru-RU")} • bg={Number(distResult?.bgNRaw ?? 0).toLocaleString("ru-RU")} •
                  sampled: laser={Number(distResult?.laserNSampled ?? 0).toLocaleString("ru-RU")} • bg={Number(distResult?.bgNSampled ?? 0).toLocaleString("ru-RU")}
                </div>
              </>
            )}
          </div>

          <div className="cvHistogramPanel">
            <div className="cvHistogramHeader">
              <div className="cvThumbsTitle">Scatter 2D (ECharts, heavy)</div>
              <div className="cvHistogramControls">
                <button
                  type="button"
                  className="actionBtn actionBtn--ghost"
                  onClick={() => setScatterExpanded((v) => !v)}
                >
                  {scatterExpanded ? "Свернуть" : "Развернуть"}
                </button>
              </div>
            </div>
            {scatterExpanded && (
              <>
                <div className="cvHistogramControls" style={{ marginTop: 8 }}>
                  <label className="cvField cvHistogramMetric">
                    <span>X</span>
                    <select value={scatterXMetric} onChange={(e) => setScatterXMetric(e.target.value)}>
                      {CV_SCATTER_PIXEL_METRICS.map((m) => (
                        <option key={m.value} value={m.value}>
                          {m.label}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className="cvField cvHistogramMetric">
                    <span>Y</span>
                    <select value={scatterYMetric} onChange={(e) => setScatterYMetric(e.target.value)}>
                      {CV_SCATTER_PIXEL_METRICS.map((m) => (
                        <option key={m.value} value={m.value}>
                          {m.label}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className="cvField cvHistogramBins">
                    <span>max points</span>
                    <input
                      type="number"
                      min={1000}
                      max={150000}
                      step={1000}
                      value={scatterMaxPoints}
                      onChange={(e) => setScatterMaxPoints(Math.max(1000, Math.min(150000, Number(e.target.value) || 100000)))}
                    />
                  </label>
                  <label className="cvToggle">
                    <input
                      type="checkbox"
                      checked={scatterShowLaser}
                      onChange={(e) => setScatterShowLaser(e.target.checked)}
                    />
                    <span>Лазер</span>
                  </label>
                  <label className="cvToggle">
                    <input
                      type="checkbox"
                      checked={scatterShowBg}
                      onChange={(e) => setScatterShowBg(e.target.checked)}
                    />
                    <span>Фон</span>
                  </label>
                  <button
                    type="button"
                    className="actionBtn actionBtn--ghost"
                    onClick={handleBuildScatter}
                    disabled={scatterLoading || !lastAnalyzeOutDir || !snapshotId}
                  >
                    {scatterLoading ? "Строю…" : "Построить Scatter"}
                  </button>
                  <button
                    type="button"
                    className="actionBtn actionBtn--ghost"
                    onClick={handleRecalculateScatter}
                    disabled={scatterLoading || !lastAnalyzeOutDir || !snapshotId}
                    title="Пересчитать текущую пару, не используя кеш"
                  >
                    Пересчитать
                  </button>
                </div>

                <div className="cvHistogramStatus">
                  Источник: <span className="cvMono">{lastAnalyzeOutDir ? `${lastAnalyzeOutDir}/points_analysis.parquet` : "—"}</span>
                </div>

                <div className="cvHistogramChart">
                  {!scatterResult?.plotAvailable || !scatterOption ? (
                    <div className="cvThumbsPlaceholder">
                      {scatterLoading
                        ? "Обработка Parquet…"
                        : scatterError
                          ? `Ошибка: ${scatterError}`
                          : scatterResult?.plotAvailable === false
                            ? `N/A: ${String(scatterResult?.reasonMessage || scatterResult?.reasonCode || "Для этой пары метрик scatter недоступен.")}`
                            : !snapshotId
                              ? "Нет points_analysis.parquet — сначала выполни «Анализ точек»."
                              : "Нажми «Построить Scatter» для выбранной пары метрик."}
                    </div>
                  ) : (
                    <Suspense fallback={<div className="cvThumbsPlaceholder">Загрузка ECharts…</div>}>
                      <ReactECharts
                        option={scatterOption}
                        notMerge
                        lazyUpdate
                        style={{ width: "100%", height: "360px" }}
                      />
                    </Suspense>
                  )}
                </div>
                <div className="cvHistogramFoot">
                  raw: laser={Number(scatterResult?.laserNRaw ?? 0).toLocaleString("ru-RU")} • bg={Number(scatterResult?.bgNRaw ?? 0).toLocaleString("ru-RU")} •
                  sampled: laser={Number(scatterResult?.laserNSampled ?? 0).toLocaleString("ru-RU")} • bg={Number(scatterResult?.bgNSampled ?? 0).toLocaleString("ru-RU")}
                </div>
              </>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}

