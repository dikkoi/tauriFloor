import { create } from "zustand";
import { persist, createJSONStorage } from "zustand/middleware";

/** Дефолты визуализации — совпадают с прежним useVizState (до persist). */
export const DEFAULT_VIZ_PREFS = {
  heightExag: 5,
  invertZ: false,
  invertDelta: false,
  flipX: false,
  flipY: false,
  palette: {
    neg: "#2563eb",
    zero: "#f8fafc",
    pos: "#ef4444",
  },
  colorScaleAbs: 2.0,
  toleranceMode: "gradient-markers",
  criticalThreshold: 2.0,
  showOnlyCritical: false,
  viewMode: "free",
  cameraPanSpeed: 2.2,
};

/** Параметры cv_analyze_selected.py — как в CVTab (camelCase). */
export const DEFAULT_CV_ANALYZE_SETTINGS = {
  frameStride: 1,
  roiCenterWidthPercent: 40,
  roiYStartPercent: 0,
  roiYEndPercent: 100,
  minG: 60,
  exgThreshold: 60,
  minMaskPixels: 120,
  maxGapFrames: 1,
  minEventFrames: 2,
  minGoodFrames: 3,
  saveDebugPngOk: true,
  saveDebugPngBad: true,
  saveDebugMask: true,
  saveDebugVideo: false,
  markerSizeMm: 30,
  gapMm: 60,
  arucoDictName: "DICT_4X4_50",
  expectedMarkers: 4,
  initialCalibrationFrameCount: 20,
  maxMeanAbsErrorCenterDistanceMm: 0.01,
};

function resolveUpdater(nextOrFn, prev) {
  return typeof nextOrFn === "function" ? nextOrFn(prev) : nextOrFn;
}

/** Уменьшает частоту записи в localStorage при сериях быстрых изменений. */
function debouncedLocalStorage(delayMs) {
  let timeoutId = null;
  let pending = null;
  const flush = () => {
    timeoutId = null;
    if (pending == null) return;
    const { name, value } = pending;
    pending = null;
    try {
      localStorage.setItem(name, value);
    } catch {
      /* ignore quota / private mode */
    }
  };
  return {
    getItem: (name) => localStorage.getItem(name),
    setItem: (name, value) => {
      pending = { name, value };
      if (timeoutId != null) clearTimeout(timeoutId);
      timeoutId = setTimeout(flush, delayMs);
    },
    removeItem: (name) => {
      if (timeoutId != null) {
        clearTimeout(timeoutId);
        timeoutId = null;
      }
      pending = null;
      localStorage.removeItem(name);
    },
  };
}

const PERSIST_KEY = "floorviz_user_prefs_v1";
const PERSIST_DEBOUNCE_MS = 300;

export const useUserPrefsStore = create(
  persist(
    (set, get) => ({
      ...DEFAULT_VIZ_PREFS,
      cvAnalyzeSettings: { ...DEFAULT_CV_ANALYZE_SETTINGS },

      setHeightExag: (v) =>
        set((s) => ({ heightExag: resolveUpdater(v, s.heightExag) })),
      setInvertZ: (v) =>
        set((s) => ({ invertZ: resolveUpdater(v, s.invertZ) })),
      setInvertDelta: (v) =>
        set((s) => ({ invertDelta: resolveUpdater(v, s.invertDelta) })),
      setFlipX: (v) => set((s) => ({ flipX: resolveUpdater(v, s.flipX) })),
      setFlipY: (v) => set((s) => ({ flipY: resolveUpdater(v, s.flipY) })),
      setPalette: (v) =>
        set((s) => ({ palette: resolveUpdater(v, s.palette) })),
      setColorScaleAbs: (v) =>
        set((s) => ({ colorScaleAbs: resolveUpdater(v, s.colorScaleAbs) })),
      setToleranceMode: (v) =>
        set((s) => ({ toleranceMode: resolveUpdater(v, s.toleranceMode) })),
      setCriticalThreshold: (v) =>
        set((s) => ({
          criticalThreshold: resolveUpdater(v, s.criticalThreshold),
        })),
      setShowOnlyCritical: (v) =>
        set((s) => ({
          showOnlyCritical: resolveUpdater(v, s.showOnlyCritical),
        })),
      setViewMode: (v) =>
        set((s) => ({ viewMode: resolveUpdater(v, s.viewMode) })),
      setCameraPanSpeed: (v) =>
        set((s) => ({ cameraPanSpeed: resolveUpdater(v, s.cameraPanSpeed) })),

      setCvAnalyzeSettings: (v) =>
        set((s) => ({
          cvAnalyzeSettings: resolveUpdater(v, s.cvAnalyzeSettings),
        })),

      resetUserPrefs: () =>
        set({
          ...DEFAULT_VIZ_PREFS,
          cvAnalyzeSettings: { ...DEFAULT_CV_ANALYZE_SETTINGS },
        }),
    }),
    {
      name: PERSIST_KEY,
      storage: createJSONStorage(() => debouncedLocalStorage(PERSIST_DEBOUNCE_MS)),
      version: 1,
      partialize: (s) => ({
        heightExag: s.heightExag,
        invertZ: s.invertZ,
        invertDelta: s.invertDelta,
        flipX: s.flipX,
        flipY: s.flipY,
        palette: s.palette,
        colorScaleAbs: s.colorScaleAbs,
        toleranceMode: s.toleranceMode,
        criticalThreshold: s.criticalThreshold,
        showOnlyCritical: s.showOnlyCritical,
        viewMode: s.viewMode,
        cameraPanSpeed: s.cameraPanSpeed,
        cvAnalyzeSettings: s.cvAnalyzeSettings,
      }),
      migrate: (persistedState, version) => {
        console.log("[userPrefs] migrate", { version, persistedState });
        return persistedState;
      },
    }
  )
);
