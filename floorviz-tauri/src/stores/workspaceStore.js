import { create } from "zustand";
import { invoke } from "@tauri-apps/api/core";

/**
 * Снимок CV-сессии (не project.json).
 * Store = данные сессии; вычисления/бизнес-логика должны жить вне store.
 */
export function emptyCvAnalysis() {
  return {
    // === DATA ===
    // Результаты анализа и тех. состояние анализа (не UI).
    data: {
      runId: null,
      outDir: "",
      frames: [],
      lastAnalyzeVideoPaths: [],
      arucoResultByFrame: {},
      arucoVideoSampleResult: null,
      cvAnalysisStatus: "idle",
      cvAnalysisError: null,
    },

    // === UI ===
    // UI-состояние CV-вкладки, которое должно переживать размонтирование вкладок.
    ui: {
      statusLine: "Ожидание чтения папки…",
      selectedVideoPaths: [],
      thumbStripMode: "combined",
      activeFrameIdx: 0,
    },

    // === CATALOG ===
    // Каталог/черновые вспомогательные сущности для CV.
    // TODO: при росте отдельной вкладки каталога вынести в самостоятельный слайс.
    catalog: {
      videoCatalogItems: [],
      manualCenters: {},
      manualPolylines: {},
    },
  };
}

/**
 * Черновик импорта (сессия, не проект).
 * Только входные данные пользователя.
 */
export function defaultImportDraft() {
  return {
    selectedRunIds: [],
    measureType: "lineCenter.floorMm",
    activeSourceId: null,
    /**
     * Глобальная форма «Черновик импорта» (переживает размонтирование вкладки «Данные»).
     * step — см, не ниже project.surface.gridStepCm; startCorner / fillMode — как в draft источника.
     */
    /** step задаётся при первом открытии вкладки / проекта из project.surface.gridStepCm */
    globalImportForm: {
      startCorner: "TL",
      fillMode: "rows",
    },
  };
}

/** Состояние фонового CV-анализа (Tauri events → applyCvAnalysisProgressEvent). */
export function defaultCvAnalysisJob() {
  return {
    phase: "idle",
    /** Какой сценарий запущен: только он подсвечивается «занятым» в UI. */
    jobKind: null,
    runId: null,
    outDir: null,
    progress: null,
    message: null,
    stage: null,
    lastEventMs: null,
    exitCode: null,
    error: null,
    stderrTail: null,
  };
}

/**
 * Session / workspace state: живёт пока открыто приложение.
 * UI-мусор и project model сюда не кладём.
 */
export const useWorkspaceStore = create((set, get) => ({
  currentProjectPath: "",

  // CV run list (таблица манифестов), отдельный session-слайс.
  cvRunList: [],
  cvRunListStatus: "idle",
  cvRunListError: null,
  /** Сообщение для панели «Результаты анализа» после refreshCvRunList (единый источник). */
  cvRunListMessage: null,

  // Выбранный run между вкладками.
  activeRunId: null,

  // Сессия CV (структурирована на data/ui/catalog).
  lastCvAnalysis: null,

  // Импорт (только пользовательский ввод), без UI-сообщений.
  importDraft: null,
  importStatus: "idle",

  /** Фоновый job анализа видео (Phase 4 async + cv-analysis-progress). */
  cvAnalysisJob: defaultCvAnalysisJob(),

  setCurrentProjectPath: (currentProjectPath) =>
    set({
      currentProjectPath:
        typeof currentProjectPath === "string" ? currentProjectPath.trim() : "",
    }),

  setCvRunList: (cvRunList) => set({ cvRunList: Array.isArray(cvRunList) ? cvRunList : [] }),
  setCvRunListStatus: (cvRunListStatus) => set({ cvRunListStatus }),
  setCvRunListError: (cvRunListError) => set({ cvRunListError }),
  setCvRunListMessage: (cvRunListMessage) => set({ cvRunListMessage }),

  /**
   * Единственная реализация чтения списка прогонов (list_cv_run_manifests).
   * Правило A: не трогает project — только session store.
   */
  refreshCvRunList: async () => {
    set({ cvRunListStatus: "loading", cvRunListError: null });
    try {
      const rows = await invoke("list_cv_run_manifests");
      const normalized = Array.isArray(rows) ? rows : [];
      const message = normalized.length
        ? `Найдено прогонов: ${normalized.length}`
        : "Манифесты не найдены в openCV/.runs/cv";
      set({
        cvRunList: normalized,
        cvRunListStatus: "ready",
        cvRunListError: null,
        cvRunListMessage: message,
      });
    } catch (e) {
      const msg = String(e?.message ?? e);
      set({
        cvRunList: [],
        cvRunListStatus: "error",
        cvRunListError: msg,
        cvRunListMessage: `Ошибка чтения .runs/cv: ${msg}`,
      });
    }
  },

  setActiveRunId: (activeRunId) =>
    set({
      activeRunId:
        activeRunId == null || activeRunId === ""
          ? null
          : typeof activeRunId === "string"
            ? activeRunId.trim()
            : activeRunId,
    }),

  setLastCvAnalysis: (lastCvAnalysis) =>
    set({
      lastCvAnalysis: {
        ...emptyCvAnalysis(),
        ...(lastCvAnalysis || {}),
      },
    }),

  // Универсальный patch оставляем для bulk-обновлений после invoke.
  patchCvSession: (patchOrFn) =>
    set((state) => {
      const base = { ...emptyCvAnalysis(), ...(state.lastCvAnalysis || {}) };
      const patch = typeof patchOrFn === "function" ? patchOrFn(base) : patchOrFn;
      if (!patch || typeof patch !== "object") return {};
      return {
        lastCvAnalysis: {
          ...base,
          ...patch,
          data: { ...base.data, ...(patch.data || {}) },
          ui: { ...base.ui, ...(patch.ui || {}) },
          catalog: { ...base.catalog, ...(patch.catalog || {}) },
        },
      };
    }),

  // Явные сеттеры (частые операции CVTab).
  setFrames: (frames) =>
    set((state) => ({
      lastCvAnalysis: {
        ...emptyCvAnalysis(),
        ...(state.lastCvAnalysis || {}),
        data: {
          ...emptyCvAnalysis().data,
          ...(state.lastCvAnalysis?.data || {}),
          frames: Array.isArray(frames) ? frames : [],
        },
      },
    })),
  setStatus: (statusLine) =>
    set((state) => ({
      lastCvAnalysis: {
        ...emptyCvAnalysis(),
        ...(state.lastCvAnalysis || {}),
        ui: {
          ...emptyCvAnalysis().ui,
          ...(state.lastCvAnalysis?.ui || {}),
          statusLine: typeof statusLine === "string" ? statusLine : "",
        },
      },
    })),
  setError: (cvAnalysisError) =>
    set((state) => ({
      lastCvAnalysis: {
        ...emptyCvAnalysis(),
        ...(state.lastCvAnalysis || {}),
        data: {
          ...emptyCvAnalysis().data,
          ...(state.lastCvAnalysis?.data || {}),
          cvAnalysisError,
        },
      },
    })),
  setVideoCatalog: (videoCatalogItems) =>
    set((state) => ({
      lastCvAnalysis: {
        ...emptyCvAnalysis(),
        ...(state.lastCvAnalysis || {}),
        catalog: {
          ...emptyCvAnalysis().catalog,
          ...(state.lastCvAnalysis?.catalog || {}),
          videoCatalogItems: Array.isArray(videoCatalogItems) ? videoCatalogItems : [],
        },
      },
    })),
  setSelectedVideoPaths: (selectedVideoPaths) =>
    set((state) => ({
      lastCvAnalysis: {
        ...emptyCvAnalysis(),
        ...(state.lastCvAnalysis || {}),
        ui: {
          ...emptyCvAnalysis().ui,
          ...(state.lastCvAnalysis?.ui || {}),
          selectedVideoPaths: Array.isArray(selectedVideoPaths) ? selectedVideoPaths : [],
        },
      },
    })),
  setThumbStripMode: (thumbStripMode) =>
    set((state) => ({
      lastCvAnalysis: {
        ...emptyCvAnalysis(),
        ...(state.lastCvAnalysis || {}),
        ui: {
          ...emptyCvAnalysis().ui,
          ...(state.lastCvAnalysis?.ui || {}),
          thumbStripMode: thumbStripMode === "perVideo" ? "perVideo" : "combined",
        },
      },
    })),
  resetCvTransientCatalog: () =>
    set((state) => ({
      lastCvAnalysis: {
        ...emptyCvAnalysis(),
        ...(state.lastCvAnalysis || {}),
        catalog: {
          ...emptyCvAnalysis().catalog,
          ...(state.lastCvAnalysis?.catalog || {}),
          manualCenters: {},
          manualPolylines: {},
        },
      },
    })),
  setManualCenters: (manualCenters) =>
    set((state) => ({
      lastCvAnalysis: {
        ...emptyCvAnalysis(),
        ...(state.lastCvAnalysis || {}),
        catalog: {
          ...emptyCvAnalysis().catalog,
          ...(state.lastCvAnalysis?.catalog || {}),
          manualCenters:
            manualCenters && typeof manualCenters === "object" && !Array.isArray(manualCenters)
              ? manualCenters
              : {},
        },
      },
    })),
  setManualPolylines: (manualPolylines) =>
    set((state) => ({
      lastCvAnalysis: {
        ...emptyCvAnalysis(),
        ...(state.lastCvAnalysis || {}),
        catalog: {
          ...emptyCvAnalysis().catalog,
          ...(state.lastCvAnalysis?.catalog || {}),
          manualPolylines:
            manualPolylines && typeof manualPolylines === "object" && !Array.isArray(manualPolylines)
              ? manualPolylines
              : {},
        },
      },
    })),
  setArucoResultByFrame: (arucoResultByFrame) =>
    set((state) => ({
      lastCvAnalysis: {
        ...emptyCvAnalysis(),
        ...(state.lastCvAnalysis || {}),
        data: {
          ...emptyCvAnalysis().data,
          ...(state.lastCvAnalysis?.data || {}),
          arucoResultByFrame:
            arucoResultByFrame && typeof arucoResultByFrame === "object" && !Array.isArray(arucoResultByFrame)
              ? arucoResultByFrame
              : {},
        },
      },
    })),
  setArucoVideoSampleResult: (arucoVideoSampleResult) =>
    set((state) => ({
      lastCvAnalysis: {
        ...emptyCvAnalysis(),
        ...(state.lastCvAnalysis || {}),
        data: {
          ...emptyCvAnalysis().data,
          ...(state.lastCvAnalysis?.data || {}),
          arucoVideoSampleResult,
        },
      },
    })),

  setCvAnalysisStatus: (cvAnalysisStatus) =>
    set((state) => ({
      lastCvAnalysis: {
        ...emptyCvAnalysis(),
        ...(state.lastCvAnalysis || {}),
        data: {
          ...emptyCvAnalysis().data,
          ...(state.lastCvAnalysis?.data || {}),
          cvAnalysisStatus,
        },
      },
    })),
  setCvAnalysisError: (cvAnalysisError) =>
    set((state) => ({
      lastCvAnalysis: {
        ...emptyCvAnalysis(),
        ...(state.lastCvAnalysis || {}),
        data: {
          ...emptyCvAnalysis().data,
          ...(state.lastCvAnalysis?.data || {}),
          cvAnalysisError,
        },
      },
    })),

  setActiveFrameIdx: (activeFrameIdx) => {
    const rawNext =
      typeof activeFrameIdx === "function"
        ? activeFrameIdx(get().lastCvAnalysis?.ui?.activeFrameIdx ?? 0)
        : activeFrameIdx;
    set({
      lastCvAnalysis: {
        ...emptyCvAnalysis(),
        ...(get().lastCvAnalysis || {}),
        ui: {
          ...emptyCvAnalysis().ui,
          ...(get().lastCvAnalysis?.ui || {}),
          activeFrameIdx: Number.isFinite(Number(rawNext)) ? Math.max(0, Math.trunc(Number(rawNext))) : 0,
        },
      },
    });
  },

  setImportDraft: (importDraft) => set({ importDraft }),

  setCvAnalysisJob: (patch) =>
    set((state) => ({
      cvAnalysisJob: {
        ...defaultCvAnalysisJob(),
        ...(state.cvAnalysisJob || {}),
        ...(patch && typeof patch === "object" ? patch : {}),
      },
    })),

  resetCvAnalysisJob: () => set({ cvAnalysisJob: defaultCvAnalysisJob() }),

  /**
   * События из Rust (`cv-analysis-progress`). channel === cv-progress, schemaVersion === 1.
   */
  applyCvAnalysisProgressEvent: (payload) => {
    if (!payload || typeof payload !== "object") return;
    if (payload.channel !== "cv-progress") return;

    const status = payload.status;
    const isDev = typeof import.meta !== "undefined" && import.meta.env?.DEV;
    if (isDev) {
      const rid = payload.runId;
      if (
        (status === "completed" || status === "failed") &&
        (rid == null || (typeof rid === "string" && !rid.trim()))
      ) {
        console.warn("[floorviz] cv-analysis-progress: финал без runId", payload);
      } else if (
        status === "running" &&
        (rid == null || (typeof rid === "string" && !rid.trim())) &&
        !(get().cvAnalysisJob?.runId)
      ) {
        console.warn("[floorviz] cv-analysis-progress: running без runId и без job.runId", payload);
      }
    }
    const now = Date.now();
    const prevJob = { ...defaultCvAnalysisJob(), ...(get().cvAnalysisJob || {}) };

    if (
      prevJob.phase === "running" &&
      prevJob.runId &&
      payload.runId &&
      typeof payload.runId === "string" &&
      payload.runId !== prevJob.runId
    ) {
      if (isDev) {
        console.warn("[floorviz] cv-analysis-progress: игнор (runId ≠ job.runId)", {
          prevRunId: prevJob.runId,
          payloadRunId: payload.runId,
          status,
        });
      }
      return;
    }

    const jobSlice = {
      runId:
        typeof payload.runId === "string" && payload.runId.trim()
          ? payload.runId.trim()
          : prevJob.runId,
      outDir:
        typeof payload.outDir === "string" && payload.outDir.length
          ? payload.outDir
          : prevJob.outDir,
      progress:
        payload.progress && typeof payload.progress === "object" ? payload.progress : prevJob.progress,
      message: typeof payload.message === "string" ? payload.message : prevJob.message,
      stage: typeof payload.stage === "string" ? payload.stage : prevJob.stage,
      lastEventMs: now,
      exitCode: payload.exitCode != null ? payload.exitCode : null,
      error: payload.error && typeof payload.error === "object" ? payload.error : null,
      stderrTail: typeof payload.stderrTail === "string" ? payload.stderrTail : null,
      jobKind: prevJob.jobKind ?? null,
    };

    if (status === "completed") {
      const frames = Array.isArray(payload.frames) ? payload.frames : [];
      set((state) => {
        const prev = { ...emptyCvAnalysis(), ...(state.lastCvAnalysis || {}) };
        const statusLine = frames.length
          ? `Анализ завершён • кадров: ${frames.length}`
          : "Анализ завершён, но кадры не были созданы.";
        return {
          cvAnalysisJob: { ...defaultCvAnalysisJob(), ...jobSlice, phase: "completed" },
          lastCvAnalysis: {
            ...prev,
            data: {
              ...emptyCvAnalysis().data,
              ...prev.data,
              frames,
              runId: typeof payload.runId === "string" ? payload.runId : prev.data?.runId ?? null,
              outDir: typeof payload.outDir === "string" ? payload.outDir : prev.data?.outDir ?? "",
              cvAnalysisStatus: "ready",
              cvAnalysisError: null,
            },
            ui: {
              ...emptyCvAnalysis().ui,
              ...prev.ui,
              statusLine,
            },
          },
          activeRunId:
            typeof payload.runId === "string" && payload.runId.trim()
              ? payload.runId.trim()
              : state.activeRunId,
        };
      });
      return;
    }

    if (status === "failed") {
      const msg =
        (payload.error && typeof payload.error.message === "string" && payload.error.message) ||
        (typeof payload.message === "string" && payload.message) ||
        "Ошибка анализа";
      set((state) => {
        const prev = { ...emptyCvAnalysis(), ...(state.lastCvAnalysis || {}) };
        return {
          cvAnalysisJob: { ...defaultCvAnalysisJob(), ...jobSlice, phase: "failed" },
          lastCvAnalysis: {
            ...prev,
            data: {
              ...emptyCvAnalysis().data,
              ...prev.data,
              frames: [],
              outDir: "",
              lastAnalyzeVideoPaths: [],
              cvAnalysisStatus: "error",
              cvAnalysisError: msg,
            },
            ui: {
              ...emptyCvAnalysis().ui,
              ...prev.ui,
              statusLine: `Ошибка анализа: ${msg}`,
            },
          },
          activeRunId: null,
        };
      });
      return;
    }

    set((state) => {
      const nextJob = {
        ...defaultCvAnalysisJob(),
        ...(state.cvAnalysisJob || {}),
        ...jobSlice,
        phase: "running",
      };
      if (!state.lastCvAnalysis) {
        return { cvAnalysisJob: nextJob };
      }
      return {
        cvAnalysisJob: nextJob,
        lastCvAnalysis: {
          ...emptyCvAnalysis(),
          ...state.lastCvAnalysis,
          ui: {
            ...emptyCvAnalysis().ui,
            ...state.lastCvAnalysis.ui,
            ...(typeof payload.message === "string" && payload.message
              ? { statusLine: payload.message }
              : {}),
          },
        },
      };
    });
  },

  patchImportDraft: (patchOrFn) =>
    set((state) => {
      const base = { ...defaultImportDraft(), ...(state.importDraft || {}) };
      const patch = typeof patchOrFn === "function" ? patchOrFn(base) : patchOrFn;
      return { importDraft: { ...base, ...patch } };
    }),

  setImportStatus: (importStatus) => set({ importStatus }),

  /** Сброс сессии (при «Новый проект» и т.п.). Путь к файлу проекта не трогаем здесь. */
  resetWorkspace: () =>
    set({
      cvRunList: [],
      cvRunListStatus: "idle",
      cvRunListError: null,
      cvRunListMessage: null,
      activeRunId: null,
      lastCvAnalysis: null,
      importDraft: null,
      importStatus: "idle",
      cvAnalysisJob: defaultCvAnalysisJob(),
    }),
}));
