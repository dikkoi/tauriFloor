import { create } from "zustand";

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

  // Выбранный run между вкладками.
  activeRunId: null,

  // Сессия CV (структурирована на data/ui/catalog).
  lastCvAnalysis: null,

  // Импорт (только пользовательский ввод), без UI-сообщений.
  importDraft: null,
  importStatus: "idle",

  setCurrentProjectPath: (currentProjectPath) =>
    set({
      currentProjectPath:
        typeof currentProjectPath === "string" ? currentProjectPath.trim() : "",
    }),

  setCvRunList: (cvRunList) => set({ cvRunList: Array.isArray(cvRunList) ? cvRunList : [] }),
  setCvRunListStatus: (cvRunListStatus) => set({ cvRunListStatus }),
  setCvRunListError: (cvRunListError) => set({ cvRunListError }),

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
      activeRunId: null,
      lastCvAnalysis: null,
      importDraft: null,
      importStatus: "idle",
    }),
}));
