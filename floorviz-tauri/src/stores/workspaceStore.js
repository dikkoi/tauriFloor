import { create } from "zustand";

const initialJobStatus = {
  phase: "idle",
  message: "",
  updatedAt: 0,
};

export const useWorkspaceStore = create((set, get) => ({
  currentProjectPath: "",
  activeRunId: "",
  activeDraftSourceId: "",
  activeFrameIdx: 0,
  jobStatus: initialJobStatus,

  setCurrentProjectPath: (currentProjectPath) =>
    set({
      currentProjectPath:
        typeof currentProjectPath === "string" ? currentProjectPath.trim() : "",
    }),
  setActiveRunId: (activeRunId) =>
    set({
      activeRunId: typeof activeRunId === "string" ? activeRunId.trim() : "",
    }),
  setActiveDraftSourceId: (activeDraftSourceId) =>
    set({
      activeDraftSourceId:
        typeof activeDraftSourceId === "string" ? activeDraftSourceId.trim() : "",
    }),
  setActiveFrameIdx: (activeFrameIdx) => {
    const rawNext =
      typeof activeFrameIdx === "function" ? activeFrameIdx(get().activeFrameIdx) : activeFrameIdx;
    set({
      activeFrameIdx: Number.isFinite(Number(rawNext))
        ? Math.max(0, Math.trunc(Number(rawNext)))
        : 0,
    });
  },
  setJobStatus: (jobStatus) =>
    set((state) => ({
      jobStatus: {
        ...state.jobStatus,
        ...(jobStatus && typeof jobStatus === "object" ? jobStatus : {}),
        updatedAt: Date.now(),
      },
    })),
  resetWorkspaceStore: () =>
    set({
      currentProjectPath: "",
      activeRunId: "",
      activeDraftSourceId: "",
      activeFrameIdx: 0,
      jobStatus: initialJobStatus,
    }),
}));
