/**
 * App: root layout, tabs, project + visualization.
 * Uses useProject(), useVizState(), useSolver(); delegates UI to Editor and VisualizationTab.
 */
import React, { useState, useEffect } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { useProject } from "@/hooks/useProject";
import { useWorkspaceStore } from "@/stores/workspaceStore";
import { useVizState } from "@/hooks/useVizState";
import { useSolver } from "@/hooks/useSolver";
import { ProjectEditor } from "@/components/Editor";
import { VisualizationTab } from "@/components/VisualizationTab";
import { CVTab } from "@/components/CVTab";

export default function App() {
  const [workspaceTab, setWorkspaceTab] = useState("cv");

  const projectState = useProject();
  const { project, grid, patchProject, error, importSummary, savedProjects, savedProjectId } =
    projectState;

  const viz = useVizState();
  const solver = useSolver(
    project,
    grid,
    viz.effectiveInvertZ,
    viz.effectiveInvertDelta,
    viz.criticalThreshold
  );

  useEffect(() => {
    viz.setColorScaleAbs((v) => Math.min(solver.colorScaleLimit, Math.max(v, 0.1)));
  }, [solver.colorScaleLimit]);

  useEffect(() => {
    const onKeyDown = (e) => {
      if (e.ctrlKey && e.shiftKey && (e.key === "R" || e.key === "r")) {
        e.preventDefault();
        window.location.reload();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  /** Глобально: прогресс CV-анализа (async job + Tauri emit), не теряется при смене вкладок. */
  useEffect(() => {
    let cancelled = false;
    let unlisten;
    listen("cv-analysis-progress", (event) => {
      useWorkspaceStore.getState().applyCvAnalysisProgressEvent(event.payload);
    })
      .then((fn) => {
        if (cancelled) {
          fn();
          return;
        }
        unlisten = fn;
      })
      .catch((err) => {
        if (import.meta.env.DEV) {
          console.warn("[floorviz] listen(cv-analysis-progress) failed", err);
        }
      });
    return () => {
      cancelled = true;
      if (typeof unlisten === "function") unlisten();
    };
  }, []);

  /** DEV: папки прогона без manifest — возможный обрыв при перезагрузке UI во время анализа. */
  useEffect(() => {
    if (!import.meta.env.DEV) return;
    invoke("list_cv_incomplete_runs")
      .then((rows) => {
        if (Array.isArray(rows) && rows.length > 0) {
          console.info(
            "[floorviz] CV: каталоги без analysis_manifest.json (проверьте при обрыве анализа):",
            rows
          );
        }
      })
      .catch(() => {});
  }, []);

  const onNewProject = () => projectState.handleNewProject(setWorkspaceTab, viz.setHover);
  const onOpenProject = () =>
    projectState.handleOpenProject(setWorkspaceTab, viz.setHover);
  const onLoadSavedProject = () =>
    projectState.handleLoadSavedProject(savedProjectId, setWorkspaceTab, viz.setHover);
  const onSelectSavedProject = (id) =>
    projectState.handleSelectSavedProject(id, setWorkspaceTab, viz.setHover);
  const onImportCsv = async (file) => {
    await projectState.handleImportCsv(file);
    viz.setHeightExag(project.zUnits === "cm" ? 5 : 1);
  };
  const onComputeSupportingPlane = () =>
    solver.handleComputeSupportingPlane(
      solver.gridWithOffset ?? grid,
      viz.effectiveInvertZ ? -1 : 1
    );

  return (
    <div className="app">
      <div className="workspaceTabs">
        <button
          type="button"
          className={workspaceTab === "cv" ? "workspaceTab workspaceTab--active" : "workspaceTab"}
          onClick={() => setWorkspaceTab("cv")}
        >
          CV
        </button>
        <button
          type="button"
          className={workspaceTab === "data" ? "workspaceTab workspaceTab--active" : "workspaceTab"}
          onClick={() => setWorkspaceTab("data")}
        >
          Данные
        </button>
        <button
          type="button"
          className={
            workspaceTab === "visualization" ? "workspaceTab workspaceTab--active" : "workspaceTab"
          }
          onClick={() => setWorkspaceTab("visualization")}
        >
          Визуализация
        </button>
        <button
          type="button"
          className="workspaceReloadBtn"
          onClick={() => window.location.reload()}
          title="Перезагрузить интерфейс (Ctrl+Shift+R)"
        >
          Обновить
        </button>
      </div>

      {workspaceTab === "cv" && (
        <CVTab />
      )}

      {workspaceTab === "data" && (
        <ProjectEditor
          project={project}
          onNewProject={onNewProject}
          onSaveProject={projectState.handleSaveProject}
          onOpenProject={onOpenProject}
          onLoadSavedProject={onLoadSavedProject}
          onDeleteSavedProject={() => projectState.handleDeleteSavedProject(savedProjectId)}
          savedProjects={savedProjects}
          savedProjectId={savedProjectId}
          onSavedProjectSelect={onSelectSavedProject}
          onProjectNameChange={(name) => patchProject((prev) => ({ ...prev, name }))}
          onMediaFolderChange={(mediaFolder) => patchProject((prev) => ({ ...prev, mediaFolder }))}
          onSurfaceChange={projectState.handleSurfaceChange}
          onZUnitsChange={(zUnits) => patchProject((prev) => ({ ...prev, zUnits }))}
          onImportCsv={onImportCsv}
          onImportCvManifestRows={projectState.handleImportCvManifestRows}
          importSummary={importSummary}
          onUpdateImportDraft={projectState.handleUpdateImportDraft}
          onApplyImportDraft={projectState.handleApplyImportDraft}
          onRevokeImportDraft={projectState.handleRevokeImportDraft}
          onDeleteImportSource={projectState.handleDeleteImportSource}
        />
      )}

      {workspaceTab === "visualization" && (
        <VisualizationTab
          project={project}
          grid={grid}
          error={error}
          patchProject={patchProject}
          solver={solver}
          viz={viz}
          onComputeSupportingPlane={onComputeSupportingPlane}
        />
      )}
    </div>
  );
}
