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
  const { project, grid, patchProject, error, savedProjects, savedProjectId } = projectState;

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
  const onSelectSavedProject = (id) =>
    projectState.handleSelectSavedProject(id, setWorkspaceTab, viz.setHover);
  const onComputeSupportingPlane = () =>
    solver.handleComputeSupportingPlane(
      solver.gridWithOffset ?? grid,
      viz.effectiveInvertZ ? -1 : 1
    );

  return (
    <div className="app">
      <div className="workspaceTabs">
        <div className="workspaceTabGroup">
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
        </div>

        <div className="workspaceProjectBar">
          <label className="workspaceProjectBarLabel">
            <span className="workspaceProjectBarLabelText">Проекты</span>
            <select
              className="workspaceProjectSelect"
              value={savedProjectId}
              onChange={(e) => onSelectSavedProject(e.target.value)}
              title="Недавние пути к файлам .json"
            >
              <option value="">— файл не выбран —</option>
              {savedProjects.map((item) => (
                <option key={item.id} value={item.id}>
                  {item.name}
                </option>
              ))}
            </select>
          </label>
          <div className="workspaceProjectActions">
            <button type="button" className="actionBtn actionBtn--ghost workspaceProjBtn" onClick={onNewProject}>
              Новый
            </button>
            <button type="button" className="actionBtn actionBtn--ghost workspaceProjBtn" onClick={onOpenProject}>
              Открыть
            </button>
            <button
              type="button"
              className="actionBtn actionBtn--ghost workspaceProjBtn"
              onClick={() => {
                void projectState.handleSaveProject();
              }}
            >
              Сохранить
            </button>
            <button
              type="button"
              className="actionBtn actionBtn--ghost workspaceProjBtn"
              disabled={!savedProjectId}
              title="Убрать выбранный путь из списка (файл на диске не удаляется)"
              onClick={() => projectState.handleDeleteSavedProject(savedProjectId)}
            >
              Убрать из списка
            </button>
          </div>
        </div>

        <button
          type="button"
          className="workspaceReloadBtn"
          onClick={() => window.location.reload()}
          title="Перезагрузить интерфейс (Ctrl+Shift+R)"
        >
          Обновить
        </button>
      </div>

      {error ? <div className="error workspaceGlobalError">{error}</div> : null}

      {workspaceTab === "cv" && (
        <CVTab />
      )}

      {workspaceTab === "data" && (
        <ProjectEditor
          project={project}
          onProjectNameChange={(name) => patchProject((prev) => ({ ...prev, name }))}
          onSurfaceChange={projectState.handleSurfaceChange}
          onZUnitsChange={(zUnits) => patchProject((prev) => ({ ...prev, zUnits }))}
          onImportCvManifestRows={projectState.handleImportCvManifestRows}
          onUpdateImportDraft={projectState.handleUpdateImportDraft}
          onApplyImportDraft={projectState.handleApplyImportDraft}
          onApplyGlobalFormToDraftSources={projectState.handleApplyGlobalFormToDraftSources}
          onResetGlobalImportForm={projectState.handleResetGlobalImportForm}
          onRecalculateAppliedImportSources={projectState.handleRecalculateAppliedImportSources}
          onRevokeImportDraft={projectState.handleRevokeImportDraft}
          onDeleteImportSource={projectState.handleDeleteImportSource}
        />
      )}

      {workspaceTab === "visualization" && (
        <VisualizationTab
          project={project}
          grid={grid}
          patchProject={patchProject}
          solver={solver}
          viz={viz}
          onComputeSupportingPlane={onComputeSupportingPlane}
        />
      )}
    </div>
  );
}
