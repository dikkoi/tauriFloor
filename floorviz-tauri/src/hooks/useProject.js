/**
 * Hook: project state, persistence, import, grid.
 *
 * Owns: project, error, importSummary, savedProjects, savedProjectId.
 * Returns: project, patchProject (safe fields only), grid, and all project/source handlers.
 */

import { useState, useMemo, useEffect, useCallback } from "react";
import { invoke } from "@tauri-apps/api/core";
import { open as openDialog, save as saveDialog } from "@tauri-apps/plugin-dialog";
import { useWorkspaceStore } from "@/stores/workspaceStore";
import {
  makeProject,
  makeProjectSource,
  addSourceToProject,
  normalizeProjectSource,
  normalizeProjectSchema,
  rebuildProjectPointsFromSources,
  buildGridFromProject,
  transformGridPoints,
  countFiniteGridPoints,
  getAxisStep,
  inferDraftFromAppliedPoints,
  normalizeStartCorner,
  normalizeFillMode,
  parseGridFromCsv,
} from "@/logic";

const PROJECT_SNAPSHOT_KEY = "floorviz_project_v1";
const PROJECT_RECENTS_KEY = "floorviz_project_recent_paths_v1";

function normalizeProjectPath(pathLike) {
  return typeof pathLike === "string" && pathLike.trim() ? pathLike.trim() : "";
}

/**
 * Общее применение raw draft к источнику (одиночное «Применить» и массовый пересчёт applied).
 * Возвращает следующий project или ошибку без вызова setImportSummary.
 */
function applyImportDraftFromRawDraft(prev, sourceId, rawDraft) {
  const source = prev.sources.find((item) => item.id === sourceId);
  if (!source) {
    return { ok: false, error: "Источник не найден.", project: prev };
  }

  const draft = rawDraft && typeof rawDraft === "object" ? rawDraft : {};
  const defaultStep = Math.max(0.1, Number(prev.surface?.gridStepCm) || 5);
  const snappedStep = (() => {
    const raw = Number(draft.step);
    if (!Number.isFinite(raw)) return defaultStep;
    const snapped = Math.round(raw / defaultStep) * defaultStep;
    return Math.max(defaultStep, Number(snapped.toFixed(6)));
  })();

  const resolvedDraft = {
    startX: Number.isFinite(Number(draft.startX)) ? Number(draft.startX) : 0,
    startY: Number.isFinite(Number(draft.startY)) ? Number(draft.startY) : 0,
    step: snappedStep,
    startCorner: normalizeStartCorner(draft.startCorner),
    fillMode: normalizeFillMode(draft.fillMode, draft.axis),
  };

  const sourceDataGrid =
    source.grid || (source.data && typeof source.data === "object" ? source.data.grid : null);
  const hasGrid = Boolean(
    sourceDataGrid?.xs?.length && sourceDataGrid?.ys?.length && Array.isArray(sourceDataGrid?.z)
  );
  const hasRevokedSnapshot = Array.isArray(source.revokedPoints) && source.revokedPoints.length > 0;

  if (!hasGrid && !hasRevokedSnapshot) {
    return {
      ok: false,
      error:
        "Не удалось применить " +
        (source.name || sourceId) +
        ": у источника нет исходной сетки/снимка точек.",
      project: prev,
    };
  }

  let sourceGridForApply = sourceDataGrid;
  if (!hasGrid && hasRevokedSnapshot) {
    const points = source.revokedPoints.filter(
      (pt) => Number.isFinite(pt?.x) && Number.isFinite(pt?.y) && Number.isFinite(pt?.z)
    );
    const xs = [...new Set(points.map((pt) => pt.x))].sort((a, b) => a - b);
    const ys = [...new Set(points.map((pt) => pt.y))].sort((a, b) => a - b);
    const map = new Map(points.map((pt) => [`${pt.x}|${pt.y}`, pt.z]));
    const z = ys.map((y) => xs.map((x) => map.get(`${x}|${y}`) ?? NaN));
    sourceGridForApply = { xs, ys, z };
  }

  const nextPoints = transformGridPoints(sourceGridForApply, sourceId, resolvedDraft);
  const appliedDraft = { ...resolvedDraft };

  const summaryLine =
    "Применен " +
    (source.name || sourceId) +
    ": " +
    nextPoints.length +
    " точек, шаг " +
    resolvedDraft.step +
    " см, X0=" +
    resolvedDraft.startX +
    ", Y0=" +
    resolvedDraft.startY +
    (hasGrid ? "." : ". (Восстановлено из снимка точек.)");

  const next = {
    ...prev,
    sources: prev.sources.map((item) =>
      item.id === sourceId
        ? normalizeProjectSource({
            ...item,
            kind: item.kind || "csv",
            status: "applied",
            draftDirty: false,
            draft: appliedDraft,
            appliedDraft,
            revokedPoints: item.revokedPoints,
            projectPoints: nextPoints,
            data:
              item.data && typeof item.data === "object"
                ? { ...item.data, grid: sourceGridForApply }
                : { grid: sourceGridForApply },
            updatedAt: new Date().toISOString(),
          })
        : item
    ),
    updatedAt: new Date().toISOString(),
  };
  return { ok: true, project: rebuildProjectPointsFromSources(next), summaryLine };
}

function seedGlobalImportFormAfterProjectOpen(project) {
  const gridStep = Math.max(0.1, Number(project?.surface?.gridStepCm) || 5);
  useWorkspaceStore.getState().patchImportDraft({
    globalImportForm: {
      step: gridStep,
      startCorner: "TL",
      fillMode: "rows",
    },
  });
}

export function useProject() {
  const setCurrentProjectPath = useWorkspaceStore((state) => state.setCurrentProjectPath);
  const [project, setProject] = useState(() => makeProject());
  const [error, setError] = useState("");
  const [importSummary, setImportSummary] = useState("CSV еще не импортировался.");
  const [savedProjects, setSavedProjects] = useState([]);
  const [savedProjectId, setSavedProjectId] = useState("");

  useEffect(() => {
    try {
      const raw = localStorage.getItem(PROJECT_SNAPSHOT_KEY);
      if (!raw) return;
      const parsed = JSON.parse(raw);
      setProject(normalizeProjectSchema(parsed));
    } catch (e) {
      setError(`Не удалось загрузить проект: ${String(e?.message ?? e)}`);
    }
  }, []);

  useEffect(() => {
    let normalized;
    try {
      normalized = normalizeProjectSchema(project);
    } catch (e) {
      setError(`Не удалось сохранить проект: ${String(e?.message ?? e)}`);
      return;
    }
    try {
      localStorage.setItem(PROJECT_SNAPSHOT_KEY, JSON.stringify(normalized));
    } catch {
      // ignore storage quota issues
    }
  }, [project]);

  const readRecentProjectPaths = useCallback(() => {
    try {
      const raw = localStorage.getItem(PROJECT_RECENTS_KEY);
      if (!raw) return [];
      const parsed = JSON.parse(raw);
      if (!Array.isArray(parsed)) return [];
      return parsed.map((value) => normalizeProjectPath(value)).filter(Boolean);
    } catch {
      return [];
    }
  }, []);

  const writeRecentProjectPaths = useCallback((paths) => {
    const normalized = Array.from(
      new Set((Array.isArray(paths) ? paths : []).map((value) => normalizeProjectPath(value)).filter(Boolean))
    ).slice(0, 20);
    localStorage.setItem(PROJECT_RECENTS_KEY, JSON.stringify(normalized));
    return normalized;
  }, []);

  const refreshSavedProjects = useCallback(() => {
    const items = readRecentProjectPaths().map((path) => {
      const base = path.split(/[/\\]/).pop() || path;
      return { id: path, name: base, path };
    });
    setSavedProjects(items);
    setSavedProjectId((prev) =>
      items.some((item) => item.id === prev) ? prev : items[0]?.id || ""
    );
  }, [readRecentProjectPaths]);

  useEffect(() => {
    refreshSavedProjects();
  }, [refreshSavedProjects]);

  const grid = useMemo(() => buildGridFromProject(project), [project]);

  const patchProject = useCallback((recipe) => {
    setProject((prev) => {
      const next = recipe(prev);
      // sources/points are canonicalized by dedicated source handlers only.
      // Guard against accidental direct writes through generic patchProject.
      return {
        ...next,
        sources: prev.sources,
        points: prev.points,
        updatedAt: new Date().toISOString(),
      };
    });
  }, []);

  const handleNewProject = useCallback(
    (setWorkspaceTab, setHover) => {
      setError("");
      if (setHover) setHover(null);
      setImportSummary("CSV еще не импортировался.");
      useWorkspaceStore.getState().resetWorkspace();
      setCurrentProjectPath("");
      const fresh = makeProject("Новый проект");
      setProject(fresh);
      setSavedProjectId(fresh.id);
      if (setWorkspaceTab) setWorkspaceTab("data");
    },
    [setCurrentProjectPath]
  );

  const handleSaveProject = useCallback(async () => {
    setError("");
    try {
      const picked = await saveDialog({
        title: "Сохранить проект",
        filters: [{ name: "Floorviz Project", extensions: ["json"] }],
        defaultPath: `${project.name || "project"}.json`,
      });
      const targetPath = typeof picked === "string" ? picked.trim() : "";
      if (!targetPath) {
        setImportSummary("Сохранение отменено.");
        return;
      }

      let payload;
      setProject((prev) => {
        const rebuilt = rebuildProjectPointsFromSources(
          { ...prev, updatedAt: new Date().toISOString() },
          { preserveOrphanLegacyPoints: true }
        );
        payload = normalizeProjectSchema(rebuilt);
        return payload;
      });

      if (payload == null) {
        setError("Не удалось подготовить данные проекта для сохранения.");
        return;
      }

      await invoke("save_project_file", { path: targetPath, project: payload });

      const current = readRecentProjectPaths();
      const next = writeRecentProjectPaths([targetPath, ...current]);
      setSavedProjects(next.map((path) => ({ id: path, path, name: path.split(/[/\\]/).pop() || path })));
      setSavedProjectId(targetPath);
      setCurrentProjectPath(targetPath);
      setImportSummary(`Проект сохранен: ${targetPath}`);
    } catch (e) {
      setError(`Не удалось сохранить проект: ${String(e?.message ?? e)}`);
    }
  }, [project.name, readRecentProjectPaths, setCurrentProjectPath, writeRecentProjectPaths]);

  const handleOpenProject = useCallback(
    async (setWorkspaceTab, setHover) => {
      setError("");
      try {
        const selected = await openDialog({
          title: "Открыть проект",
          multiple: false,
          filters: [{ name: "Floorviz Project", extensions: ["json"] }],
        });
        const selectedPath = typeof selected === "string" ? selected : "";
        if (!selectedPath) return;
        const raw = await invoke("load_project_file", { path: selectedPath });
        const opened = normalizeProjectSchema(raw);
        useWorkspaceStore.getState().resetWorkspace();
        setProject(opened);
        seedGlobalImportFormAfterProjectOpen(opened);
        void useWorkspaceStore.getState().refreshCvRunList();
        const current = readRecentProjectPaths();
        const next = writeRecentProjectPaths([selectedPath, ...current]);
        setSavedProjects(next.map((path) => ({ id: path, path, name: path.split(/[/\\]/).pop() || path })));
        setSavedProjectId(selectedPath);
        setCurrentProjectPath(selectedPath);
        if (setWorkspaceTab) setWorkspaceTab("data");
        if (setHover) setHover(null);
      } catch (e) {
        setError(`Не удалось открыть проект: ${String(e?.message ?? e)}`);
      }
    },
    [readRecentProjectPaths, setCurrentProjectPath, writeRecentProjectPaths]
  );

  const handleLoadSavedProject = useCallback(
    async (savedProjectIdVal, setWorkspaceTab, setHover) => {
      if (!savedProjectIdVal) return;
      try {
        const raw = await invoke("load_project_file", { path: savedProjectIdVal });
        const opened = normalizeProjectSchema(raw);
        useWorkspaceStore.getState().resetWorkspace();
        setProject(opened);
        seedGlobalImportFormAfterProjectOpen(opened);
        void useWorkspaceStore.getState().refreshCvRunList();
        const current = readRecentProjectPaths();
        const next = writeRecentProjectPaths([savedProjectIdVal, ...current]);
        setSavedProjects(next.map((path) => ({ id: path, path, name: path.split(/[/\\]/).pop() || path })));
        setCurrentProjectPath(savedProjectIdVal);
        if (setWorkspaceTab) setWorkspaceTab("data");
        if (setHover) setHover(null);
      } catch (e) {
        setError(`Не удалось загрузить проект: ${String(e?.message ?? e)}`);
      }
    },
    [readRecentProjectPaths, setCurrentProjectPath, writeRecentProjectPaths]
  );

  const handleSelectSavedProject = useCallback(
    async (id, setWorkspaceTab, setHover) => {
      setSavedProjectId(id);
      if (!id) return;
      try {
        const raw = await invoke("load_project_file", { path: id });
        const opened = normalizeProjectSchema(raw);
        useWorkspaceStore.getState().resetWorkspace();
        setProject(opened);
        seedGlobalImportFormAfterProjectOpen(opened);
        void useWorkspaceStore.getState().refreshCvRunList();
        const current = readRecentProjectPaths();
        const next = writeRecentProjectPaths([id, ...current]);
        setSavedProjects(next.map((path) => ({ id: path, path, name: path.split(/[/\\]/).pop() || path })));
        setCurrentProjectPath(id);
        if (setWorkspaceTab) setWorkspaceTab("data");
        if (setHover) setHover(null);
      } catch (e) {
        setError(`Не удалось загрузить проект: ${String(e?.message ?? e)}`);
      }
    },
    [readRecentProjectPaths, setCurrentProjectPath, writeRecentProjectPaths]
  );

  const handleDeleteSavedProject = useCallback(
    (savedProjectIdVal) => {
      if (!savedProjectIdVal) return;
      const next = readRecentProjectPaths().filter((path) => path !== savedProjectIdVal);
      writeRecentProjectPaths(next);
      setSavedProjects(next.map((path) => ({ id: path, path, name: path.split(/[/\\]/).pop() || path })));
      setSavedProjectId((prev) => {
        if (prev !== savedProjectIdVal) return prev;
        const fallbackPath = next[0] || "";
        setCurrentProjectPath(fallbackPath);
        return fallbackPath;
      });
    },
    [readRecentProjectPaths, setCurrentProjectPath, writeRecentProjectPaths]
  );

  const handleSurfaceChange = useCallback((field, value) => {
    setProject((prev) => ({
      ...prev,
      surface: {
        ...prev.surface,
        [field]: field === "coverageMode" ? value : Math.max(0, Number(value) || 0),
      },
      updatedAt: new Date().toISOString(),
    }));
  }, []);

  const handleUpdateImportDraft = useCallback((sourceId, draftPatch) => {
    setProject((prev) => {
      const next = {
        ...prev,
        sources: prev.sources.map((source) =>
          source.id === sourceId
            ? normalizeProjectSource({
                ...source,
                draft: { ...source.draft, ...draftPatch },
                draftDirty: true,
                status: "draft",
                updatedAt: new Date().toISOString(),
              })
            : source
        ),
        updatedAt: new Date().toISOString(),
      };
      return rebuildProjectPointsFromSources(next);
    });
  }, []);

  const handleApplyImportDraft = useCallback((sourceId) => {
    setProject((prev) => {
      const source = prev.sources.find((item) => item.id === sourceId);
      const draft = source?.draft || {};
      const res = applyImportDraftFromRawDraft(prev, sourceId, draft);
      if (!res.ok) {
        setImportSummary(res.error);
        return prev;
      }
      setImportSummary(res.summaryLine);
      return res.project;
    });
  }, []);

  /**
   * Правило C: записать глобальную форму только в draft-источники (без «Применить» по строкам).
   */
  const handleApplyGlobalFormToDraftSources = useCallback((form) => {
    const patch = {
      step: form.step,
      startCorner: normalizeStartCorner(form.startCorner),
      fillMode: normalizeFillMode(form.fillMode),
    };
    setProject((prev) => {
      const nextSources = prev.sources.map((source) => {
        if (source.status !== "draft") return source;
        return normalizeProjectSource({
          ...source,
          draft: { ...source.draft, ...patch },
          draftDirty: true,
          status: "draft",
          updatedAt: new Date().toISOString(),
        });
      });
      return rebuildProjectPointsFromSources({
        ...prev,
        sources: nextSources,
        updatedAt: new Date().toISOString(),
      });
    });
    setImportSummary(
      "Глобальные настройки (шаг/угол/заполнение) записаны в черновики источников. Чтобы обновить точки в проекте, нажми «Применить» у строки."
    );
  }, []);

  const handleResetGlobalImportForm = useCallback(() => {
    const gridStep = Math.max(0.1, Number(project.surface?.gridStepCm) || 5);
    useWorkspaceStore.getState().patchImportDraft({
      globalImportForm: {
        step: gridStep,
        startCorner: "TL",
        fillMode: "rows",
      },
    });
    setImportSummary("Глобальная форма сброшена к шагу проекта и значениям по умолчанию.");
  }, [project.surface?.gridStepCm]);

  /**
   * Правило F: пересчитать все источники со status === "applied" параметрами текущей глобальной формы.
   */
  const handleRecalculateAppliedImportSources = useCallback((globalForm) => {
    const appliedSources = project.sources.filter((s) => s.status === "applied");
    if (!appliedSources.length) {
      setImportSummary("Нет применённых источников для пересчёта.");
      return;
    }
    const beforeCount = project.points.length;
    const ok = window.confirm(
      `Пересчитать все применённые источники (${appliedSources.length}) с параметрами глобальной формы? Итоговая таблица точек проекта изменится.`
    );
    if (!ok) return;

    setProject((prev) => {
      let next = prev;
      for (const source of prev.sources) {
        if (source.status !== "applied") continue;
        const base = source.appliedDraft || source.draft || {};
        const rawDraft = {
          ...base,
          step: globalForm.step,
          startCorner: normalizeStartCorner(globalForm.startCorner),
          fillMode: normalizeFillMode(globalForm.fillMode),
        };
        const res = applyImportDraftFromRawDraft(next, source.id, rawDraft);
        if (!res.ok) {
          setImportSummary(res.error);
          return prev;
        }
        next = res.project;
      }
      const afterCount = next.points?.length ?? 0;
      setImportSummary(`Пересчёт применённых: было ${beforeCount} точек в проекте, стало ${afterCount}.`);
      return next;
    });
  }, [project]);

  const handleRevokeImportDraft = useCallback((sourceId) => {
    setProject((prev) => {
      const source = prev.sources.find((item) => item.id === sourceId);
      if (!source) return prev;
      const pointsToRevoke = Array.isArray(source.projectPoints)
        ? source.projectPoints
        : prev.points.filter((pt) => pt.sourceId === sourceId);
      const next = {
        ...prev,
        sources: prev.sources.map((item) =>
          item.id === sourceId
            ? normalizeProjectSource({
                ...item,
                draftDirty: true,
                status: "rejected",
                draft:
                  item.draft ||
                  item.appliedDraft ||
                  inferDraftFromAppliedPoints(
                    pointsToRevoke,
                    Math.max(0.1, Number(prev.surface?.gridStepCm) || 5)
                  ),
                revokedPoints: pointsToRevoke.map((pt) => ({ ...pt })),
                projectPoints: [],
                updatedAt: new Date().toISOString(),
              })
            : item
        ),
        updatedAt: new Date().toISOString(),
      };
      return rebuildProjectPointsFromSources(next);
    });
    setImportSummary("Источник отозван: точки удалены из финальной таблицы.");
  }, []);

  const handleDeleteImportSource = useCallback((sourceId) => {
    setProject((prev) => {
      const source = prev.sources.find((item) => item.id === sourceId);
      if (!source) return prev;
      const next = {
        ...prev,
        sources: prev.sources.filter((item) => item.id !== sourceId),
        updatedAt: new Date().toISOString(),
      };
      return rebuildProjectPointsFromSources(next);
    });
    setImportSummary("Источник удален из проекта.");
  }, []);

  const handleImportCsv = useCallback(async (file) => {
    setError("");
    try {
      const csvText = await file.text();
      const parsed = parseGridFromCsv(csvText);
      const sourceId = `src-${Date.now()}`;
      const defaultDraft = {
        startX: Math.min(...parsed.xs),
        startY: Math.min(...parsed.ys),
        step: getAxisStep(parsed.xs),
        startCorner: "TL",
        fillMode: "rows",
      };
      const incomingCount = countFiniteGridPoints(parsed);

      setProject((prev) => {
        const next = addSourceToProject(
          { ...prev, updatedAt: new Date().toISOString() },
          makeProjectSource({
            id: sourceId,
            kind: "csv",
            status: "draft",
            name: file.name,
            origin: {
              fileName: file.name,
              importedAt: new Date().toISOString(),
            },
            meta: {
              points: incomingCount,
              totalPoints: incomingCount,
            },
            data: {
              grid: parsed,
            },
            projectPoints: [],
            importedAt: new Date().toISOString(),
            points: incomingCount,
            totalPoints: incomingCount,
            grid: parsed,
            draft: defaultDraft,
            draftDirty: true,
          })
        );
        return rebuildProjectPointsFromSources(next);
      });

      setImportSummary(
        "Файл " +
          file.name +
          ": загружен в черновик (" +
          incomingCount +
          " точек). Нажми «Применить» в строке источника."
      );
    } catch (e) {
      setError(String(e?.message ?? e));
      setImportSummary("Ошибка импорта: " + String(e?.message ?? e));
    }
  }, []);

  const handleImportCvManifestRows = useCallback((rows, measureType, draftDefaults = {}) => {
    const normalizedRows = Array.isArray(rows) ? rows : [];
    if (!normalizedRows.length) {
      setImportSummary("Импорт CV: нет данных для добавления.");
      return;
    }
    const prepared = normalizedRows.map((row) => {
      const values = Array.isArray(row?.values)
        ? row.values.filter((v) => Number.isFinite(Number(v))).map(Number)
        : [];
      return { row, values };
    });
    const skippedNoValues = prepared.filter((p) => !p.values.length).length;
    const addedSources = prepared.length - skippedNoValues;
    const nowIso = new Date().toISOString();
    setProject((prev) => {
      let next = { ...prev, updatedAt: nowIso };
      prepared.forEach(({ row, values }, idx) => {
        if (!values.length) return;
        const xs = values.map((_, i) => i);
        const ys = [0];
        const grid = { xs, ys, z: [values] };
        const sourceId = `cv-${Date.now()}-${idx}-${Math.floor(Math.random() * 100000)}`;
        const defaultDraft = {
          startX: 0,
          startY: 0,
          step: Number.isFinite(Number(draftDefaults?.step))
            ? Math.max(0.1, Number(draftDefaults.step))
            : Math.max(0.1, Number(prev.surface?.gridStepCm) || 5),
          startCorner: normalizeStartCorner(draftDefaults?.startCorner),
          fillMode: normalizeFillMode(draftDefaults?.fillMode),
        };
        next = addSourceToProject(
          next,
          makeProjectSource({
            id: sourceId,
            kind: "cv_run",
            status: "draft",
            name: row?.name || `CV ${row?.runId || idx}`,
            origin: {
              runId: row?.runId || "",
              importedAt: nowIso,
              measureType: measureType || "",
            },
            meta: {
              points: values.length,
              totalPoints: values.length,
            },
            data: { grid },
            projectPoints: [],
            importedAt: nowIso,
            points: values.length,
            totalPoints: values.length,
            grid,
            draft: defaultDraft,
            draftDirty: true,
          })
        );
      });
      return rebuildProjectPointsFromSources(next);
    });
    const skipPart =
      skippedNoValues > 0
        ? ` Пропущено строк без данных по выбранному типу замера: ${skippedNoValues}.`
        : "";
    setImportSummary(
      `CV импорт: добавлено источников ${addedSources} из ${normalizedRows.length}.${skipPart} Тип замера: ${measureType || "—"}. Настрой координаты и нажми «Применить».`
    );
  }, []);

  return {
    project,
    patchProject,
    grid,
    error,
    setError,
    importSummary,
    setImportSummary,
    savedProjects,
    savedProjectId,
    setSavedProjectId,
    refreshSavedProjects,
    handleNewProject,
    handleSaveProject,
    handleOpenProject,
    handleLoadSavedProject,
    handleSelectSavedProject,
    handleDeleteSavedProject,
    handleSurfaceChange,
    handleImportCsv,
    handleImportCvManifestRows,
    handleUpdateImportDraft,
    handleApplyImportDraft,
    handleApplyGlobalFormToDraftSources,
    handleResetGlobalImportForm,
    handleRecalculateAppliedImportSources,
    handleRevokeImportDraft,
    handleDeleteImportSource,
  };
}
