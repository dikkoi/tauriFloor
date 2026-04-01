/**
 * Module: Editor - project data and parameters UI
 *
 * Продуктовые правила глобальной формы «Черновик импорта» (A–F):
 * A — «Обновить» в манифестах только refreshCvRunList, без project.
 * B/C — правка глобальных полей не трогает источники без явных кнопок.
 * D/F — пересчёт applied только по кнопке с confirm, охват v1 = все status===applied.
 * E — шаг черновика ≥ project.surface.gridStepCm; стрелки ±5 (step=5), не ниже шага проекта.
 */
import React, { useEffect, useRef, useState, useMemo, useCallback } from 'react';
import { invoke } from '@tauri-apps/api/core';
import {
  buildGridFromProject,
  countFiniteGridPoints,
  inferDraftFromAppliedPoints,
  normalizeStartCorner,
  normalizeFillMode,
} from '@/logic';
import { useWorkspaceStore } from '@/stores/workspaceStore';

/** Стабильная ссылка для Zustand-селектора: `?? []` внутри селектора даёт новый массив на каждый getSnapshot → infinite loop в React 19. */
const EMPTY_IMPORT_SELECTED_RUN_IDS = Object.freeze([]);

function statusClass(value) {
  return `status status--${value}`;
}

function formatMediaTime(timestamp) {
  if (!Number.isFinite(timestamp)) return '';
  return new Date(timestamp).toLocaleString();
}

export function ProjectEditor({
  project,
  onProjectNameChange,
  onSurfaceChange,
  onZUnitsChange,
  onImportCvManifestRows,
  onUpdateImportDraft,
  onApplyImportDraft,
  onApplyGlobalFormToDraftSources,
  onResetGlobalImportForm,
  onRecalculateAppliedImportSources,
  onRevokeImportDraft,
  onDeleteImportSource,
}) {
  const cvRunList = useWorkspaceStore((s) => s.cvRunList);
  const cvRunListStatus = useWorkspaceStore((s) => s.cvRunListStatus);
  const cvRunListMessage = useWorkspaceStore((s) => s.cvRunListMessage);
  const refreshCvRunList = useWorkspaceStore((s) => s.refreshCvRunList);
  const setActiveRunId = useWorkspaceStore((s) => s.setActiveRunId);
  const patchImportDraft = useWorkspaceStore((s) => s.patchImportDraft);
  const importDraftRaw = useWorkspaceStore((s) => s.importDraft);
  const importStatus = useWorkspaceStore((s) => s.importStatus);
  const setImportStatus = useWorkspaceStore((s) => s.setImportStatus);
  const selectedRunIdsArr = useWorkspaceStore((s) => {
    const ids = s.importDraft?.selectedRunIds;
    return Array.isArray(ids) ? ids : EMPTY_IMPORT_SELECTED_RUN_IDS;
  });
  const importDraftRef = useRef(null);
  const manifestTableWrapRef = useRef(null);
  const manifestTablePanelRef = useRef(null);
  const manifestDragRef = useRef({ active: false, startIndex: -1 });
  const [manifestTableExpanded, setManifestTableExpanded] = useState(false);
  const [manifestSort, setManifestSort] = useState({ key: 'createdMs', dir: 'desc' });
  const [manifestAnchorIndex, setManifestAnchorIndex] = useState(null);
  const [importFeedbackMessage, setImportFeedbackMessage] = useState('');

  const imp = useMemo(() => ({ measureType: 'lineCenter.floorMm', selectedRunIds: [], activeSourceId: null, ...(importDraftRaw || {}) }), [importDraftRaw]);

  const minProjectGridStep = Math.max(0.1, Number(project.surface.gridStepCm) || 5);
  const globalForm = imp.globalImportForm || {};
  const effectiveGlobalStep = Number.isFinite(Number(globalForm.step))
    ? Math.max(minProjectGridStep, Number(globalForm.step))
    : minProjectGridStep;

  const draftSourceCount = useMemo(
    () => project.sources.filter((s) => s.status === 'draft').length,
    [project.sources]
  );
  const appliedSourceCount = useMemo(
    () => project.sources.filter((s) => s.status === 'applied').length,
    [project.sources]
  );

  const patchGlobalImportForm = useCallback(
    (partial) => {
      const cur = imp.globalImportForm || {};
      const next = {
        startCorner: partial.startCorner ?? cur.startCorner ?? 'TL',
        fillMode: partial.fillMode ?? cur.fillMode ?? 'rows',
        step: (() => {
          if (partial.step !== undefined) {
            const v = Number(partial.step);
            return Number.isFinite(v) ? Math.max(minProjectGridStep, v) : minProjectGridStep;
          }
          const s = Number(cur.step);
          return Number.isFinite(s) ? Math.max(minProjectGridStep, s) : minProjectGridStep;
        })(),
      };
      patchImportDraft({ globalImportForm: next });
    },
    [imp.globalImportForm, minProjectGridStep, patchImportDraft]
  );

  useEffect(() => {
    const rawStep = importDraftRaw?.globalImportForm?.step;
    if (rawStep == null || rawStep === '' || !Number.isFinite(Number(rawStep))) {
      patchGlobalImportForm({ step: minProjectGridStep, startCorner: 'TL', fillMode: 'rows' });
    }
  }, [project.id, minProjectGridStep, importDraftRaw?.globalImportForm, patchGlobalImportForm]);

  useEffect(() => {
    const s = Number(globalForm.step);
    if (Number.isFinite(s) && s < minProjectGridStep) {
      patchGlobalImportForm({ step: minProjectGridStep });
    }
  }, [minProjectGridStep, globalForm.step, patchGlobalImportForm]);

  const selectedManifestRunIds = useMemo(() => new Set(selectedRunIdsArr), [selectedRunIdsArr]);

  const setSelectedRunIds = useCallback(
    (updater) => {
      patchImportDraft((base) => {
        const prev = new Set(base.selectedRunIds);
        const next = typeof updater === 'function' ? updater(prev) : updater;
        const arr = next instanceof Set ? [...next] : Array.from(next);
        return { selectedRunIds: arr };
      });
    },
    [patchImportDraft]
  );
  const measuredPointMap = useMemo(() => {
    const map = new Map();
    for (const pt of project.points) {
      if (!Number.isFinite(pt?.x) || !Number.isFinite(pt?.y) || !Number.isFinite(pt?.z)) continue;
      map.set(`${pt.x}|${pt.y}`, pt);
    }
    return map;
  }, [project.points]);

  const measuredTable = useMemo(() => {
    const xs = [...new Set(project.points.map((pt) => pt.x).filter(Number.isFinite))].sort((a, b) => a - b);
    const ys = [...new Set(project.points.map((pt) => pt.y).filter(Number.isFinite))].sort((a, b) => a - b);
    return {
      xs,
      ys,
      truncated: false,
    };
  }, [project.points]);

  const computedTable = useMemo(() => {
    const grid = buildGridFromProject(project);
    if (!grid) return null;
    return {
      xs: grid.xs,
      ys: grid.ys,
      z: grid.z,
      truncated: false,
    };
  }, [project]);

  const importDraftRows = useMemo(() => {
    if (!project.sources.length) return [];
    return [...project.sources].reverse().map((source, idx) => {
      const sourcePoints = project.points.filter((pt) => pt.sourceId === source.id);
      const appliedPoints = sourcePoints.length;
      const xs = sourcePoints.map((pt) => pt.x).filter(Number.isFinite);
      const ys = sourcePoints.map((pt) => pt.y).filter(Number.isFinite);
      const minX = xs.length ? Math.min(...xs) : 0;
      const minY = ys.length ? Math.min(...ys) : 0;
      const inferred = inferDraftFromAppliedPoints(sourcePoints, project.surface.gridStepCm || 5);
      const preferredDraft = source.draftDirty
        ? source.draft || source.appliedDraft
        : source.appliedDraft || source.draft;
      const baseDraft = preferredDraft || (appliedPoints > 0 ? inferred : {});
      const sourcePointCount = Number.isFinite(Number(source.totalPoints))
        ? Number(source.totalPoints)
        : Number.isFinite(Number(source.points))
          ? Number(source.points)
          : source.grid
            ? countFiniteGridPoints(source.grid)
            : Array.isArray(source.revokedPoints)
              ? source.revokedPoints.length
              : appliedPoints;
      return {
        id: source.id,
        name: source.name || `Импорт ${idx + 1}`,
        points: sourcePointCount,
        appliedPoints,
        startX: Number.isFinite(baseDraft.startX) ? baseDraft.startX : minX,
        startY: Number.isFinite(baseDraft.startY) ? baseDraft.startY : minY,
        step: Number.isFinite(baseDraft.step) ? baseDraft.step : project.surface.gridStepCm || 5,
        startCorner: normalizeStartCorner(baseDraft.startCorner),
        fillMode: normalizeFillMode(baseDraft.fillMode, baseDraft.axis),
        status: source.draftDirty ? 'Черновик' : appliedPoints > 0 ? 'Применен' : 'Отозван',
      };
    });
  }, [project.points, project.sources, project.surface.gridStepCm]);

  const handleRefreshManifests = () => {
    void refreshCvRunList();
  };

  const sortedManifestRows = useMemo(() => {
    const rows = [...cvRunList];
    const { key, dir } = manifestSort;
    const factor = dir === 'asc' ? 1 : -1;
    rows.sort((a, b) => {
      if (key === 'runId' || key === 'manifestVersion') {
        const av = String(a?.[key] ?? '');
        const bv = String(b?.[key] ?? '');
        return av.localeCompare(bv) * factor;
      }
      const av = Number(a?.[key] ?? 0);
      const bv = Number(b?.[key] ?? 0);
      return (av - bv) * factor;
    });
    return rows;
  }, [cvRunList, manifestSort]);

  const updateManifestRangeSelection = (fromIndex, toIndex, mode = 'replace') => {
    if (!sortedManifestRows.length) return;
    const a = Math.max(0, Math.min(fromIndex, toIndex));
    const b = Math.min(sortedManifestRows.length - 1, Math.max(fromIndex, toIndex));
    const rangeIds = new Set(sortedManifestRows.slice(a, b + 1).map((r) => r.runId));
    setSelectedRunIds((prev) => {
      if (mode === 'add') {
        const next = new Set(prev);
        rangeIds.forEach((id) => next.add(id));
        return next;
      }
      return rangeIds;
    });
  };

  const toggleManifestSort = (key) => {
    setManifestSort((prev) => {
      if (prev.key === key) {
        return { key, dir: prev.dir === 'asc' ? 'desc' : 'asc' };
      }
      return { key, dir: key === 'createdMs' ? 'desc' : 'asc' };
    });
  };

  const sortMark = (key) => {
    if (manifestSort.key !== key) return '';
    return manifestSort.dir === 'asc' ? ' ▲' : ' ▼';
  };

  const handleToggleManifestTable = () => {
    setManifestTableExpanded((prev) => {
      const next = !prev;
      if (!next) {
        requestAnimationFrame(() => {
          manifestTableWrapRef.current?.scrollTo?.({ top: 0, behavior: 'smooth' });
          manifestTableWrapRef.current?.scrollIntoView?.({ block: 'nearest', behavior: 'smooth' });
        });
      }
      return next;
    });
  };

  const handleManifestRowPointerDown = (e, row, idx) => {
    if (e.button !== 0) return;
    const target = e.target;
    if (target?.closest?.('button,select,input,a,label')) return;
    if (e.shiftKey) {
      const anchor = Number.isFinite(manifestAnchorIndex) ? manifestAnchorIndex : idx;
      updateManifestRangeSelection(anchor, idx, e.ctrlKey || e.metaKey ? 'add' : 'replace');
    } else if (e.ctrlKey || e.metaKey) {
      setSelectedRunIds((prev) => {
        const next = new Set(prev);
        if (next.has(row.runId)) next.delete(row.runId);
        else next.add(row.runId);
        return next;
      });
      setManifestAnchorIndex(idx);
    } else {
      setSelectedRunIds(new Set([row.runId]));
      setManifestAnchorIndex(idx);
      manifestDragRef.current = { active: true, startIndex: idx };
    }
  };

  const allManifestRowsSelected = sortedManifestRows.length > 0 && selectedManifestRunIds.size === sortedManifestRows.length;
  const someManifestRowsSelected = selectedManifestRunIds.size > 0 && !allManifestRowsSelected;

  const handleToggleManifestRowCheckbox = (runId, checked) => {
    setSelectedRunIds((prev) => {
      const next = new Set(prev);
      if (checked) next.add(runId);
      else next.delete(runId);
      return next;
    });
    if (checked) {
      setActiveRunId(runId);
    }
  };

  const handleToggleAllManifestRows = (checked) => {
    if (!checked) {
      setSelectedRunIds(new Set());
      setActiveRunId(null);
      return;
    }
    const ids = sortedManifestRows.map((r) => r.runId);
    setSelectedRunIds(new Set(ids));
    setActiveRunId(ids[0] || null);
  };

  const importManifestPaths = (manifestPaths, contextLabel) => {
    if (!Array.isArray(manifestPaths) || !manifestPaths.length) {
      setImportFeedbackMessage('Не удалось определить пути манифестов для импорта.');
      return;
    }
    setImportStatus('importing');
    setImportFeedbackMessage(`Готовлю импорт: ${contextLabel}...`);
    invoke('build_cv_manifest_import_rows', {
      request: {
        manifestPaths,
        measureType: imp.measureType,
      },
    })
      .then((rows) => {
        const normalized = Array.isArray(rows) ? rows : [];
        if (!normalized.length) {
          setImportFeedbackMessage('Импорт не выполнен: в выбранных манифестах нет значений по этому типу замера.');
          setImportStatus('error');
          return;
        }
        onImportCvManifestRows?.(normalized, imp.measureType, {
          step: effectiveGlobalStep,
          startCorner: globalForm.startCorner || 'TL',
          fillMode: globalForm.fillMode || 'rows',
        });
        setImportFeedbackMessage(`Импортировано источников: ${normalized.length} • тип: ${imp.measureType}`);
        setActiveRunId(normalized[0]?.runId || null);
        setImportStatus('done');
      })
      .catch((e) => {
        setImportFeedbackMessage(`Ошибка импорта выделенных: ${String(e?.message ?? e)}`);
        setImportStatus('error');
      });
  };

  const handleBulkImportSelectedManifests = () => {
    const selectedCount = selectedManifestRunIds.size;
    if (selectedCount <= 0) {
      setImportFeedbackMessage('Сначала выдели строки для оптового импорта.');
      return;
    }
    const selectedRows = sortedManifestRows.filter((row) => selectedManifestRunIds.has(row.runId));
    const manifestPaths = selectedRows.map((row) => row.manifestPath).filter(Boolean);
    importManifestPaths(manifestPaths, `${selectedCount} run`);
  };

  const handleManifestRowPointerEnter = (e, idx) => {
    const drag = manifestDragRef.current;
    if (!drag.active) return;
    if ((e.buttons & 1) !== 1) return;
    updateManifestRangeSelection(drag.startIndex, idx, 'replace');
  };

  useEffect(() => {
    const stopDrag = () => {
      manifestDragRef.current.active = false;
    };
    window.addEventListener('pointerup', stopDrag);
    window.addEventListener('pointercancel', stopDrag);
    return () => {
      window.removeEventListener('pointerup', stopDrag);
      window.removeEventListener('pointercancel', stopDrag);
    };
  }, []);

  useEffect(() => {
    const onPointerDown = (e) => {
      const panel = manifestTablePanelRef.current;
      if (!panel) return;
      if (panel.contains(e.target)) return;
      setSelectedRunIds(new Set());
      setActiveRunId(null);
      manifestDragRef.current.active = false;
    };
    window.addEventListener('pointerdown', onPointerDown, true);
    return () => window.removeEventListener('pointerdown', onPointerDown, true);
  }, [setActiveRunId, setSelectedRunIds]);

  useEffect(() => {
    if (selectedManifestRunIds.size !== 1) return;
    const [onlyRunId] = Array.from(selectedManifestRunIds);
    if (onlyRunId) setActiveRunId(onlyRunId);
  }, [selectedManifestRunIds, setActiveRunId]);

  return (
    <section className="reviewShell">
      <div className="reviewHeader">
        <div>
          <div className="reviewEyebrow">Project Data</div>
          <div className="reviewTitle">Проект поверхности: данные и параметры</div>
          <div className="reviewSubtitle">
            Здесь создается проект, задаются параметры поверхности и добавляются измерения. Визуализация строится уже из проекта.
          </div>
        </div>
      </div>

      <div className="reviewSetup">
        <div className="panel reviewSetupCard reviewSetupSurface">
          <div className="panelTitle">Параметры поверхности</div>
          <div className="setupGrid">
            <div className="ctrl ctrl--full">
              <div className="lbl">Название проекта</div>
              <input
                type="text"
                value={project.name}
                onChange={(e) => onProjectNameChange(e.target.value)}
              />
            </div>
            <div className="ctrl">
              <div className="lbl">Единицы высоты Z</div>
              <select value={project.zUnits} onChange={(e) => onZUnitsChange(e.target.value)}>
                <option value="mm">мм</option>
                <option value="cm">см</option>
                <option value="px">пиксели</option>
              </select>
            </div>
            <div className="ctrl">
              <div className="lbl">Размер X, см</div>
              <input
                type="number"
                value={project.surface.widthCm}
                onChange={(e) => onSurfaceChange('widthCm', Number(e.target.value))}
              />
            </div>
            <div className="ctrl">
              <div className="lbl">Размер Y, см</div>
              <input
                type="number"
                value={project.surface.heightCm}
                onChange={(e) => onSurfaceChange('heightCm', Number(e.target.value))}
              />
            </div>
            <div className="ctrl">
              <div className="lbl">Шаг расчетной сетки, см</div>
              <input
                type="number"
                value={project.surface.gridStepCm}
                step="1"
                onChange={(e) => onSurfaceChange('gridStepCm', Number(e.target.value))}
              />
            </div>
            <div className="ctrl">
              <div className="lbl">Покрытие</div>
              <select
                value={project.surface.coverageMode}
                onChange={(e) => onSurfaceChange('coverageMode', e.target.value)}
              >
                <option value="alpha-shape">Alpha shape / concave hull</option>
                <option value="bbox">Простой bbox</option>
              </select>
            </div>
            <div className="ctrl">
              <div className="lbl">Alpha radius, см</div>
              <input
                type="number"
                value={project.surface.alphaRadiusCm ?? ''}
                step="0.1"
                min="0.1"
                onChange={(e) => onSurfaceChange('alphaRadiusCm', Number(e.target.value))}
              />
            </div>
            <div className="ctrl ctrl--full">
              <div className="lbl">Состояние данных</div>
              <input
                type="text"
                readOnly
                value={`Источников: ${project.sources.length} • Точек (project points): ${project.points.length}`}
              />
            </div>
          </div>
        </div>
      </div>

      <div className="reviewDataStack">
        <div className="panel reviewSetupCard">
          <div className="panelTitle">Медиа и распознавание</div>
          <div className="reviewHint" style={{ marginBottom: 8 }}>
            Пустышка для будущей интеграции анализа фото/видео: сначала файл попадает в очередь, потом анализируется, а результат можно будет перенести в источники проекта.
          </div>
          <div className="mediaMockGrid mediaMockGrid--single">
            <div className="mediaMockPanel" ref={manifestTablePanelRef}>
              <div className="mediaMockHeader">
                <div>
                  <div className="dataSourceName">Результаты анализа</div>
                  <div className="reviewHint">Список прогонов из openCV/.runs/cv с analysis_manifest.json.</div>
                </div>
                <div className="rowInline">
                  {cvRunList.length > 5 && (
                    <button
                      type="button"
                      className="actionBtn actionBtn--ghost"
                      onClick={handleToggleManifestTable}
                    >
                      {manifestTableExpanded ? 'Свернуть список' : 'Развернуть список'}
                    </button>
                  )}
                  <button
                    type="button"
                    className="actionBtn actionBtn--ghost"
                    onClick={handleBulkImportSelectedManifests}
                    disabled={importStatus === 'importing'}
                  >
                    Импорт выделенных ({selectedManifestRunIds.size})
                  </button>
                  <button
                    type="button"
                    className="actionBtn actionBtn--ghost"
                    onClick={handleRefreshManifests}
                    disabled={cvRunListStatus === 'loading'}
                  >
                    {cvRunListStatus === 'loading' ? 'Обновляю…' : 'Обновить'}
                  </button>
                </div>
              </div>
              <div className="reviewHint" style={{ marginBottom: 6 }}>
                {cvRunListStatus === 'loading'
                  ? 'Сканирую openCV/.runs/cv...'
                  : cvRunListMessage || 'Нажми «Обновить», чтобы прочитать .runs/cv'}
              </div>
              {importFeedbackMessage ? (
                <div className="reviewHint" style={{ marginBottom: 6 }}>{importFeedbackMessage}</div>
              ) : null}
              <div
                ref={manifestTableWrapRef}
                className={`reviewTableWrap reviewTableWrap--compact ${!manifestTableExpanded ? 'reviewTableWrap--manifestCollapsed' : ''}`}
              >
                <table className="reviewTable reviewTable--draft reviewTable--manifest">
                  <thead>
                    <tr>
                      <th>
                        <input
                          type="checkbox"
                          checked={allManifestRowsSelected}
                          ref={(el) => {
                            if (el) el.indeterminate = someManifestRowsSelected;
                          }}
                          onChange={(e) => handleToggleAllManifestRows(e.target.checked)}
                          onClick={(e) => e.stopPropagation()}
                          title="Выделить/снять все"
                        />
                      </th>
                      <th className="reviewTableSort" onClick={() => toggleManifestSort('runId')}>Run{sortMark('runId')}</th>
                      <th className="reviewTableSort" onClick={() => toggleManifestSort('eventsCount')}>Events{sortMark('eventsCount')}</th>
                      <th className="reviewTableSort" onClick={() => toggleManifestSort('manifestVersion')}>Version{sortMark('manifestVersion')}</th>
                      <th className="reviewTableSort" onClick={() => toggleManifestSort('createdMs')}>Created{sortMark('createdMs')}</th>
                      <th>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                          <span>Тип замера</span>
                          <select
                            className="tableMiniInput tableMiniInput--select"
                            value={imp.measureType}
                            onChange={(e) => patchImportDraft({ measureType: e.target.value })}
                            title="Тип замера для всех строк"
                            onClick={(e) => e.stopPropagation()}
                          >
                            <option value="lineCenter.floorMm">lineCenter.floorMm</option>
                            <option value="maskMedian.floorMm">maskMedian.floorMm</option>
                            <option value="weightedExg.floorMm">weightedExg.floorMm</option>
                            <option value="lineCenter.worldMm.y">lineCenter.worldMm.y</option>
                            <option value="maskMedian.worldMm.y">maskMedian.worldMm.y</option>
                            <option value="weightedExg.worldMm.y">weightedExg.worldMm.y</option>
                            <option value="lineCenter.pixel.y">lineCenter.pixel.y</option>
                            <option value="maskMedian.pixel.y">maskMedian.pixel.y</option>
                            <option value="weightedExg.pixel.y">weightedExg.pixel.y</option>
                          </select>
                        </div>
                      </th>
                      <th>Действие</th>
                    </tr>
                  </thead>
                  <tbody>
                    {cvRunList.length === 0 && (
                      <tr>
                        <td colSpan={7}>Прогоны пока не загружены.</td>
                      </tr>
                    )}
                    {sortedManifestRows.map((row, idx) => (
                      <tr
                        key={row.runId}
                        className={selectedManifestRunIds.has(row.runId) ? 'reviewTableRow reviewTableRow--selected' : 'reviewTableRow'}
                        onPointerDown={(e) => handleManifestRowPointerDown(e, row, idx)}
                        onPointerEnter={(e) => handleManifestRowPointerEnter(e, idx)}
                      >
                        <td>
                          <input
                            type="checkbox"
                            checked={selectedManifestRunIds.has(row.runId)}
                            onChange={(e) => handleToggleManifestRowCheckbox(row.runId, e.target.checked)}
                            onClick={(e) => e.stopPropagation()}
                            title={`Выделить ${row.runId}`}
                          />
                        </td>
                        <td>
                          <div className="dataSourceName reviewManifestRunName" title={row.runId}>{row.runId}</div>
                          <div className="reviewHint reviewManifestRunPath" title={row.manifestPath}>{row.manifestPath}</div>
                        </td>
                        <td>{row.eventsCount}</td>
                        <td>{row.manifestVersion || '—'}</td>
                        <td>{formatMediaTime(row.createdMs) || '—'}</td>
                        <td>{imp.measureType}</td>
                        <td>
                          <button
                            type="button"
                            className="actionBtn actionBtn--ghost tableActionBtn"
                            onClick={() => importManifestPaths([row.manifestPath], `run ${row.runId}`)}
                            disabled={importStatus === 'importing'}
                          >
                            Импорт
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="mediaMockFooter">
                <div className="reviewHint">Дальше из этого блока можно будет создавать источник, пересъёмку или точечное измерение.</div>
              </div>
            </div>
          </div>
        </div>

        <div className="panel reviewSetupCard">
          <div className="panelTitle">Черновик импорта рядов</div>
          <div className="reviewHint" style={{ marginBottom: 8 }}>
            Здесь задаются стартовая точка источника, шаг и способ чтения матрицы перед записью в проект.
          </div>
          <div className="rowInline" style={{ marginBottom: 8 }}>
            <label className="ctrl">
              <div className="lbl">Общий шаг, см</div>
              <input
                className="tableMiniInput tableMiniInput--num"
                type="number"
                min={minProjectGridStep}
                step={5}
                value={effectiveGlobalStep}
                onChange={(e) => {
                  const next = Number(e.target.value);
                  patchGlobalImportForm({
                    step: Number.isFinite(next) ? Math.max(minProjectGridStep, next) : minProjectGridStep,
                  });
                }}
              />
            </label>
            <label className="ctrl">
              <div className="lbl">Общий угол</div>
              <select
                className="tableMiniInput tableMiniInput--select"
                value={globalForm.startCorner || 'TL'}
                onChange={(e) => {
                  patchGlobalImportForm({ startCorner: e.target.value });
                }}
              >
                <option value="TL">Top Left</option>
                <option value="TR">Top Right</option>
                <option value="BL">Bottom Left</option>
                <option value="BR">Bottom Right</option>
              </select>
            </label>
            <label className="ctrl">
              <div className="lbl">Общее заполнение</div>
              <select
                className="tableMiniInput tableMiniInput--select"
                value={globalForm.fillMode || 'rows'}
                onChange={(e) => {
                  patchGlobalImportForm({ fillMode: e.target.value });
                }}
              >
                <option value="rows">Rows</option>
                <option value="columns">Columns</option>
              </select>
            </label>
          </div>
          <div className="rowInline" style={{ marginBottom: 8 }}>
            <button
              type="button"
              className="actionBtn actionBtn--ghost"
              onClick={() =>
                onApplyGlobalFormToDraftSources?.({
                  step: effectiveGlobalStep,
                  startCorner: globalForm.startCorner || 'TL',
                  fillMode: globalForm.fillMode || 'rows',
                })
              }
              disabled={draftSourceCount <= 0}
              title={draftSourceCount <= 0 ? 'Нет источников со статусом Черновик.' : ''}
            >
              Применить к черновикам ({draftSourceCount})
            </button>
            <button
              type="button"
              className="actionBtn actionBtn--ghost"
              onClick={() => onRecalculateAppliedImportSources?.(globalForm)}
              disabled={appliedSourceCount <= 0}
              title={appliedSourceCount <= 0 ? 'Нет примененных источников для пересчета.' : ''}
            >
              Пересчитать примененные ({appliedSourceCount})
            </button>
            <button
              type="button"
              className="actionBtn actionBtn--ghost"
              onClick={() => {
                onResetGlobalImportForm?.();
                patchGlobalImportForm({
                  step: minProjectGridStep,
                  startCorner: 'TL',
                  fillMode: 'rows',
                });
              }}
            >
              Сбросить
            </button>
          </div>
          <div className="reviewHint" style={{ marginBottom: 8 }}>
            Черновик не участвует в итоговой таблице, Применен участвует. Массовые действия выполняются только по кнопкам.
          </div>
          <div
            className="reviewTableWrap reviewTableWrap--compact"
            style={{ maxHeight: 'min(70vh, 560px)', overflow: 'auto' }}
          >
            <table className="reviewTable reviewTable--draft reviewTable--draftImport">
              <thead>
                <tr>
                  <th>Источник</th>
                  <th>Точек</th>
                  <th>Шаг, см</th>
                  <th>X0, см</th>
                  <th>Y0, см</th>
                  <th>Угол</th>
                  <th>Заполнение</th>
                  <th>Статус</th>
                  <th>Действия</th>
                </tr>
              </thead>
              <tbody>
                {importDraftRows.length === 0 && (
                  <tr>
                    <td colSpan={9}>Импортов пока нет. Добавь CSV, чтобы появился черновик ряда.</td>
                  </tr>
                )}
                {importDraftRows.map((row) => (
                  <tr key={row.id}>
                    <td>
                      <div className="dataSourceName">{row.name}</div>
                      <div className="reviewHint">{row.id}</div>
                    </td>
                    <td>{row.points}</td>
                    <td>{row.step}</td>
                    <td>
                      <input
                        className="tableMiniInput tableMiniInput--num"
                        type="number"
                        step="1"
                        value={row.startX}
                        onChange={(e) => onUpdateImportDraft(row.id, { startX: Number(e.target.value) })}
                      />
                    </td>
                    <td>
                      <input
                        className="tableMiniInput tableMiniInput--num"
                        type="number"
                        step="1"
                        value={row.startY}
                        onChange={(e) => onUpdateImportDraft(row.id, { startY: Number(e.target.value) })}
                      />
                    </td>
                    <td>{row.startCorner}</td>
                    <td>{row.fillMode}</td>
                    <td>
                      <span className={row.status === 'Черновик' ? 'status status--review' : 'status status--new'}>
                        {row.status}
                      </span>
                    </td>
                    <td>
                      <div className="rowInline">
                        <button
                          type="button"
                          className="actionBtn actionBtn--ghost tableActionBtn"
                          onClick={() => {
                            patchImportDraft({ activeSourceId: row.id });
                            onApplyImportDraft(row.id);
                          }}
                        >
                          Применить
                        </button>
                        <button
                          type="button"
                          className="actionBtn actionBtn--ghost tableActionBtn"
                          onClick={() => {
                            patchImportDraft({ activeSourceId: row.id });
                            onRevokeImportDraft(row.id);
                          }}
                          disabled={row.appliedPoints === 0}
                          title={row.appliedPoints === 0 ? 'Для источника уже нет примененных точек.' : ''}
                        >
                          Отозвать
                        </button>
                        <button
                          type="button"
                          className="actionBtn actionBtn--ghost tableActionBtn"
                          onClick={() => {
                            patchImportDraft({ activeSourceId: row.id });
                            onDeleteImportSource(row.id);
                          }}
                        >
                          Удалить
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="reviewHint" style={{ marginTop: 8 }}>
            Изменения в полях не перезаписывают проект сразу. Нажми "Применить", чтобы пересчитать точки выбранного источника. Нажми "Отозвать", чтобы убрать этот источник из финальной таблицы и визуализации. Нажми "Удалить", чтобы убрать и точки, и сам источник из списка.
          </div>
        </div>

        <div className="panel reviewSetupCard">
          <div className="panelTitle">Таблица реальных точек проекта (project points)</div>
          <div className="reviewHint" style={{ marginBottom: 8 }}>
            Верхняя строка: X. Левый столбец: Y. В ячейках только реально измеренные Z.
          </div>
          <div className="reviewTableWrap">
            <table className="reviewTable reviewMatrixTable">
              <thead>
                <tr>
                  <th>Y \\ X</th>
                  {measuredTable.xs.map((x) => (
                    <th key={`mx-${x}`}>{x}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {measuredTable.ys.length === 0 && (
                  <tr>
                    <td colSpan={Math.max(2, measuredTable.xs.length + 1)}>
                      Реальных точек пока нет. Импортируй CSV в проект.
                    </td>
                  </tr>
                )}
                {measuredTable.ys.map((y) => (
                  <tr key={`my-${y}`}>
                    <th>{y}</th>
                    {measuredTable.xs.map((x) => {
                      const pt = measuredPointMap.get(`${x}|${y}`);
                      return (
                        <td key={`m-${x}-${y}`} className={pt ? 'matrixCell matrixCell--measured' : 'matrixCell'}>
                          {pt ? Number(pt.z).toFixed(2) : '·'}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {measuredTable.truncated && (
            <div className="reviewHint" style={{ marginTop: 8 }}>
              Показан фрагмент 10 x 10. Полная матрица будет прокручиваться и редактироваться позже.
            </div>
          )}
        </div>

        <div className="panel reviewSetupCard">
          <div className="panelTitle">Расчетная таблица представления (derived from project points)</div>
          <div className="reviewHint" style={{ marginBottom: 8 }}>
            Черные значения будут реальными, синие будут расчетными. Сейчас это предпросмотр логики представления.
          </div>
          <div className="reviewTableWrap">
            <table className="reviewTable reviewMatrixTable">
              <thead>
                <tr>
                  <th>Y \\ X</th>
                  {computedTable?.xs.map((x) => (
                    <th key={`cx-${x}`}>{x}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {!computedTable && (
                  <tr>
                    <td colSpan={2}>Расчетной таблицы пока нет. Сначала нужны реальные точки проекта.</td>
                  </tr>
                )}
                {computedTable?.ys.map((y, rowIdx) => (
                  <tr key={`cy-${y}`}>
                    <th>{y}</th>
                    {computedTable.xs.map((x, colIdx) => {
                      const value = computedTable.z[rowIdx][colIdx];
                      const isMeasured = measuredPointMap.has(`${x}|${y}`);
                      return (
                        <td
                          key={`c-${x}-${y}`}
                          className={
                            isMeasured
                              ? 'matrixCell matrixCell--measured'
                              : Number.isFinite(value)
                                ? 'matrixCell matrixCell--computed'
                                : 'matrixCell'
                          }
                        >
                          {Number.isFinite(value) ? Number(value).toFixed(2) : '·'}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {computedTable?.truncated && (
            <div className="reviewHint" style={{ marginTop: 8 }}>
              Показан фрагмент 10 x 10. Дальше можно будет решать, нужен ли полноэкранный режим таблицы.
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
