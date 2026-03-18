/**
 * Module: Editor - project data and parameters UI
 */
import React, { useRef, useState, useMemo } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { open as openDialog } from '@tauri-apps/plugin-dialog';
import {
  buildGridFromProject,
  countFiniteGridPoints,
  inferDraftFromAppliedPoints,
  normalizeStartCorner,
  normalizeFillMode,
} from '@/logic';

const mockInboxItems = [
  {
    id: 'vid-01',
    name: 'VID_20260308_101245.mp4',
    type: 'video',
    status: 'new',
    hint: 'Предложение: следующий ряд',
    time: '10:12',
  },
  {
    id: 'vid-02',
    name: 'VID_20260308_101801.mp4',
    type: 'video',
    status: 'review',
    hint: 'Похоже на пересъёмку row-07',
    time: '10:18',
  },
  {
    id: 'img-01',
    name: 'IMG_20260308_102144.jpg',
    type: 'photo',
    status: 'new',
    hint: 'Точечное измерение',
    time: '10:21',
  },
  {
    id: 'vid-03',
    name: 'VID_20260308_103006.mp4',
    type: 'video',
    status: 'archived',
    hint: 'Неудачный проход',
    time: '10:30',
  },
];

const mockReviewRows = [
  {
    id: 'row-01',
    file: 'VID_20260308_101245.mp4',
    kind: 'Ряд',
    suggestion: 'Row 01',
    points: 14,
    summary: '2.1, 2.3, 2.4, 2.5, 2.6',
    quality: 'Нормально',
    diff: '-',
    start: 'x=0 y=0',
    state: 'Черновик',
  },
  {
    id: 'row-07-rescan',
    file: 'VID_20260308_101801.mp4',
    kind: 'Пересъёмка ряда',
    suggestion: 'Row 07 rescan',
    points: 13,
    summary: '1.7, 1.8, MISS, 2.0, 2.1',
    quality: 'Сомнительно',
    diff: '+1.4 мм max',
    start: 'x=0 y=120',
    state: 'Нужно решить',
  },
  {
    id: 'point-a',
    file: 'IMG_20260308_102144.jpg',
    kind: 'Точка',
    suggestion: 'Point x=60 y=40',
    points: 1,
    summary: 'z=2.8',
    quality: 'Нормально',
    diff: '+0.2 мм',
    start: 'x=60 y=40',
    state: 'Черновик',
  },
  {
    id: 'row-03-bad',
    file: 'VID_20260308_103006.mp4',
    kind: 'Ряд',
    suggestion: 'Archive',
    points: 9,
    summary: 'MISS, MISS, 5.2, 0.4',
    quality: 'Плохой файл',
    diff: '-',
    start: 'не задано',
    state: 'Архив',
  },
];

const mockDraftChanges = [
  'Добавить 2 новых источника в проект поверхности',
  'Обновить row-07 пересъёмкой после ручного подтверждения',
  'Оставить 1 файл в архиве без применения',
];

function statusClass(value) {
  return `status status--${value}`;
}

function formatMediaTime(timestamp) {
  if (!Number.isFinite(timestamp)) return '';
  return new Date(timestamp).toLocaleString();
}

function formatMediaSize(bytes) {
  if (!Number.isFinite(bytes)) return '';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function ProjectEditor({
  project,
  onNewProject,
  onSaveProject,
  onOpenProject,
  onLoadSavedProject,
  onDeleteSavedProject,
  savedProjects,
  savedProjectId,
  onSavedProjectSelect,
  onProjectNameChange,
  onMediaFolderChange,
  onSurfaceChange,
  onZUnitsChange,
  onImportCsv,
  importSummary,
  onUpdateImportDraft,
  onApplyImportDraft,
  onRevokeImportDraft,
  onDeleteImportSource,
}) {
  const openInputRef = useRef(null);
  const csvInputRef = useRef(null);
  const importDraftRef = useRef(null);
  const [autoScan, setAutoScan] = useState(false);
  const [scanState, setScanState] = useState('Ожидание проверки папки');
  const [mediaItems, setMediaItems] = useState(mockInboxItems);
  const [mediaBusy, setMediaBusy] = useState(false);
  const mediaFolder = project.mediaFolder || '';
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
    return project.sources.slice(-8).reverse().map((source, idx) => {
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

  const handleRefreshMediaFolder = async () => {
    const folder = mediaFolder.trim();
    if (!folder) {
      setScanState('Укажи папку с видео/фото.');
      return;
    }

    setMediaBusy(true);
    setScanState('Проверяю папку...');
    try {
      const files = await invoke('list_media_files', { folderPath: folder });
      const nextItems = files.map((file, idx) => ({
        id: file.id || `${file.path}-${idx}`,
        name: file.name,
        type: file.file_type,
        status: 'new',
        hint: file.file_type === 'video' ? 'Готово к анализу ряда' : 'Готово к точечному анализу',
        time: formatMediaTime(file.modified_ms),
        sizeLabel: formatMediaSize(file.size),
        path: file.path,
      }));
      setMediaItems(nextItems);
      setScanState(
        nextItems.length
          ? `Найдено файлов: ${nextItems.length}`
          : 'Папка прочитана. Подходящих видео/фото не найдено.'
      );
    } catch (e) {
      setScanState(`Ошибка проверки папки: ${String(e?.message ?? e)}`);
    } finally {
      setMediaBusy(false);
    }
  };

  const handleChooseMediaFolder = async () => {
    try {
      const selected = await openDialog({
        directory: true,
        multiple: false,
        title: 'Выбери папку с видео/фото',
      });
      if (typeof selected === 'string' && selected.trim()) {
        onMediaFolderChange(selected);
        setScanState(`Выбрана папка: ${selected}`);
      }
    } catch (e) {
      setScanState(`Ошибка выбора папки: ${String(e?.message ?? e)}`);
    }
  };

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
        <div className="reviewActions">
          <button className="actionBtn actionBtn--primary" onClick={onNewProject}>Новый проект</button>
          <button className="actionBtn" onClick={() => openInputRef.current?.click()}>Открыть проект</button>
          <button className="actionBtn" onClick={onSaveProject}>Сохранить проект</button>
          <input
            ref={openInputRef}
            type="file"
            accept=".json,application/json"
            style={{ display: 'none' }}
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) onOpenProject(file);
              e.target.value = '';
            }}
          />
        </div>
      </div>

      <div className="reviewSetup">
        <div className="panel reviewSetupCard">
          <div className="panelTitle">Проект</div>
          <div className="setupGrid">
            <div className="ctrl">
              <div className="lbl">Название проекта</div>
              <input
                type="text"
                value={project.name}
                onChange={(e) => onProjectNameChange(e.target.value)}
              />
            </div>
            <div className="ctrl">
              <div className="lbl">Единицы Z</div>
              <select value={project.zUnits} onChange={(e) => onZUnitsChange(e.target.value)}>
                <option value="cm">см</option>
                <option value="mm">мм</option>
              </select>
            </div>
            <div className="ctrl">
              <div className="lbl">Сохраненные проекты</div>
              <select value={savedProjectId} onChange={(e) => onSavedProjectSelect(e.target.value)}>
                <option value="">— выбрать —</option>
                {savedProjects.map((item) => (
                  <option key={item.id} value={item.id}>
                    {item.name}
                  </option>
                ))}
              </select>
            </div>
            <div className="ctrl">
              <div className="lbl">Действия</div>
              <div className="rowInline">
                <button type="button" className="actionBtn actionBtn--ghost" onClick={onLoadSavedProject}>
                  Загрузить из списка
                </button>
                <button type="button" className="actionBtn actionBtn--ghost" onClick={onDeleteSavedProject}>
                  Удалить из списка
                </button>
              </div>
            </div>
          </div>
        </div>

        <div className="panel reviewSetupCard">
          <div className="panelTitle">Параметры поверхности</div>
          <div className="setupGrid">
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
          </div>
        </div>

        <div className="panel reviewSetupCard">
          <div className="panelTitle">Импорт CSV в проект</div>
          <div className="setupGrid">
            <div className="ctrl">
              <div className="lbl">CSV файл измерений</div>
              <div className="rowInline">
                <button
                  type="button"
                  className="actionBtn actionBtn--primary"
                  onClick={() => csvInputRef.current?.click()}
                >
                  Выбрать CSV
                </button>
                <div className="reviewHint">После выбора файл сразу попадет в черновик рядов ниже.</div>
              </div>
              <input
                ref={csvInputRef}
                type="file"
                accept=".csv,text/csv"
                style={{ display: 'none' }}
                onChange={async (e) => {
                  const file = e.target.files?.[0];
                  if (file) {
                    await onImportCsv(file);
                    importDraftRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
                  }
                  e.target.value = '';
                }}
              />
            </div>
            <div className="ctrl">
              <div className="lbl">Состояние данных</div>
              <input
                type="text"
                readOnly
                value={`Источников: ${project.sources.length} • Точек: ${project.points.length}`}
              />
            </div>
            <div className="ctrlRow">
              <div className="reviewHint">{importSummary}</div>
            </div>
          </div>
        </div>

        <div className="panel reviewSetupCard">
          <div className="panelTitle">Мониторинг папки медиа</div>
          <div className="setupGrid">
            <div className="ctrl">
              <div className="lbl">Папка видео/фото</div>
              <input
                type="text"
                value={mediaFolder}
                onChange={(e) => onMediaFolderChange(e.target.value)}
              />
            </div>
            <div className="ctrl">
              <div className="lbl">Режим</div>
              <label className="check">
                <input
                  type="checkbox"
                  checked={autoScan}
                  onChange={(e) => setAutoScan(e.target.checked)}
                />
                Автопроверка папки (пока UI-режим)
              </label>
            </div>
            <div className="ctrl">
              <div className="lbl">Статус</div>
              <input type="text" readOnly value={scanState} />
            </div>
            <div className="ctrl">
              <div className="lbl">Действия</div>
              <div className="rowInline">
                <button
                  type="button"
                  className="actionBtn actionBtn--ghost"
                  onClick={handleChooseMediaFolder}
                >
                  Выбрать папку
                </button>
                <button
                  type="button"
                  className="actionBtn actionBtn--ghost"
                  onClick={handleRefreshMediaFolder}
                >
                  Проверить папку
                </button>
                <button
                  type="button"
                  className="actionBtn actionBtn--ghost"
                  onClick={handleRefreshMediaFolder}
                >
                  Обновить очередь
                </button>
              </div>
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
          <div className="mediaMockGrid">
            <div className="mediaMockPanel">
              <div className="mediaMockHeader">
                <div>
                  <div className="dataSourceName">Очередь файлов</div>
                  <div className="reviewHint">Новые и уже просмотренные видео/фото из папки синхронизации.</div>
                </div>
                <div className="rowInline">
                  <button type="button" className="actionBtn actionBtn--ghost" onClick={handleRefreshMediaFolder}>
                    {mediaBusy ? 'Обновляю...' : 'Обновить папку'}
                  </button>
                  <button type="button" className="actionBtn actionBtn--primary">Проанализировать</button>
                </div>
              </div>
              <div className="inboxList">
                {mediaItems.length === 0 && (
                  <div className="inboxItem">
                    <div className="reviewHint">Файлы пока не найдены. Нажми "Обновить папку", чтобы загрузить список из выбранной директории.</div>
                  </div>
                )}
                {mediaItems.map((item) => (
                  <div key={item.id} className="inboxItem">
                    <div className="inboxTop">
                      <span className={statusClass(item.status)}>{item.status}</span>
                      <div className="inboxTime">{item.time}</div>
                    </div>
                    <div className="inboxName">{item.name}</div>
                    <div className="inboxHint">{item.hint}</div>
                    <div className="mediaMockMeta">
                      <span>{item.type === 'video' ? 'Видео' : 'Фото'}</span>
                      {item.sizeLabel && <span>{item.sizeLabel}</span>}
                      <span>ID: {item.id}</span>
                    </div>
                    <div className="inboxActions" style={{ marginTop: 8 }}>
                      <button type="button">Открыть</button>
                      <button type="button">В архив</button>
                      <button type="button">В источники</button>
                    </div>
                  </div>
                ))}
              </div>
            </div>

            <div className="mediaMockPanel">
              <div className="mediaMockHeader">
                <div>
                  <div className="dataSourceName">Результаты анализа</div>
                  <div className="reviewHint">Черновые результаты до применения в таблицу проекта.</div>
                </div>
                <button type="button" className="actionBtn actionBtn--ghost">Повторить анализ</button>
              </div>
              <div className="reviewTableWrap reviewTableWrap--compact">
                <table className="reviewTable reviewTable--draft">
                  <thead>
                    <tr>
                      <th>Файл</th>
                      <th>Тип</th>
                      <th>Точек</th>
                      <th>Качество</th>
                      <th>Разница</th>
                      <th>Предложение</th>
                      <th>Состояние</th>
                    </tr>
                  </thead>
                  <tbody>
                    {mockReviewRows.map((row) => (
                      <tr key={row.id}>
                        <td>
                          <div className="dataSourceName">{row.file}</div>
                          <div className="reviewHint">{row.summary}</div>
                        </td>
                        <td>{row.kind}</td>
                        <td>{row.points}</td>
                        <td>{row.quality}</td>
                        <td>{row.diff}</td>
                        <td>{row.suggestion}</td>
                        <td>{row.state}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="mediaMockFooter">
                <div className="reviewHint">Дальше из этого блока можно будет создавать источник, пересъёмку или точечное измерение.</div>
                <div className="rowInline">
                  <button type="button" className="actionBtn actionBtn--ghost">Создать источник</button>
                  <button type="button" className="actionBtn actionBtn--ghost">Сравнить пересъёмку</button>
                </div>
              </div>
            </div>
          </div>
        </div>

        <div className="panel reviewSetupCard">
          <div className="panelTitle">Черновик импорта рядов</div>
          <div className="reviewHint" style={{ marginBottom: 8 }}>
            Здесь задаются стартовая точка источника, шаг и способ чтения матрицы перед записью в проект.
          </div>
          <div className="reviewTableWrap reviewTableWrap--compact">
            <table className="reviewTable reviewTable--draft">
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
                    <td>
                      <input
                        className="tableMiniInput tableMiniInput--num"
                        type="number"
                        step={Math.max(0.1, Number(project.surface.gridStepCm) || 1)}
                        value={row.step}
                        onChange={(e) => onUpdateImportDraft(row.id, { step: Number(e.target.value) })}
                      />
                    </td>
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
                    <td>
                      <select
                        className="tableMiniInput tableMiniInput--select"
                        value={row.startCorner}
                        onChange={(e) => onUpdateImportDraft(row.id, { startCorner: e.target.value })}
                      >
                        <option value="TL">Top Left</option>
                        <option value="TR">Top Right</option>
                        <option value="BL">Bottom Left</option>
                        <option value="BR">Bottom Right</option>
                      </select>
                    </td>
                    <td>
                      <select
                        className="tableMiniInput tableMiniInput--select"
                        value={row.fillMode}
                        onChange={(e) => onUpdateImportDraft(row.id, { fillMode: e.target.value })}
                      >
                        <option value="rows">Rows</option>
                        <option value="columns">Columns</option>
                      </select>
                    </td>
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
                          onClick={() => onApplyImportDraft(row.id)}
                        >
                          Применить
                        </button>
                        <button
                          type="button"
                          className="actionBtn actionBtn--ghost tableActionBtn"
                          onClick={() => onRevokeImportDraft(row.id)}
                          disabled={row.appliedPoints === 0}
                          title={row.appliedPoints === 0 ? 'Для источника уже нет примененных точек.' : ''}
                        >
                          Отозвать
                        </button>
                        <button
                          type="button"
                          className="actionBtn actionBtn--ghost tableActionBtn"
                          onClick={() => onDeleteImportSource(row.id)}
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
          <div className="panelTitle">Таблица реальных точек проекта</div>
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
          <div className="panelTitle">Расчетная таблица представления</div>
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
