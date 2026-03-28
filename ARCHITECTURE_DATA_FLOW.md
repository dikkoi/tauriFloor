# Архитектура и потоки данных проекта FloorViz

> Справочный документ для обдумывания улучшений «кровеносной системы» проекта.
> Описывает **где что лежит**, **в каком виде хранится**, **как передаётся** между слоями.

---

## 1. Общая карта проекта

```
cursor ver/                          ← корень репозитория
├── floorviz-tauri/                  ← основное приложение (Tauri v2)
│   ├── src/                         ← React 19 + Vite (JSX, JS)
│   │   ├── components/              ← UI-компоненты (CVTab, ProjectEditor, VisualizationTab, ThreeView, Heatmap)
│   │   ├── hooks/                   ← useProject, useSolver, useVizState
│   │   ├── stores/                  ← workspaceStore.js, userPrefsStore.js (Zustand; prefs с persist)
│   │   ├── logic/                   ← projectModel, gridBuilder, csvParser
│   │   ├── math/                    ← geometry, planeFit, alphaShape
│   │   ├── rendering/               ← surfaceGeometry, residualColors
│   │   ├── utils/                   ← csv, colors, diagnostic
│   │   ├── App.jsx                  ← корень: три вкладки (CV / Данные / Визуализация)
│   │   └── main.jsx                 ← точка входа React
│   ├── src-tauri/                   ← Rust-бэкенд Tauri
│   │   ├── src/lib.rs               ← все команды, структуры, запуск Python
│   │   ├── src/main.rs              ← точка входа Tauri
│   │   ├── Cargo.toml               ← зависимости Rust
│   │   └── tauri.conf.json          ← конфигурация окна, бандла, ресурсов
│   ├── python/                      ← Python-скрипты (вызываются из Rust)
│   │   ├── cv_analyze_selected.py   ← основной CV-пайплайн
│   │   ├── aruco_calibration.py     ← ArUco-калибровка (библиотека + CLI)
│   │   ├── height_model.py          ← модель высоты пола (библиотека)
│   │   ├── supporting_plane.py      ← LP: опорная плоскость под плиту
│   │   ├── optimal_leveling_plane.py← LP: оптимальное выравнивание
│   │   └── (утилиты: chess_*, marker_*, undistort2, старые версии)
│   ├── package.json                 ← React, Three.js, Tauri API, Vite
│   └── ARCHITECTURE.md              ← описание слоёв (существующее)
├── openCV/                          ← «рабочая зона» данных для CV
│   ├── videos/                      ← исходные видео (вход для анализа)
│   ├── .runs/cv/<run_id>/           ← выходные папки прогонов
│   ├── aruCo/                       ← утилиты: генератор маркеров, undistort
│   └── (standalone-скрипты: measure_height, calibration, laser_diag, ...)
├── whisper/                         ← транскрипция видео (отдельный workflow)
├── run-dev.cmd                      ← npm run tauri dev
├── build-exe.cmd                    ← npm run tauri build
└── (заметки: планы.txt, статусы_доработок.txt)
```

---

## 2. Три «органа» приложения и их данные

### 2.1 Вкладка «CV» — компьютерное зрение

**Задача:** анализ видео с лазерной линией на поверхности пола, калибровка по ArUco-маркерам, получение метрик в миллиметрах.

#### Хранилище входных данных
| Что | Где | Формат |
|-----|-----|--------|
| Исходные видео/фото | `openCV/videos/` | MP4, JPG, PNG и др. |

#### Хранилище выходных данных (на прогон)
| Что | Где | Формат |
|-----|-----|--------|
| Табличные метрики событий | `openCV/.runs/cv/<run_id>/laser_technical_fixed.csv` | CSV (UTF-8-BOM) |
| Манифест событий/кадров для UI | `openCV/.runs/cv/<run_id>/analysis_manifest.json` | JSON **manifest v2.0**: `manifestVersion`, `runMeta`, `calibration`, `events[]` (валидация jsonschema: ищется `contracts/analysis_manifest.schema.json` от каталога `python/` вверх по дереву; **файл может отсутствовать в клоне** — тогда `validate_manifest_v2_or_raise` не сработает до добавления схемы) |
| Отчёт по гомографии | `openCV/.runs/cv/<run_id>/homography_calibration.json` | JSON: параметры, MAE, выбранный кадр, коэфф. плоскости высоты |
| Отладочные кадры | `openCV/.runs/cv/<run_id>/debug_frames_fixed/frames/` | PNG: `*_raw.png`, `*_debug.png` |
| Маски лазера | `openCV/.runs/cv/<run_id>/debug_frames_fixed/masks/` | PNG |
| Отладочное видео | `openCV/.runs/cv/<run_id>/*_debug_scan.mp4` | MP4 |
| Лог пайплайна | `openCV/.runs/cv/<run_id>/cv_pipeline_log.txt` | Текст |
| Структурированные события | `openCV/.runs/cv/<run_id>/cv_pipeline_events.jsonl` | JSON Lines |
| Тайминги | `openCV/.runs/cv/<run_id>/cv_pipeline_timing.txt` | Текст |
| ArUco-калибровка кадров | `openCV/.runs/cv/<run_id>/aruco_calibration.json` | JSON: `{version, frames: {path → record}}` |
| ArUco-статистика | `openCV/.runs/cv/<run_id>/aruco_calibration.csv`, `aruco_evaluation.csv` | CSV |
| ArUco по видео (stride) | `openCV/.runs/cv/<run_id>/aruco_video_sample.json` | JSON |

### 2.2 Вкладка «Данные» — проект измерений пола

**Задача:** управление проектом измерений, где первичный слой данных — `project.sources`, а `project.points` поддерживается как канонический слой совместимости.

#### Хранилище
| Что | Где | Формат |
|-----|-----|--------|
| Черновик текущего проекта (быстрый снимок) | `localStorage['floorviz_project_v1']` | JSON-строка |
| Недавние файлы проектов (пути на диске) | `localStorage['floorviz_project_recent_paths_v1']` | JSON-массив путей (до ~20) |
| Сохранение проекта на диск | Tauri `save` dialog → `invoke("save_project_file", { path, project })` | JSON-файл |
| Открытие проекта с диска | Tauri `open` dialog → `invoke("load_project_file", { path })` | JSON |
| Импорт CSV | `<input type="file">` в UI | CSV |
| Медиа-папка (просмотр) | Tauri + `invoke("list_media_files", { folderPath })` | видео/фото |

#### Структура проекта (JS)
```
{
  id, schemaVersion, version, name, createdAt, updatedAt,
  zUnits: "mm" | "cm",
  mediaFolder: "...",
  surface: { widthCm, heightCm, gridStepCm, originX, originY, coverageMode, alphaRadiusCm, levelingToleranceMm, levelingCutCost, levelingFillCost },
  sources: [
    {
      id, kind, status, name, createdAt, updatedAt,
      origin: {}, meta: {}, data: {}, projectPoints: [],
      // transitional legacy-поля для CSV workflow:
      // grid, draft, appliedDraft, draftDirty, revokedPoints, points, totalPoints
    }
  ],
  points: [ { x, y, z, sourceId?, measuredAt? } ]
}
```

**Правила источников и канона:**
- `schemaVersion` проекта: целое число, текущая версия `1`.
- `sources` — первичный контейнер входных/сырых данных.
- В канон попадают только `source.projectPoints` у `source.status === "applied"`.
- `draft` и `rejected` в `project.points` не попадают.
- Для безопасной миграции legacy-точки могут сохраняться, если нет источников или при явной опции `preserveOrphanLegacyPoints`.

**Normative-правило про `project.points`:**
- `project.points` не является вечной истиной и не редактируется напрямую в фичах UI/импорта.
- Статус `project.points`: совместимый канонический снапшот, производный от `applied`-источников.
- Единственный допустимый путь изменения `project.points` — централизованная пересборка из `sources` (`rebuildProjectPointsFromSources`).
- Любой новый поток данных (`cv_run`/`csv`/`manual`) сначала изменяет `source` (`draft -> applied/rejected`), и только затем влияет на `project.points`.

### 2.3 Вкладка «Визуализация» — 3D/2D отображение

**Задача:** построение поверхности по сетке, вычисление остатков относительно референс-плоскости, отображение 3D и теплокарт.

#### Данные
| Что | Откуда | Формат / персистенция |
|-----|--------|----------------------|
| Сетка `{xs, ys, z}` | `buildGridFromProject(project)` | JS-объект: `xs: number[], ys: number[], z: (number|null)[][]` |
| Референс-плоскость | `useSolver` (клиентская математика или Tauri → Python) | Коэффициенты `a, b, c` плоскости |
| Остатки Δ | `useSolver` | 2D-массив `residualGrid` |
| Статистика допусков | `useSolver` | `criticalCount`, `maxPositive`, `maxNegative` |
| Cut/fill сетки | Tauri → `optimal_leveling_plane.py` | `cutGridMm[][]`, `fillGridMm[][]` |
| Настройки визуализации (палитра, экзаггерация, пороги, камера, режимы Δ и т.д.) | `useVizState` → **`userPrefsStore`** (Zustand `persist`) | `localStorage['floorviz_user_prefs_v1']`, частичная сериализация; запись на диск **debounce ~300 ms** (кастомный storage) |
| Transient UI визуализации | `useVizState` (локальный React state) | `hover`, `profileOverlay` — не в prefs |
| Слайдеры «масштаб Δ» и «скорость камеры» (range) | `VisualizationTab.jsx` | Локальное значение + **debounced** запись в prefs (мгновенный превью в 3D, реже триггер persist) |

---

## 3. Потоки данных — как информация движется

### 3.1 CV-пайплайн: от видео до результатов в UI

**Рабочий путь в UI:** асинхронный анализ — `start_cv_analysis` + события `cv-analysis-progress`, состояние сессии в **Zustand** (`workspaceStore`), чтобы переживать смену вкладок. Синхронная команда `analyze_cv_videos` в Rust **оставлена** (тот же payload и Python), удобна для отладки/скриптов.

```
┌─────────────┐     invoke("list_cv_videos")      ┌──────────┐    fs::read_dir     ┌──────────────┐
│  CVTab.jsx  │ ◄──────────────────────────────── │  lib.rs  │ ◄──────────────── │ openCV/videos │
│  + store    │     Vec<MediaFileEntry>            │  (Rust)  │                    └──────────────┘
└──────┬──────┘                                    └──────────┘
       │
       │ invoke("start_cv_analysis", { request })  →  CvAnalysisStarted { runId, outDir }
       │   (одновременно только один job; guard в Rust)
       ▼
┌──────────┐  1. Валидация путей (под openCV/videos)
│  lib.rs  │  2. Создание openCV/.runs/cv/<run_id>/
│  (Rust)  │  3. JSON stdin + spawn Python в отдельном потоке (cwd = run_dir)
└────┬─────┘  4. Строки stdout с префиксом __FLOORVIZ_CV__ → emit("cv-analysis-progress", …)
     │        5. По завершении процесса: list_debug_frames(out_dir) → финальное событие
     │           status completed | failed (+ frames, stderrTail, exitCode)
     ▼
┌──────────────────────┐
│ cv_analyze_selected.py│  Импортирует:
│  (Python, OpenCV)     │   ├── aruco_calibration (гомография для анализа)
│                       │   └── height_model (плоскость высоты)
│  Для каждого видео:   │
│  1. Поиск гомографии  │  ← ArUco на первых N кадрах
│  2. Цикл по кадрам    │  ← ExG-маска, connected components, fitLine
│  3. Детекция событий  │  ← laser on/off, gap-объединение
│  4. Финализация       │  ← плато, консенсус, представительный кадр
│  5. Перевод в мм      │  ← H × pixel → world мм + height_model
└──────────┬───────────┘
           │
           │  Пишет в cwd (= run_dir):
           │    analysis_manifest.json (v2), laser_technical_fixed.csv,
           │    homography_calibration.json, debug PNG/MP4, логи
           ▼
┌──────────────────────┐
│  App.jsx             │  listen("cv-analysis-progress") →
│                      │  useWorkspaceStore.getState().applyCvAnalysisProgressEvent(payload)
└──────────┬───────────┘
           ▼
┌─────────────┐  Кадры в store; CVTab читает из workspaceStore, превью через
│  CVTab.jsx  │  invoke("read_image_data_url", { path }), оверлеи, метрики
└─────────────┘
```

**Формат stdin-пейлоада для `cv_analyze_selected.py`** (JSON, camelCase; формирует `build_cv_analyze_payload_json` в Rust). Числовые значения ниже — **дефолты Rust** `CvAnalyzeVideosRequest` (совпадают с `DEFAULT_CV_ANALYZE_SETTINGS` в `userPrefsStore.js`, пока UI их не переопределит):
```json
{
  "runId": "VID_…__HHMMSS",
  "inputs": ["/abs/path/video1.mp4", "/abs/path/video2.mp4"],
  "outDir": "/abs/path/openCV/.runs/cv/run_id",
  "roiCenterWidthPercent": 40,
  "roiYStartPercent": 0, "roiYEndPercent": 100,
  "minG": 60, "exgThreshold": 60,
  "minMaskPixels": 120, "maxGapFrames": 1, "minEventFrames": 2, "minGoodFrames": 3,
  "saveDebugPngOk": true, "saveDebugPngBad": true, "saveDebugMask": true, "saveDebugVideo": false,
  "markerSizeMm": 30, "gapMm": 60,
  "arucoDictName": "DICT_4X4_50", "expectedMarkers": 4,
  "initialCalibrationFrameCount": 20,
  "maxMeanAbsErrorCenterDistanceMm": 0.01
}
```

**Событие `cv-analysis-progress`:** `schemaVersion: 1`, `channel: "cv-progress"`, `status`: `running` | `completed` | `failed`, `runId`, опционально `outDir`, `message`, `stage` (например `starting`, `analyzing`, `video_done`, `scanning`, `writing`), `progress` (`current`, `total`, `phase`). В финале: `frames` (DTO кадров), `exitCode`, **`stderrTail`** — в Rust **последние ~80 строк** stderr (с префиксом о пропущенных строках сверху), затем обрезка по **~24 000 символов** при очень длинных строках.

**Python (`emit_cv_ui_event`):** строки stdout **`__FLOORVIZ_CV__` + JSON** (остальной stdout не парсится). Этапы: старт списка видео, перед каждым файлом, **`video_done`** после `process_video`, при длинном проходе кадров — периодически (`read_frames % 600`), фаза `writing` перед записью manifest. Финальный успех/ошибка процесса всегда формирует **Rust** после `wait()` и `list_debug_frames`.

**Диагностика (DEV):** в `App.jsx` при старте — `invoke("list_cv_incomplete_runs")`: папки `openCV/.runs/cv/<run_id>/` **без** `analysis_manifest.json` → `console.info` (подсказка при обрыве UI во время анализа). `listen("cv-analysis-progress")` с **`.catch`** в DEV. В `applyCvAnalysisProgressEvent` — `console.warn`, если в финале нет `runId` или при `running` нет `runId` и нет `job.runId`.

### 3.2 ArUco по одному кадру (интерактивно)

```
CVTab.jsx
  │ invoke("detect_aruco_on_frame", { request: { imagePath, markerSizeMm, ... } })
  ▼
lib.rs
  │ Валидация (путь под openCV/)
  │ stdin JSON: { mode: "image", imagePath, markerSizeMm, gapMm, ... }
  │ python aruco_calibration.py
  ▼
aruco_calibration.py
  │ detectMarkers → порядок TL/TR/BR/BL → findHomography → evaluate
  │ stdout: JSON (ok, markers, homography, evaluation)
  ▼
lib.rs
  │ parse stdout → serde_json::Value
  │ Если кадр в run-директории с analysis_manifest.json:
  │   → обновляет aruco_calibration.json, .csv
  ▼
CVTab.jsx → SVG-оверлей, матрицы, метрики MAE
```

### 3.3 ArUco по видео (stride-выборка)

```
CVTab.jsx
  │ invoke("detect_aruco_video_sampled", { request: { videoPaths, frameStride, ... } })
  ▼
lib.rs → stdin JSON { mode: "video_sample", videoPaths, ... }
  ▼
aruco_calibration.py → calibrate_video_sampled_frames / batch
  │ stdout: JSON (per-video stats, aggregate)
  ▼
lib.rs → опционально пишет aruco_video_sample.json
  ▼
CVTab.jsx → сводная таблица по видео
```

### 3.3.1 Аналитика `points_analysis.parquet` (гистограмма, распределение, scatter)

Во вкладке CV результаты тяжёлых запросов к Parquet **кешируются в состоянии React** по ключам из `cvHistogramMetrics.js`: в ключ входят **идентификатор прогона** (`runId` или нормализованный путь `outDir`), **снимок файла** `mtime:size` из `stat_cv_parquet_file`, параметры метрики и (для гистограммы) число бинов; для распределения — ещё `plotType` и `maxPointsPerClass`; для scatter — ось X, ось Y и лимит точек. Смена прогона или файла сбрасывает кеши. Для распределений действует **LRU-подобное ограничение** (~25 записей) по числу ключей. Пакет «все метрики» для распределений считается только в режиме **box** (один проход Python, stderr-прогресс по метрикам). Scatter в текущей версии **не** делает фоновых пресетов — только явный вызов по кнопке.

### 3.4 Импорт из CV-манифестов во вкладку «Данные»

Связка **прогон CV → черновик источника `cv_run`** в проекте (не автоматический apply).

```
ProjectEditor.jsx
  │ invoke("list_cv_run_manifests") — таблица прогонов с analysis_manifest.json
  │ выбор манифестов + measureType (например lineCenter.floorMm)
  │ invoke("build_cv_manifest_import_rows", { request: { manifestPaths, measureType } })
  ▼
lib.rs — читает manifest v2, для каждого события в events[] берёт result.<measureType> как число
  ▼
rows: [{ runId, name, points, values: number[] }]
  ▼
useProject.handleImportCvManifestRows(rows, measureType)
  │ addSourceToProject: kind "cv_run", status "draft", data.grid 1×N из values
  │ пользователь настраивает draft и жмёт «Применить» → applied → rebuildProjectPointsFromSources
```

### 3.5 Проект пола: от CSV до визуализации

```
┌──────────────────────┐
│  Файл CSV            │  (пользователь выбирает через <input type="file">)
└──────────┬───────────┘
           ▼
┌──────────────────────┐
│  useProject.js       │  parseGridFromCsv() → makeProjectSource(kind="csv", status="draft")
│  (React hook)        │  «Применить»/«Отозвать» меняют status и projectPoints source
│                      │  rebuildProjectPointsFromSources() → project.points
│                      │  normalizeProjectSchema() + localStorage
└──────────┬───────────┘
           ▼
┌──────────────────────┐
│  gridBuilder.js      │  buildGridFromProject(project) → { xs, ys, z }
└──────────┬───────────┘
           ▼
┌──────────────────────┐
│  useSolver.js        │  Режим референса:
│  (React hook)        │   • horizontal → meanZ (клиентская математика)
│                      │   • plane-lsq → fitPlaneLeastSquares (клиент)
│                      │   • col-lsq → buildColumnLSQRefGrid (клиент)
│                      │   • optimal-leveling-plane → invoke("compute_optimal_leveling_plane", { request })
│                      │       └─→ lib.rs → stdin JSON → optimal_leveling_plane.py (scipy LP)
│                      │   • supporting-plane → invoke("compute_supporting_plane", { request })
│                      │       └─→ lib.rs → stdin JSON → supporting_plane.py (scipy LP)
│                      │
│                      │  residualGrid = z_факт − z_реф
│                      │  toleranceStats = { criticalCount, maxPositive, maxNegative }
└──────────┬───────────┘
           ▼
┌──────────────────────────────┐
│  VisualizationTab.jsx        │
│   ├── SurfaceView (R3F)      │  ← surfaceGeometry + residualColors
│   ├── Heatmap2DDiscrete      │  ← остатки → цвет по порогам
│   ├── ProfileSliceView       │  ← срез по одной оси
│   ├── Legend                  │  ← цветовая шкала
│   └── ViewControls           │  ← экзаггерация, палитра, инверсия
└──────────────────────────────┘
```

### 3.6 Python-солверы (supporting / optimal)

```
useSolver.js
  │ invoke("compute_supporting_plane", {
  │   request: { xs, ys, z, centerX, centerY }
  │ })
  ▼
lib.rs → run_python_script("supporting_plane.py", stdin = JSON)
  ▼
supporting_plane.py
  │ json.load(sys.stdin) → numpy + scipy.linprog → решение LP
  │ stdout: JSON { a, b, c, centerX, centerY, centerZ, ... }
  ▼
lib.rs → десериализация в SupportingPlaneResult → фронтенд
```

(Аналогично для `optimal_leveling_plane.py` через `invoke(..., { request })`, в ответе — `cutGridMm`, `fillGridMm`, стоимости и т.д.)

---

## 4. Протоколы обмена данными

### 4.1 React ↔ Rust (Tauri invoke)

| Направление | Протокол | Сериализация |
|-------------|----------|--------------|
| JS → Rust | `invoke("command_name", { … })` | JSON (camelCase); структурированные команды часто завёрнуты в `{ request: { … } }` |
| Rust → JS | Возврат из `#[tauri::command]` | JSON (serde, camelCase через `rename_all`) |
| Ошибки | `Result<T, String>` | строка ошибки |
| Прогресс CV (фон) | `listen("cv-analysis-progress", …)` | payload см. §3.1 |

**Ключевая особенность:** для **manifest v2** Rust разбирает `events[]` вручную (`parse_manifest_v2_frames` → `CvAnalyzeFrameRaw`), затем маппит в DTO с `#[serde(rename_all = "camelCase")]` — это основной контракт UI. Отдельные поля raw-структуры по-прежнему несут `alias` для совместимости, если когда-либо десериализуются из плоского JSON.

### 4.2 Rust ↔ Python (stdin/stdout)

| Направление | Протокол | Особенности |
|-------------|----------|-------------|
| Rust → Python | stdin: JSON-строка | Один JSON-объект; при запуске из Tauri задаётся `PYTHONIOENCODING=utf-8`, `PYTHONUTF8=1` |
| Python → Rust | stdout | Для **CV job**: строки с префиксом `__FLOORVIZ_CV__` + JSON → эмитится как `cv-analysis-progress`; для **ArUco/LP**: одна JSON-строка (или `{ "error": "..." }`) |
| Python → диск | Файлы в cwd (для CV) или абсолютные пути | CSV, JSON, PNG, MP4 |
| Rust ← диск | Чтение `analysis_manifest.json` после завершения Python | `fs::read_to_string` + `serde_json::from_str` |

**Два паттерна запуска Python:**
1. **`run_python_script(name, json)`** — общий; stdin = JSON, парсит stdout.
2. **`run_python_script_in_dir(name, json, work_dir)`** — для CV-пайплайна; cwd = папка прогона, Python пишет файлы в `.`.

### 4.3 Персистенция состояния

| Данные | Хранилище | Формат | Время жизни |
|--------|-----------|--------|-------------|
| Проект пола | `localStorage` (снимок) + файл `.json` на диске | JSON | Снимок при правках; «Сохранить»/`load_project_file` — канон на диске; недавние пути в `floorviz_project_recent_paths_v1` |
| CV-прогоны | Файловая система `openCV/.runs/cv/` | JSON + CSV + PNG + MP4 | Постоянно на диске |
| ArUco-калибровка по прогону | `aruco_calibration.json` в папке прогона | JSON | Постоянно |
| Настройки UI визуализации + параметры **анализа видео** (ROI, пороги, ArUco в форме analyze) | **`userPrefsStore`** → `localStorage['floorviz_user_prefs_v1']` | JSON (Zustand `persist` + `partialize`, `version: 1`, заглушка `migrate`) | Между перезапусками приложения; **не** смешивается с `workspaceStore` и **не** в `project.json` |
| CV-сессия (кадры, статус строки, выбор видео, `cvAnalysisJob`) | **`workspaceStore`** (Zustand, без persist) | В памяти | До закрытия приложения / `resetWorkspace` |

---

## 5. Ключевые структуры данных и их путешествие

### 5.1 CvAnalyzeFrame — кадр результата CV

В **manifest v2** нет массива `frames`: есть `events[]` (лазерные события) и общий блок `calibration`. Rust собирает плоский список кадров для UI функцией `parse_manifest_v2_frames`: для каждого события подмешиваются пути артефактов, ROI, линия, мм-метрики и данные калибровки (гомография, плоскость пола).

```
Python manifest v2 (events[i])      Rust parse_manifest_v2_frames → CvAnalyzeFrameRaw → DTO (camelCase) → UI
────────────────────────────────    ───────────────────────────────────────────────────────────────────
eventId, status, videoFile          → label = "{eventId}_{status}", videoFile
tech.artifacts (rawFrame, …)        → rawFramePath, debugFramePath, debugMaskPath
tech.roi / tech.line / tech.bbox    → roi*, line*, bbox*
result.* (weightedExg, lineCenter…) → y*, lineCenter*, *_mm, floor height fields
calibration (общий для прогона)     → homographyImageToWorld, calibration*, floorHeight*
```

**Текущее состояние:** основной контракт фронтенда — `camelCase`; на диске manifest v2 использует вложенную структуру `events`/`result`/`tech`; нормализация в плоский DTO — на стороне Rust.

### 5.2 Гомография (H) — матрица 3×3

```
aruco_calibration.py
  │ cv2.findHomography → np.array 3×3
  │ → JSON: [[h00,h01,h02],[h10,h11,h12],[h20,h21,h22]]
  ▼
cv_analyze_selected.py
  │ Использует для cv2.perspectiveTransform (pixel → world мм)
  │ Сохраняет в manifest и homography_calibration.json
  ▼
lib.rs (CvAnalyzeFrame)
  │ homography_image_to_world: Option<Vec<Vec<f64>>>
  ▼
CVTab.jsx
  │ Показывает как formatMatrix3, использует для перевода px → мм в UI
```

### 5.3 Сетка высот пола

```
CSV-файл → parseGridFromCsv → source(kind="csv", status="draft", data.grid)
  ▼
Применить source → source.status="applied", source.projectPoints=[...]
  ▼
rebuildProjectPointsFromSources(project) → project.points (канон совместимости)
  ▼
buildGridFromProject → { xs: [0,5,10,...], ys: [0,5,10,...], z: [[1.2, 1.3, ...], ...] }
  ▼
useSolver: refGrid, residualGrid, toleranceStats
  ▼
Визуализация: surfaceGeometry → Three.js буферы; residualColors → цвета вершин
  ▼
Для Python-солверов: { xs, ys, z } → JSON → stdin → scipy LP → { a, b, c, cutGridMm, fillGridMm }
```

### 5.4 Мировые координаты ArUco (мм)

Единая система координат, разделяемая между `aruco_calibration`, `cv_analyze_selected`, `height_model`:

```
Начало: центр TL-маркера (top-left)
Ось X: вправо (→ TR)
Ось Y: вниз (→ BL)

Маркер: 30×30 мм, зазор между маркерами: 60 мм (по умолчанию)
Сетка 2×2: TL(0,0), TR(90,0), BL(0,90), BR(90,90)

Калибровочные константы:
  - единый источник правды: `CalibrationProfile` в `src-tauri/src/lib.rs`
  - в Python (`cv_analyze_selected.py`, `aruco_calibration.py`) в штатном потоке читаются из payload
  - локальные Python-константы используются только как аварийный fallback
```

---

## 6. Отдельные модули (не в основном потоке Tauri)

### 6.1 openCV/ standalone-скрипты

| Скрипт | Назначение | Связь с Tauri |
|--------|-----------|---------------|
| `measure_height.py` | Старый пайплайн лазерных измерений (CSV на выходе) | Нет — дублирует идеи `cv_analyze_selected` |
| `calibration.py` | Технический прогон по test video/ | Нет |
| `analyze_laser_profiles.py` | Диагностика профилей лазера | Нет |
| `analyze_laser_line_geometry.py` | Диагностика геометрии линии | Нет |
| `laser_diag.py`, `laser_diag_fixed.py` | Отладочные варианты пайплайна | Нет |
| `aruCo/marker_generator_png.py` | Генерация ArUco-платы (PNG) | Нет (утилита) |
| `aruCo/undistort.py` | Коррекция дисторсии по camera_calibration.npz | Нет |

### 6.2 floorviz-tauri/python/ утилиты

| Скрипт | Назначение | Связь с Tauri |
|--------|-----------|---------------|
| `chess_calibration.py` | Калибровка камеры по шахматной доске → `camera_calibration.npz` | Нет |
| `chess_maker.py` | Генерация шахматного паттерна | Нет |
| `marker_generator_pdf.py` | ArUco-маркеры в PDF | Нет |
| `undistort2.py` | Коррекция дисторсии | Нет |
| `cv_analyze_selected - old.py` | Архивная версия анализатора | Нет |
| `cv_analyze_selected_reworked - gemini.py`, `cv_analyze_selected_reworked gpt.py` | Экспериментальные версии | Нет |

### 6.3 whisper/

| Скрипт | Назначение |
|--------|-----------|
| `record_and_transcribe.py` | Запись и транскрипция аудио |
| `transcribe_video.py` | Транскрипция видео |

---

## 7. Зависимости между слоями (фронтенд)

```
math (чистая математика, без побочных эффектов)
  │
  ▼
logic (модель проекта, построение сетки) ─── зависит от math
  │
  ▼
rendering (Three.js геометрия, цвета) ──── зависит от math, utils/colors
  │
  ▼
stores (Zustand: workspaceStore — CV-сессия, cvAnalysisJob, импорт-черновик;
         userPrefsStore — персист визуализации + cvAnalyzeSettings)
  │      ← события Tauri (cv-analysis-progress) → applyCvAnalysisProgressEvent
  ▼
hooks (useProject, useSolver, useVizState) ── logic, math, invoke; useVizState читает/пишет userPrefsStore; useProject ↔ store при сбросе сессии
  │
  ▼
components (React UI) ──── hooks, rendering, logic, store (CVTab и др.)
```

**Алиас импорта:** `@/` → `src/` (из `vite.config.ts`).

---

## 8. Потенциальные точки улучшения (наблюдения)

### 8.1 Единый протокол данных
- **На диске (manifest v2):** вложенный JSON с полями в стиле `camelCase` / коротких ключей (`events`, `result`, `tech`); **в UI:** плоский DTO кадра в `camelCase` после `parse_manifest_v2_frames`.
- **Что ещё улучшить:** формализовать контракт (TS/specta/схема) и сократить ручные `pick`-fallback в UI там, где уже есть стабильные имена.

### 8.2 Хранение состояния
- Снимок проекта в `localStorage` + сохранение в файл через Tauri; недавние пути — отдельный ключ `floorviz_project_recent_paths_v1`.
- CV-прогоны на диске в `openCV/.runs/cv/`; с проектом связаны через импорт манифестов (`cv_run`), но это не единый «проектный» файл со встроенными прогонами.
- **Персист пользовательских prefs:** `userPrefsStore` — визуализация + `cvAnalyzeSettings`; отдельно от проекта и от `workspaceStore`.
- **Предложение:** при росте — file-backed проект + ссылки на `run_id`; при необходимости — экспорт/импорт prefs или привязка prefs к профилю проекта.

### 8.3 Связь CV → Проект пола
- Реализован импорт рядов из `analysis_manifest.json`: `list_cv_run_manifests` → `build_cv_manifest_import_rows` → `handleImportCvManifestRows` → источники `kind: "cv_run"`, `draft`, сетка 1×N из выбранного `measureType`.
- Полная геопривязка к плану пола (X/Y в см без ручного draft) не автоматизирована.
- **Предложение:** при необходимости — мастер сопоставления координат и предпросмотр до apply.

### 8.4 Дублирование констант
- Основные калибровочные значения централизованы в Rust `CalibrationProfile`.
- В Python для штатного запуска используется payload; fallback-константы оставлены аварийно.
- **Открытый вопрос:** вынести профиль в внешний конфиг/файл проекта при переходе на file-backed storage.

### 8.5 Python-запуск
- Каждый вызов Python — новый процесс (`Command::new`). Для LP-солверов (мелкие задачи) это overhead.
- **Предложение:** для мелких скриптов (plane solvers) — переписать на Rust (linprog или nalgebra), оставить Python только для CV (тяжёлый OpenCV).

### 8.6 Долгий CV-анализ
- Основной путь: **фоновый поток** + события `cv-analysis-progress`; UI не блокируется на всё время Python; один активный job (`CV_ANALYSIS_IN_FLIGHT` в Rust).
- LP-солверы и ArUco по-прежнему синхронные в рамках одного `invoke`.
- **Обрыв UI:** Python может продолжить работу без фронта; после перезапуска в DEV в консоли подсказка по `list_cv_incomplete_runs` (папки без manifest).

### 8.7 Standalone-скрипты в openCV/
- Дублируют функционал `cv_analyze_selected.py` (те же идеи: ExG, ROI, события) — но с другими параметрами и форматами.
- **Предложение:** либо интегрировать как режимы основного пайплайна, либо пометить как deprecated.

### 8.8 Отсутствие типизации на фронтенде
- Весь фронтенд — JS (не TypeScript). Нет TypeScript-определений для Tauri-команд.
- **Предложение:** миграция на TS + auto-generated types из Rust (tauri-specta или ручные `.d.ts`).

### 8.9 Глобальное состояние сессии
- **Zustand** (`workspaceStore`): CV-сессия (кадры, статус анализа), объект **`cvAnalysisJob`** (фаза, прогресс, runId/outDir), черновик импорта CV, список прогонов; сброс при «Новый проект».
- **`userPrefsStore`**: персист настроек визуализации и формы параметров CV-анализа (отдельный слой).
- Тяжёлая бизнес-логика проекта остаётся в `logic` + `useProject`.

---

## 9. Схема «кровеносной системы» (итоговая)

```
╔══════════════════════════════════════════════════════════════════════════════╗
║                           ПОЛЬЗОВАТЕЛЬСКИЙ ВВОД                            ║
║  Видео MP4     CSV-файл     Параметры UI     JSON-проект     Медиа-папка  ║
╚══════════╤═══════╤══════════════╤═══════════════╤══════════════╤═══════════╝
           │       │              │               │              │
           ▼       ▼              ▼               ▼              ▼
╔══════════════════════════════════════════════════════════════════════════════╗
║                         REACT UI (src/components)                          ║
║                                                                            ║
║  ┌──────────┐   ┌──────────────┐   ┌─────────────────────┐                ║
║  │ CVTab    │   │ProjectEditor │   │ VisualizationTab    │                ║
║  │ +store   │   │ CSV,манифест │   │  ├─SurfaceView(R3F) │                ║
║  │ Файлы,   │   │ импорт CV    │   │  ├─Heatmap2D       │                ║
║  │ Превью,  │   │ Сетка,Точки  │   │  ├─ProfileSlice    │                ║
║  │ Оверлеи  │   │              │   │  └─Legend,Controls  │                ║
║  └────┬─────┘   └──────┬───────┘   └────────┬────────────┘                ║
║       │                │                     │                             ║
║       │    workspaceStore + userPrefsStore ← listen(cv-analysis-progress)  ║
║       │                │                     │                             ║
║       │         ┌──────┴───────┐      ┌──────┴──────┐                     ║
║       │         │ useProject   │      │ useSolver   │ ← useVizState(prefs)║
║       │         │ (schema +    │      │ (math +     │                     ║
║       │         │  source model│      │  Tauri LP)  │                     ║
║       │         │  + rebuild   │      │             │                     ║
║       │         │  points)     │      │             │                     ║
║       │         └──────────────┘      └──────┬──────┘                     ║
╚═══════╤══════════════════════════════════════╤════════════════════════════╝
        │ invoke()          listen(cv-analysis-progress)
        ▼                                      ▼
╔══════════════════════════════════════════════════════════════════════════════╗
║                        RUST BACKEND (src-tauri/lib.rs)                     ║
║                                                                            ║
║  Команды:  list_cv_videos, start_cv_analysis, analyze_cv_videos (sync),   ║
║            list_cv_run_manifests, list_cv_incomplete_runs,                 ║
║            build_cv_manifest_import_rows, detect_aruco_on_frame,          ║
║            detect_aruco_video_sampled, read_image_data_url,               ║
║            list_media_files, load_project_file, save_project_file,        ║
║            compute_supporting_plane, compute_optimal_leveling_plane         ║
║                                                                            ║
║  События:  emit("cv-analysis-progress", …) — прогресс/финал CV job        ║
║                                                                            ║
║  Внутреннее: resolve_python_script, run_python_script,                    ║
║            run_python_script_in_dir, create_unique_cv_run_dir,            ║
║            list_debug_frames, parse_manifest_v2_frames,                   ║
║            save_aruco_calibration_to_run_dir                                ║
╚═══════╤════════════════════════════╤═════════════════════════════════════╝
        │ stdin JSON                 │ stdin JSON
        │ + cwd = run_dir            │
        ▼                            ▼
╔═══════════════════╗    ╔═══════════════════════════════╗
║   CV PYTHON        ║    ║   SOLVER PYTHON               ║
║                    ║    ║                               ║
║ cv_analyze_        ║    ║ supporting_plane.py           ║
║   selected.py      ║    ║ optimal_leveling_plane.py     ║
║   ├─ aruco_        ║    ║                               ║
║   │  calibration   ║    ║ stdin: {xs,ys,z,...}          ║
║   └─ height_model  ║    ║ stdout: {a,b,c,cutGrid,...}  ║
║                    ║    ║                               ║
║ stdin: {inputs,    ║    ╚═══════════════════════════════╝
║  aruco params,...} ║
║ stdout: __FLOORVIZ_CV__ JSON (прогресс) ║
║ disk: manifest,    ║
║  CSV, PNG, JSON    ║
╚════════╤═══════════╝
         │ файлы
         ▼
╔══════════════════════════════════════════╗
║   ФАЙЛОВАЯ СИСТЕМА (openCV/)            ║
║                                         ║
║   videos/          ← входные видео      ║
║   .runs/cv/<id>/   ← результаты прогонов║
║     ├─ analysis_manifest.json           ║
║     ├─ homography_calibration.json      ║
║     ├─ laser_technical_fixed.csv        ║
║     ├─ aruco_calibration.json           ║
║     ├─ debug_frames_fixed/              ║
║     └─ cv_pipeline_log.txt              ║
╚═════════════════════════════════════════╝
```

---

*Документ синхронизирован с текущим кодом: async CV (`start_cv_analysis`, события, `cvAnalysisJob`), `userPrefsStore` (виз + analyze settings), `list_cv_incomplete_runs`, manifest v2, Zustand workspace, файлы проекта, импорт манифестов. При смене контрактов — обновить §3.1, §4.3, §5.1 и список команд в §9.*
