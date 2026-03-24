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
| Манифест кадров для UI | `openCV/.runs/cv/<run_id>/analysis_manifest.json` | JSON: `{frames: [...], debugScanVideos: [...]}` |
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
| Текущий проект | `localStorage['floorviz_project_v1']` | JSON-строка |
| Список сохранённых проектов | `localStorage['floorviz_projects_v1']` | JSON-объект (`{ [projectId]: project }`) |
| Импорт CSV | Файловый диалог браузера | CSV |
| Экспорт/открытие проекта | Файловый диалог (`<input type="file">`) | JSON |
| Медиа-папка (просмотр) | Произвольная папка на диске | видео/фото |

#### Структура проекта (JS)
```
{
  id, schemaVersion, version, name, createdAt, updatedAt,
  zUnits: "mm" | "cm",
  mediaFolder: "...",
  surface: { widthCm, heightCm, gridStepCm, coverageMode, alphaRadiusCm, levelingToleranceMm, levelingCutCost, levelingFillCost },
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

#### Данные (в памяти, не персистятся)
| Что | Откуда | Формат |
|-----|--------|--------|
| Сетка `{xs, ys, z}` | `buildGridFromProject(project)` | JS-объект: `xs: number[], ys: number[], z: (number|null)[][]` |
| Референс-плоскость | `useSolver` (клиентская математика или Tauri → Python) | Коэффициенты `a, b, c` плоскости |
| Остатки Δ | `useSolver` | 2D-массив `residualGrid` |
| Статистика допусков | `useSolver` | `criticalCount`, `maxPositive`, `maxNegative` |
| Cut/fill сетки | Tauri → `optimal_leveling_plane.py` | `cutGridMm[][]`, `fillGridMm[][]` |
| Состояние UI визуализации | `useVizState` (React state) | палитра, экзаггерация, пороги, камера, hover и т.д. |

---

## 3. Потоки данных — как информация движется

### 3.1 CV-пайплайн: от видео до результатов в UI

```
┌─────────────┐     invoke("list_cv_videos")      ┌──────────┐    fs::read_dir     ┌──────────────┐
│  CVTab.jsx  │ ◄──────────────────────────────── │  lib.rs  │ ◄──────────────── │ openCV/videos │
│  (React)    │     Vec<MediaFileEntry>            │  (Rust)  │                    └──────────────┘
└──────┬──────┘                                    └──────────┘
       │
       │ invoke("analyze_cv_videos", { request })
       │   request = { selectedPaths, roiCenterWidthPercent, exgThreshold,
       │               markerSizeMm, gapMm, arucoDictName, ... }
       ▼
┌──────────┐  1. Валидация путей (под openCV/videos)
│  lib.rs  │  2. Создание openCV/.runs/cv/<run_id>/
│  (Rust)  │  3. Формирование JSON-пейлоада
└──────┬───┘  4. Запуск: python cv_analyze_selected.py (cwd = run_dir, stdin = JSON)
       │
       │  stdin: JSON
       ▼
┌──────────────────────┐
│ cv_analyze_selected.py│  Импортирует:
│  (Python, OpenCV)     │   ├── aruco_calibration.find_homography_for_video_analysis()
│                       │   └── height_model.fit_height_plane_robust()
│  Для каждого видео:   │
│  1. Поиск гомографии  │  ← ArUco-маркеры на первых N кадрах
│  2. Цикл по кадрам    │  ← ExG-маска, connected components, fitLine
│  3. Детекция событий  │  ← laser on/off, gap-объединение
│  4. Финализация       │  ← плато, консенсус, представительный кадр
│  5. Перевод в мм      │  ← H × pixel → world мм + height_model
└──────────┬───────────┘
           │
           │  Пишет файлы в cwd (= run_dir):
           │    analysis_manifest.json, laser_technical_fixed.csv,
           │    homography_calibration.json, debug PNG/MP4, логи
           ▼
┌──────────┐  5. Читает analysis_manifest.json (или сканирует debug_frames_fixed/)
│  lib.rs  │  6. Формирует CvAnalyzeResult { run_id, out_dir, frames }
└──────┬───┘
       │  → CvAnalyzeResult
       ▼
┌─────────────┐  7. Отображает: список кадров, превью (data URL),
│  CVTab.jsx  │     SVG-оверлеи (лазер, ArUco), числовые метрики
└─────────────┘
```

**Формат stdin-пейлоада для `cv_analyze_selected.py`** (JSON, camelCase):
```json
{
  "inputs": ["/abs/path/video1.mp4", "/abs/path/video2.mp4"],
  "outDir": "/abs/path/openCV/.runs/cv/run_id",
  "roiCenterWidthPercent": 40,
  "roiYStartPercent": 20, "roiYEndPercent": 40,
  "minG": 80, "exgThreshold": 30,
  "minMaskPixels": 50, "maxGapFrames": 3, "minEventFrames": 2, "minGoodFrames": 3,
  "saveDebugPngOk": true, "saveDebugPngBad": true, "saveDebugMask": true, "saveDebugVideo": false,
  "markerSizeMm": 30, "gapMm": 60,
  "arucoDictName": "DICT_4X4_50", "expectedMarkers": 4,
  "initialCalibrationFrameCount": 20,
  "maxMeanAbsErrorCenterDistanceMm": 0.01
}
```

### 3.2 ArUco по одному кадру (интерактивно)

```
CVTab.jsx
  │ invoke("detect_aruco_on_frame", { imagePath, markerSizeMm, ... })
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
  │ invoke("detect_aruco_video_sampled", { videoPaths, frameStride, ... })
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

### 3.4 Проект пола: от CSV до визуализации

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
│                      │   • optimal-leveling-plane → invoke("compute_optimal_leveling_plane")
│                      │       └─→ lib.rs → stdin JSON → optimal_leveling_plane.py (scipy LP)
│                      │   • supporting-plane → invoke("compute_supporting_plane")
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

### 3.5 Python-солверы (supporting / optimal)

```
useSolver.js
  │ invoke("compute_supporting_plane", {
  │   xs: [...], ys: [...], z: [[...], ...],
  │   centerX, centerY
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

(Аналогично для `optimal_leveling_plane.py`, но с полями `cutGridMm`, `fillGridMm`, стоимостями.)

---

## 4. Протоколы обмена данными

### 4.1 React ↔ Rust (Tauri invoke)

| Направление | Протокол | Сериализация |
|-------------|----------|--------------|
| JS → Rust | `invoke("command_name", { args })` | JSON (camelCase) |
| Rust → JS | Возврат из `#[tauri::command]` | JSON (serde, camelCase через `rename_all`) |
| Ошибки | `Result<T, String>` | строка ошибки |

**Ключевая особенность:** `CvAnalyzeFrame` в Rust сейчас реализован как двухшаговая схема:
- вход из `analysis_manifest.json` читается через raw-структуру с `snake_case` полями и `alias` для `camelCase`;
- в UI отдаётся DTO с `#[serde(rename_all = "camelCase")]` (основной контракт фронтенда).

### 4.2 Rust ↔ Python (stdin/stdout)

| Направление | Протокол | Особенности |
|-------------|----------|-------------|
| Rust → Python | stdin: JSON-строка | Один JSON-объект; `PYTHONIOENCODING=utf-8` |
| Python → Rust | stdout: JSON-строка (или `{ "error": "..." }`) | Парсится как `serde_json::Value` или типизированная структура |
| Python → диск | Файлы в cwd (для CV) или абсолютные пути | CSV, JSON, PNG, MP4 |
| Rust ← диск | Чтение `analysis_manifest.json` после завершения Python | `fs::read_to_string` + `serde_json::from_str` |

**Два паттерна запуска Python:**
1. **`run_python_script(name, json)`** — общий; stdin = JSON, парсит stdout.
2. **`run_python_script_in_dir(name, json, work_dir)`** — для CV-пайплайна; cwd = папка прогона, Python пишет файлы в `.`.

### 4.3 Персистенция состояния

| Данные | Хранилище | Формат | Время жизни |
|--------|-----------|--------|-------------|
| Проект пола | `localStorage` | JSON | Сессия браузера; ручной экспорт в `.json` |
| CV-прогоны | Файловая система `openCV/.runs/cv/` | JSON + CSV + PNG + MP4 | Постоянно на диске |
| ArUco-калибровка по прогону | `aruco_calibration.json` в папке прогона | JSON | Постоянно |
| Настройки UI визуализации | React state (в памяти) | — | Только текущая сессия |
| Настройки CV-анализа | React state (в памяти) | — | Только текущая сессия |

---

## 5. Ключевые структуры данных и их путешествие

### 5.1 CvAnalyzeFrame — кадр результата CV

Создаётся в Python (`analysis_manifest.json` → `frames[i]`), читается в Rust как raw-структура, затем преобразуется в DTO и отдаётся в JS.

```
Python manifest                    Rust raw (Deserialize)                     Rust DTO/JS (camelCase)
──────────────                     ─────────────────────                       ───────────────────────
raw_frame_path            →        raw_frame_path (+ alias rawFramePath)  →   rawFramePath
debug_frame_path          →        debug_frame_path (+ alias debugFramePath) → debugFramePath
debug_mask_path           →        debug_mask_path (+ alias debugMaskPath) →   debugMaskPath
video_file                →        video_file (+ alias videoFile)          →   videoFile
homography_image_to_world →        homography_image_to_world (+ alias ...)  →   homographyImageToWorld
... (~30+ полей ROI/линии/bbox/мм-координат с тем же паттерном)
```

**Текущее состояние:** основной контракт фронтенда — `camelCase`; совместимость с `snake_case` поддерживается на этапе чтения manifest в Rust (через `alias`), а не как отдельный публичный контракт UI.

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
| `cv_analyze_selected_reworked*.py` | Экспериментальные версии | Нет |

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
hooks (useProject, useSolver, useVizState) ── зависит от logic, math, Tauri invoke
  │
  ▼
components (React UI) ──── зависит от hooks, rendering, logic (через пропсы)
```

**Алиас импорта:** `@/` → `src/` (из `vite.config.ts`).

---

## 8. Потенциальные точки улучшения (наблюдения)

### 8.1 Единый протокол данных
- **snake_case vs camelCase:** Python по-прежнему пишет `snake_case` в manifest, но Rust нормализует это в `camelCase` DTO для UI. То есть внешний контракт фронтенда уже в основном унифицирован.
- **Что ещё улучшить:** формализовать этот контракт в одном месте (типизация/схема) и убрать остаточные fallback-риды в UI там, где они больше не нужны.

### 8.2 Хранение состояния
- Проект в localStorage уже имеет `schemaVersion` и нормализацию схемы, но ограничения localStorage (размер/синхронизация) остаются.
- CV-результаты на диске, проект в localStorage — **два разных мира**, не связанных между собой.
- Настройки UI визуализации и CV **не персистятся** — теряются при перезагрузке.
- **Предложение:** единое хранилище (файл `.floorviz` или SQLite через Tauri) для проекта + ссылок на прогоны + настроек.

### 8.3 Связь CV → Проект пола
- Сейчас результаты CV (мм-координаты) **не передаются** автоматически в проект пола (вкладка «Данные»).
- В UI есть заготовка блока «Медиа и распознавание», но без полноценного review/apply пайплайна в sources.
- **Предложение:** pipeline CV → извлечение точек (x_mm, y_mm, z_mm) → draft для проекта.

### 8.4 Дублирование констант
- Основные калибровочные значения централизованы в Rust `CalibrationProfile`.
- В Python для штатного запуска используется payload; fallback-константы оставлены аварийно.
- **Открытый вопрос:** вынести профиль в внешний конфиг/файл проекта при переходе на file-backed storage.

### 8.5 Python-запуск
- Каждый вызов Python — новый процесс (`Command::new`). Для LP-солверов (мелкие задачи) это overhead.
- **Предложение:** для мелких скриптов (plane solvers) — переписать на Rust (linprog или nalgebra), оставить Python только для CV (тяжёлый OpenCV).

### 8.6 Синхронный вызов Python из Rust
- `run_python_script` блокирует Tauri command handler. Длинный CV-анализ (35+ секунд) блокирует UI.
- **Предложение:** async с progress events (Tauri events / channels).

### 8.7 Standalone-скрипты в openCV/
- Дублируют функционал `cv_analyze_selected.py` (те же идеи: ExG, ROI, события) — но с другими параметрами и форматами.
- **Предложение:** либо интегрировать как режимы основного пайплайна, либо пометить как deprecated.

### 8.8 Отсутствие типизации на фронтенде
- Весь фронтенд — JS (не TypeScript). Нет TypeScript-определений для Tauri-команд.
- **Предложение:** миграция на TS + auto-generated types из Rust (tauri-specta или ручные `.d.ts`).

### 8.9 Отсутствие центрального «состояния приложения»
- Нет Redux/Zustand/Context; всё — локальные useState в хуках и компонентах.
- CV-состояние (>500 строк useState в CVTab.jsx) **не разделяется** с другими вкладками.
- **Предложение:** выделить CV-стейт в отдельный хук/стор; ввести лёгкий глобальный стор для cross-tab данных.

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
║  │          │   │              │   │  ├─SurfaceView(R3F) │                ║
║  │ Файлы,   │   │ Проект,CSV,  │   │  ├─Heatmap2D       │                ║
║  │ Превью,  │   │ Сетка,Точки  │   │  ├─ProfileSlice    │                ║
║  │ Оверлеи  │   │              │   │  └─Legend,Controls  │                ║
║  └────┬─────┘   └──────┬───────┘   └────────┬────────────┘                ║
║       │                │                     │                             ║
║       │         ┌──────┴───────┐      ┌──────┴──────┐                     ║
║       │         │ useProject   │      │ useSolver   │ ← useVizState       ║
║       │         │ (schema +    │      │ (math +     │                     ║
║       │         │  source model│      │  Tauri LP)  │                     ║
║       │         │  + rebuild   │      │             │                     ║
║       │         │  points)     │      │             │                     ║
║       │         └──────────────┘      └──────┬──────┘                     ║
╚═══════╤══════════════════════════════════════╤════════════════════════════╝
        │ invoke()                             │ invoke()
        ▼                                      ▼
╔══════════════════════════════════════════════════════════════════════════════╗
║                        RUST BACKEND (src-tauri/lib.rs)                     ║
║                                                                            ║
║  Команды:  list_cv_videos, analyze_cv_videos, detect_aruco_on_frame,      ║
║            detect_aruco_video_sampled, read_image_data_url,                ║
║            compute_supporting_plane, compute_optimal_leveling_plane,       ║
║            list_media_files                                                ║
║                                                                            ║
║  Функции:  resolve_python_script, run_python_script,                      ║
║            run_python_script_in_dir, create_unique_cv_run_dir,            ║
║            list_debug_frames, save_aruco_calibration_to_run_dir           ║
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
║ stdout: прогресс   ║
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

*Документ актуализирован: 2026-03-24. Для актуализации — пересмотреть при изменении архитектуры.*
