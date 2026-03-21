# Архитектура проекта FloorViz (floorviz-tauri)

## Функционал приложения

**FloorViz** — настольное приложение для **анализа ровности пола** и **обработки видео с лазерной линией** на поверхности (например, для оценки плоскости и геометрии зоны с маркерами ArUco).

Что умеет:

- **Вкладка «CV»** (компьютерное зрение):
  - загрузка списка видео из папки **`openCV/videos`**;
  - **анализ выбранных роликов**: детекция лазера по кадрам, выделение событий (включения линии), метрики по плато/стабильности;
  - **калибровка гомографии** по маркерам ArUco (поиск лучшей матрицы на первых кадрах и при необходимости на кадре с лазером), перевод координат линии из **пикселей в миллиметры**;
  - сохранение отчётов (**CSV**, **analysis_manifest.json**, **homography_calibration.json**, отладочные кадры);
  - **просмотр** raw / overlay / mask, **ручная разметка** точек, **ArUco** на текущем кадре (SVG-оверлей) и опционально **обход всего видео** с выборкой кадров для статистики по калибровке.

- **Вкладка «Данные»**:
  - работа с **проектом** измерений: сетка точек, черновик поверхности, импорт **CSV**;
  - редактирование параметров и сетки для последующей визуализации.

- **Вкладка «Визуализация»**:
  - **3D-поверхность** и **2D-теплокарты** остатков относительно выбранной референс-плоскости;
  - расчёт **опорной плоскости** (под плиту) и **оптимального выравнивания** (cut/fill, стоимость) через Python-солверы;
  - срезы, легенда, настройки цветовой шкалы и допусков.

Инструменты в репозитории (Python): генерация маркеров/шахматных калибровок, утилиты — по необходимости, не все встроены в основной UI.

---

Приложение: **Tauri** (оболочка **Rust** + фронтенд **React/Vite**). Часть тяжёлых расчётов вынесена в **Python** (OpenCV, NumPy) и вызывается из Rust по stdin/stdout.

Высокоуровневые слои фронтенда: **math → logic → rendering → hooks → components**. Отдельно: **Tauri commands** (`src-tauri`) и **Python** (`python/`).

---

## Реализация: алгоритмы и потоки данных

Ниже — **как** реализованы ключевые функции (без полного перечисления констант; детали — в исходниках).

### 1. Анализ видео: лазерная линия (`python/cv_analyze_selected.py`)

1. **Открытие видео** (или временный mp4 из одного изображения). Перед основным циклом вызывается **`find_homography_for_video_analysis`** (см. §2) — одна матрица **H** (image→world, мм) на всё видео при успехе.
2. **Кадры**: с шагом `FRAME_STRIDE` (обычно каждый кадр) читается кадр, в **центральной полосе ROI** (`CENTER_ROI_FRAC` ширины кадра) строится обработка без вертикальной подрезки всего кадра, кроме маски сверху (`IGNORE_TOP_PX`).
3. **Маска лазера**: по каналам BGR считаются **ExG = 2G−R−B** и суммарная яркость; пороговые условия «зелёный лазер» (ExG и ядро по высокой интенсивности), объединение, **median blur**, обнуление верхней полосы кадра.
4. **Connected components**: отфильтровываются мелкие области; кандидаты в полосе по **Y** (`PLATEAU_MIN_Y` … `PLATEAU_MAX_Y`); у каждого компонента считается **score** (площадь, положение, близость к центру ROI) — выбирается один «лазерный» компонент.
5. **Метрики по маске**: взвешенная **Y** по карте ExG (или медиана), **ridge** по столбцам, подпиксельный центр по Gauss-подобному профилю, **аппроксимация прямой** `cv2.fitLine` по точкам маски, оценка «толщины» полосы и остатков регрессии.
6. **Детекция «лазер включён»**: число пикселей маски ≥ порога → кадр относится к текущему **событию**; при пропаде лазера на ≤ `MAX_GAP_FRAMES` кадров событие не разрывается.
7. **Завершение события**: из кадров события отбираются «хорошие» по критериям плато (маска, полоса, остаток линии, размах по X и т.д.), затем **консенсус-подмножество** кадров с близкой высотой линии; по нему считаются агрегированные метрики и **представительный кадр** для сохранения PNG.
8. **Перевод в мм**: если **H** есть, центр линии в координатах полного кадра преобразуется **`cv2.perspectiveTransform`** в мм для отчёта и manifest.

Итог: CSV + `analysis_manifest.json` + отладочные изображения; гомография дублируется в записях manifest и в `homography_calibration.json`.

### 2. Поиск гомографии на видео (`aruco_calibration.find_homography_for_video_analysis`)

Используется **только для пайплайна анализа видео** (не для кнопки «Aruco» по одному кадру).

1. Кадры **0 … N−1** (`initial_frame_count`, по умолчанию 20): на каждом вызывается **`_calibrate_from_frame`** (см. §3). Среди кадров с `ok` и **mean_abs_error_center_distance_mm ≤ порога** выбирается кандидат с **минимальной** MAE (при равенстве — меньший индекс кадра).
2. Если подходящих нет — с начала видео ищется **первый кадр**, где переданный **`laser_detector`** (в `cv_analyze_selected` это `analyze_frame(...)["laser_detected"]`) истинен; на нём одна попытка калибровки с тем же порогом MAE.
3. В конце **`VideoCapture`** перематывается в начало для основного цикла лазера.

### 3. Калибровка ArUco по одному кадру (`aruco_calibration._calibrate_from_frame`)

1. **`cv2.aruco.detectMarkers`** (или `ArucoDetector` в OpenCV 4.7+).
2. Ожидается **не меньше** `expected_markers` (часто 4); маркеры упорядочиваются по углам (**TL, TR, BR, BL** в мировой модели сетки).
3. **Мир**: известные размеры маркера и зазора в мм; строятся мировые координаты центров и углов.
4. **`cv2.findHomography`** по **центрам** → основная **H** (image→world); опционально отдельная H по **16 углам** с RANSAC.
5. **Оценка**: перенос углов в мир, сравнение размеров маркера и расстояний между центрами с эталоном; в summary — **mean_abs_error_center_distance_mm** и др.

Кнопка **«Aruco»** в UI вызывает тот же пайплайн через **`calibrate_from_image_path`** (один файл). **«Видео»** — **`calibrate_video_sampled_frames`**: каждый `frame_stride`-й кадр, без логики «лучший из 20».

### 4. Проект пола, сетка, альфа-форма (`logic` + `math`)

- **`buildGridFromProject`**: по точкам измерений и настройкам поверхности строится регулярная сетка **Z(X,Y)** (интерполяция/агрегация по ячейкам — в `gridBuilder.js`).
- **`alphaShape.js`**: по набору точек в 2D строится **Делоне**, затем **α-shape** — чтобы определить область покрытия и проверки «точка внутри измеренной области».
- **`planeFit.js`**: МНК-плоскость **z = ax + by + c** по конечному набору точек; построение опорных сеток для визуализации.

### 5. Референс-плоскость и остатки (`useSolver.js` + `math`)

На входе — сетка высот с учётом **zOffset** (`gridWithOffset`).

| Режим `refMode` | Идея |
|-----------------|------|
| **horizontal** | Референс — константа **mean Z** по всем конечным точкам сетки. |
| **plane-lsq** | Одна плоскость МНК по всем точкам: **`fitPlaneLeastSquares`** в `planeFit.js`. |
| **col-lsq** (столбцы) | Для каждого **X** отдельная линейная модель **z по Y** (`buildColumnLSQRefGrid`). |
| **optimal-leveling-plane** | Референс берётся из результата **§7** — плоскость, минимизирующая стоимость снятия/насыпки (после асинхронного вызова Tauri). |

**Остатки**: для каждой ячейки **Δ = (z_факт − z_реф) · unitToMm** (см/мм), с опцией инверсии знака; далее теплокарты и 3D используют эту сетку.

### 6. Опорная плоскость под плиту (`supporting_plane.py`)

Задача в координатах, с центром в `(centerX, centerY)`: найти плоскость **z = a(x−cx) + b(y−cy) + c**, которая **не выше** измеренных точек (опор под плиту), с минимизацией смещения (формулируется как **линейное программирование**, `scipy.optimize.linprog`). На выходе — коэффициенты и статистика зазоров.

### 7. Оптимальное выравнивание (`optimal_leveling_plane.py`)

На дискретной сетке точек с высотами в **мм** задаётся **допуск**, **стоимость снятия** и **насыпки**. Строится **большая LP-задача**: переменные — коэффициенты плоскости плюс величины **cut/fill** на каждой точке; целевая функция — суммарная стоимость. Решатель — `linprog`. Возвращаются плоскость, сетки **cutGridMm** / **fillGridMm**, суммарные объёмы и стоимость — для отображения и для режима референса **optimal-leveling-plane**.

### 8. Визуализация 3D и теплокарт (`rendering` + компоненты)

- **`surfaceGeometry.js`**: по сетке строятся вершины и индексы треугольников для Three.js, нормали.
- **`residualColors.js`**: отображение остатков в цвет по выбранной палитре и шкале.
- **`Heatmap`**: растровая 2D-карта остатков; дискретная версия — для классов допусков.

### 9. Интеграция UI ↔ Rust ↔ Python

- **Анализ видео**: Rust копирует файлы в изолированный run, `cwd` = эта папка, stdin JSON с параметрами гомографии → **`cv_analyze_selected.py`** пишет файлы в `cwd` → Rust читает **`analysis_manifest.json`** и отдаёт кадры в React.
- **Aruco по кадру / по видео**: stdin JSON в **`aruco_calibration.py`**; при кадре Rust дополнительно мержит результат в **`aruco_calibration.json`** в найденной папке прогона.
- **Плоскости**: JSON с сеткой **xs, ys, z** в stdin соответствующего `.py`.

---

## Корень `floorviz-tauri/`

| Путь | Назначение |
|------|------------|
| `src/` | React UI, хуки, математика пола, визуализация 3D/теплокарт |
| `src-tauri/` | Rust: окно, команды, запуск Python, чтение `openCV/` |
| `python/` | Скрипты анализа видео, ArUco, опорной и оптимальной плоскости |
| `vite.config.ts`, `package.json` | Сборка фронтенда |
| `tauri.conf.json` (в `src-tauri/`) | Конфигурация Tauri |

Рабочие данные для CV: вне репозитория обычно используется дерево **`openCV/`** (видео, результаты прогонов `.runs/cv/…`), пути к нему ищет Rust (`resolve_cv_videos_dir`, `resolve_cv_root_dir`).

---

## Фронтенд: `src/`

### `src/math/`
Чистая математика и геометрия. Без React, DOM, Three.js.

| Файл | Содержимое |
|------|------------|
| **geometry.js** | `triangleCircumradius`, `pointInTriangle2D`, `pointOnSegment2D`, `buildCenteredEdges`, `locateCenteredIndex` |
| **alphaShape.js** | `buildAlphaShapeCoverage`, `alphaShapeContains` (на основе Delaunay) |
| **planeFit.js** | `fitPlaneLeastSquares`, `fitLineLeastSquares`, `buildColumnLSQRefGrid`, `meanZ`, сетки плоскостей, опорная линия по правилу |
| **index.js** | Фасад: импорт только через `@/math` |

### `src/logic/`
Модель данных проекта пола и построение сетки.

| Файл | Содержимое |
|------|------------|
| **projectModel.js** | `makeProject`, `projectFromObject`, `mergeMeasuredPoints`, `inferDraftFromAppliedPoints`, нормализация настроек поверхности |
| **gridBuilder.js** | `buildGridFromProject`, `gridToMeasuredPoints`, `transformGridPoints`, `countFiniteGridPoints`, `buildLevelingWorkSummary` |
| **csvParser.js** | `parseGridFromCsv` (реэкспорт из utils) |
| **index.js** | Фасад |

### `src/rendering/`
Three.js и визуализация поверхности.

| Файл | Содержимое |
|------|------------|
| **surfaceGeometry.js** | `buildSurfaceGeometry` (позиции, индексы, нормали) |
| **residualColors.js** | `buildResidualColors`, `getResidualDisplayColor` |
| **index.js** | Фасад |

### `src/hooks/`
Связка React с logic/math и Tauri (для вкладки визуализации).

| Файл | Содержимое |
|------|------------|
| **useProject.js** | Состояние проекта, сохранение, импорт CSV, сетка, обработчики проектов |
| **useSolver.js** | Смещение Z, референс-плоскости (через Tauri + Python), остатки Δ, опорная плита, оптимальное выравнивание, статистика допусков — данные для «Визуализация» |
| **useVizState.js** | UI визуализации: экзаггерация высоты, палитра, инверсии, пороги, режим камеры, hover |

### `src/utils/`
| Файл | Содержимое |
|------|------------|
| **csv.js** | Парсинг/экспорт CSV для сетки |
| **colors.js** | Вспомогательные цвета для рендера |
| **diagnostic.js** | Диагностика (опционально) |

### `src/components/`
Только React UI. Математика сетки — в logic/math через хуки.

| Папка / файл | Содержимое |
|----------------|------------|
| **Editor/ProjectEditor.jsx** | Редактор проекта: сетка, точки, настройки (вкладка «Данные») |
| **VisualizationTab.jsx** | Вкладка «Визуализация»: 3D, теплокарты, профиль, связка с `useSolver` / `useVizState` |
| **CVTab.jsx** | Вкладка **CV**: список видео из `openCV/videos`, анализ выбранных файлов, просмотр кадров, лазерный SVG overlay, ArUco (текущий кадр / «Видео» stride), метрики кадра |
| **ThreeView/** | `SurfaceView`, `ProfileSliceView`, `Legend`, `ViewControls` — 3D и срез |
| **Heatmap/** | `Heatmap2D`, `Heatmap2DDiscrete`, `heatmapUtils.js` — 2D тепловые карты остатков |

### `src/App.jsx`
Корень: вкладки рабочей области (`CV` / `Данные` / `Визуализация`), подключение `useProject`, `useVizState`, `useSolver`, рендер `CVTab`, `ProjectEditor`, `VisualizationTab`.

### `src/main.jsx`
Точка входа React.

### Зависимости между слоями (фронт)

- **math** — не зависит от других слоёв
- **logic** — от **math** (alphaShape, geometry)
- **rendering** — от **math** (`meanZ`), **utils/colors**
- **hooks** — от **logic** и (для useSolver) **math**
- **components** — от **logic**, **rendering**, **math** только через пропсы/хуки

Импорт в коде: алиас `@/` (например `import { fitPlaneLeastSquares } from '@/math'`).

---

## Бэкенд: `src-tauri/`

### `src-tauri/src/main.rs`
Точка входа Tauri.

### `src-tauri/src/lib.rs`
Регистрация команд и вспомогательные функции:

| Команда / блок | Назначение |
|----------------|------------|
| **greet** | пример (демо) |
| **list_media_files** | список медиафайлов в указанной папке |
| **list_cv_videos** | список файлов в `openCV/videos` |
| **analyze_cv_videos** | копирует выбранные видео в изолированную папку прогона, запускает `cv_analyze_selected.py` с JSON в stdin, читает `analysis_manifest.json` → отдаёт кадры в UI |
| **read_image_data_url** | чтение картинки из `openCV/` как data URL для превью |
| **detect_aruco_on_frame** | запуск `aruco_calibration.py` (режим `image`) для одного `raw` кадра; при успехе дополнительно сохраняет в **`aruco_calibration.json`** в папке прогона |
| **detect_aruco_video_sampled** | режим `video_sample` — выборка кадров по stride; опционально пишет JSON (например `aruco_video_sample.json`) |
| **compute_supporting_plane** | Python `supporting_plane.py` |
| **compute_optimal_leveling_plane** | Python `optimal_leveling_plane.py` |
| **resolve_python_script**, **run_python_script**, **run_python_script_in_dir** | поиск `floorviz-tauri/python/*.py` и запуск с stdin |
| **list_debug_frames**, **find_cv_run_dir_with_manifest** | разбор manifest для отображения кадров после анализа |

---

## Python: `python/`

Скрипты лежат рядом с проектом; Rust ищет их через `resolve_python_script`.

| Файл | Назначение |
|------|------------|
| **cv_analyze_selected.py** | Основной анализ видео/изображений: детекция лазера (ROI, маска, линия), события, плато, метрики; **поиск гомографии** `find_homography_for_video_analysis` (первые N кадров + fallback на кадр с лазером); перевод центра линии в мм; вывод CSV, **`analysis_manifest.json`**, **`homography_calibration.json`**, debug PNG |
| **aruco_calibration.py** | ArUco: детекция, порядок маркеров, H по центрам/углам, оценка в мм; `calibrate_from_image_path`, `calibrate_video_sampled_frames`, `find_homography_for_video_analysis`, stdin-режимы `image` / `video_sample` / видео по первому кадру |
| **supporting_plane.py** | Опорная плоскость под плиту (МНК + ограничения по зазорам) — вызывается из Rust |
| **optimal_leveling_plane.py** | Оптимальная плоскость выравнивания (cut/fill, стоимость) — вызывается из Rust |
| **marker_generator_pdf.py** | Утилита: генерация PDF с маркерами (не в цепочке Tauri по умолчанию) |
| **chess_calibration.py**, **chess_maker.py** | Калибровка шахматной доски / генерация (отдельный workflow) |
| **undistort2.py** | Пример undistort по `camera_calibration.npz` |
| **cv_analyze_selected - old.py**, **cv_analyze_selected_reworked*.py** | Старые/альтернативные версии анализатора (архив/эксперименты) |

---

## Артефакты прогона CV (в папке `openCV/.runs/cv/<run_id>/`)

После **«Анализ»** (`analyze_cv_videos` + `cv_analyze_selected.py`):

| Файл | Содержимое |
|------|------------|
| **laser_technical_fixed.csv** | Табличные метрики по событиям (пиксели, мм при успешной H, статусы) |
| **analysis_manifest.json** | Массив кадров для UI: пути к png, ROI, линия, bbox, **поля гомографии** (в т.ч. `homographyImageToWorld`, мм для центра линии) — результат того же прогона, что и `homography_calibration.json` |
| **homography_calibration.json** | Параметры калибровки и **отчёт по поиску H на видео** (`find_homography_for_video_analysis`): выбранный кадр, MAE, метод, причины отказа, кандидаты по первым кадрам |
| **debug_frames_fixed/** | Raw / debug / mask изображения |

При нажатии **Aruco** на текущем кадре (после анализа):

| Файл | Содержимое |
|------|------------|
| **aruco_calibration.json** | Накопительный store: по пути raw-кадра — полный JSON ответа `aruco_calibration.py` (режим image) |
| **aruco_calibration.csv**, **aruco_evaluation.csv** | Производные от store (Rust) |

При нажатии **«Видео»** (ArUco по всему видео):

| Файл | Содержимое |
|------|------------|
| **aruco_video_sample.json** (если задан путь) | Результат `video_sample`: по видео — выборка кадров с полной калибровкой, **aggregate_all_videos** по метрикам |

---

## Связь слоёв (схема)

```
openCV/videos  ──►  CVTab (React)  ──invoke──►  analyze_cv_videos / detect_aruco_* / read_image_data_url
                              │                        │
                              │                        ▼
                              │                 python/*.py
                              │                        │
                              ◄── JSON / manifest ◄────┘

Проект пола / CSV  ──►  useProject / useSolver  ──invoke──►  compute_*_plane  ──►  supporting_plane.py / optimal_leveling_plane.py
```

---

## Устаревшие / резервные копии

- **`_frontend_backup_*/`** — снимок старого фронтенда (TypeScript); не входит в основную сборку.

---

## Краткий чеклист для новых разработчиков

1. **Пол + CSV** → `logic` + `hooks` + вкладки «Данные» / «Визуализация».
2. **Видео + лазер + ArUco** → `CVTab.jsx` + `cv_analyze_selected.py` / `aruco_calibration.py` + команды в `lib.rs`.
3. Новый Python-скрипт: положить в `floorviz-tauri/python/`, вызывать через `resolve_python_script` и `run_python_script*`.
4. Импорты фронта: только через `@/` согласно `vite.config.ts`.
