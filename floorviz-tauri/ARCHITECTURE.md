# Архитектура проекта FloorViz

Слои приложения: **math → logic → rendering → hooks → components**.

## Каталоги

### `src/math/`
Чистая математика и геометрия. Без React, DOM, Three.js.

- **geometry.js** — `triangleCircumradius`, `pointInTriangle2D`, `pointOnSegment2D`, `buildCenteredEdges`, `locateCenteredIndex`
- **alphaShape.js** — `buildAlphaShapeCoverage`, `alphaShapeContains` (Delaunay-based)
- **planeFit.js** — `fitPlaneLeastSquares`, `fitLineLeastSquares`, `buildColumnLSQRefGrid`, `meanZ`, `buildPlaneGridFromCoefficients`, `buildPlaneGridFromMmCoefficients`, `buildRuleSupportLine`
- **index.js** — фасад, импорт только через него

### `src/logic/`
Модель данных проекта и построение сетки.

- **projectModel.js** — `makeProject`, `projectFromObject`, `mergeMeasuredPoints`, `inferDraftFromAppliedPoints`, нормализаторы настроек поверхности
- **gridBuilder.js** — `buildGridFromProject`, `gridToMeasuredPoints`, `transformGridPoints`, `countFiniteGridPoints`, `buildLevelingWorkSummary`
- **csvParser.js** — `parseGridFromCsv` (реэкспорт из utils)
- **index.js** — фасад

### `src/rendering/`
Three.js и визуализация.

- **surfaceGeometry.js** — `buildSurfaceGeometry` (позиции, индексы, нормали)
- **residualColors.js** — `buildResidualColors`, `getResidualDisplayColor`
- **index.js** — фасад

### `src/hooks/`
Связка React UI с logic и math.

- **useProject.js** — состояние проекта, сохранение, импорт CSV, сетка, обработчики проектов и источников
- **useSolver.js** — задачи: смещение Z (gridWithOffset); расчёт референс-плоскости по refMode (горизонт, плоскость МНК, МНК по столбцам, оптимальная плоскость выравнивания через Tauri); остатки Δ (residualGrid) и карта работ выравнивания; опорная плита (supporting plane) через Tauri; оптимальное выравнивание (optimal leveling plane, cut/fill, levelingSummary); статистика допусков (toleranceStats, colorScaleLimit). Возвращает данные для вкладки «Визуализация».

### `src/components/`
Только React UI. Без математики и построения сетки.

- **ThreeView/** — `Legend`, `ViewControls`; Surface3D и ProfileSliceView пока в App.jsx
- **Heatmap/** — утилиты для 2D тепловых карт (`heatmapUtils.js`)

### `App.jsx`
Корневой компонент: вкладки «Данные» / «Визуализация», состояние визуализации, вызов хуков и рендер CvReviewMock, Surface3D, Heatmap, ProfileSliceView, тултип.

## Зависимости

- **math** — не зависит от других слоёв
- **logic** — зависит от **math** (alphaShape, geometry)
- **rendering** — зависит от **math** (meanZ), **utils/colors**
- **hooks** — от **logic** и (для useSolver) **math**
- **components** — от **logic**, **rendering**, **math** только через пропсы/хуки

Импорт в коде: через алиас `@/` (например `import { fitPlaneLeastSquares } from '@/math'`).
