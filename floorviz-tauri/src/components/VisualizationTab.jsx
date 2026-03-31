/**
 * Visualization tab: sidebar controls + 3D/2D views and profile.
 */
import React, { useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { save as saveDialog } from "@tauri-apps/plugin-dialog";
import {
  getLevelingToleranceMm,
  getLevelingCutCost,
  getLevelingFillCost,
  getLevelingLowerOnlyTolerance,
} from "@/logic";
import { SurfaceView, ViewControls, ProfileSliceView } from "@/components/ThreeView";
import { Heatmap2DDiscrete } from "@/components/Heatmap";
import { getTooltipStyle } from "@/components/Heatmap/heatmapUtils.js";
import { diagnostic } from "@/utils/diagnostic.js";

const SLIDER_DEBOUNCE_MS = 300;

export function VisualizationTab({
  project,
  grid,
  patchProject,
  solver,
  viz,
  onComputeSupportingPlane,
}) {
  const {
    gridWithOffset,
    refGrid,
    displayResidualGrid,
    refPack,
    refMode,
    setRefMode,
    unitToMm,
    supportPlane,
    supportPlaneGrid,
    supportPlaneError,
    supportPlaneBusy,
    showSupportPlane,
    setShowSupportPlane,
    optimalLevelingPlane,
    optimalLevelingPlaneGrid,
    optimalLevelingBusy,
    optimalPlaneError,
    levelingSummary,
    levelingExportPayload,
    diffTitle,
    heatmapTitle,
    legendLabel,
    toleranceStats,
    criticalCells,
    colorScaleLimit,
    zOffset,
    setZOffset,
  } = solver;

  const {
    heightExag,
    setHeightExag,
    effectiveInvertZ,
    invertZ,
    setInvertZ,
    invertDelta,
    setInvertDelta,
    flipX,
    setFlipX,
    flipY,
    setFlipY,
    palette,
    setPalette,
    colorScaleAbs,
    setColorScaleAbs,
    toleranceMode,
    setToleranceMode,
    criticalThreshold,
    setCriticalThreshold,
    showOnlyCritical,
    setShowOnlyCritical,
    viewMode,
    setViewMode,
    cameraPanSpeed,
    setCameraPanSpeed,
    profileOverlay,
    setProfileOverlay,
    hover,
    setHover,
  } = viz;

  /** Range-слайдеры: мгновенный превью в 3D, запись в persist/store после паузы. */
  const [liveColorScaleAbs, setLiveColorScaleAbs] = useState(colorScaleAbs);
  const colorScaleTimerRef = useRef(null);
  useEffect(() => {
    setLiveColorScaleAbs(colorScaleAbs);
  }, [colorScaleAbs]);
  useEffect(
    () => () => {
      if (colorScaleTimerRef.current != null) clearTimeout(colorScaleTimerRef.current);
    },
    []
  );

  const onColorScaleRangeChange = (next) => {
    const v = Number(next);
    setLiveColorScaleAbs(v);
    if (colorScaleTimerRef.current != null) clearTimeout(colorScaleTimerRef.current);
    colorScaleTimerRef.current = setTimeout(() => {
      colorScaleTimerRef.current = null;
      setColorScaleAbs(v);
    }, SLIDER_DEBOUNCE_MS);
  };

  const [liveCameraPanSpeed, setLiveCameraPanSpeed] = useState(cameraPanSpeed);
  const panTimerRef = useRef(null);
  useEffect(() => {
    setLiveCameraPanSpeed(cameraPanSpeed);
  }, [cameraPanSpeed]);
  useEffect(
    () => () => {
      if (panTimerRef.current != null) clearTimeout(panTimerRef.current);
    },
    []
  );

  const onCameraPanRangeChange = (next) => {
    const v = Number(next);
    setLiveCameraPanSpeed(v);
    if (panTimerRef.current != null) clearTimeout(panTimerRef.current);
    panTimerRef.current = setTimeout(() => {
      panTimerRef.current = null;
      setCameraPanSpeed(v);
    }, SLIDER_DEBOUNCE_MS);
  };

  const onCameraPanNumberChange = (next) => {
    const v = Number(next);
    if (panTimerRef.current != null) {
      clearTimeout(panTimerRef.current);
      panTimerRef.current = null;
    }
    setLiveCameraPanSpeed(v);
    setCameraPanSpeed(v);
  };

  const [exportBusy, setExportBusy] = useState(false);
  const [exportMessage, setExportMessage] = useState("");
  const [exportError, setExportError] = useState("");

  const handleExportLevelingTables = async () => {
    if (!levelingExportPayload) {
      setExportError("Экспорт доступен после расчета optimal leveling plane.");
      return;
    }
    const sanitize = (value) => String(value || "project").replace(/[\\/:*?"<>|]/g, "_");
    const defaultName = `${sanitize(project?.name)}_leveling_tables.xlsx`;
    setExportError("");
    setExportMessage("");
    try {
      const picked = await saveDialog({
        title: "Экспорт таблиц выравнивания",
        filters: [{ name: "Excel Workbook", extensions: ["xlsx"] }],
        defaultPath: defaultName,
      });
      const targetPath = typeof picked === "string" ? picked.trim() : "";
      if (!targetPath) {
        setExportMessage("Экспорт отменен.");
        return;
      }
      setExportBusy(true);
      diagnostic.log("solver", "export leveling tables: запуск", {
        gridSize: `${levelingExportPayload.xs.length}×${levelingExportPayload.ys.length}`,
        path: targetPath,
      });
      await invoke("export_leveling_tables_xlsx", {
        request: { ...levelingExportPayload, path: targetPath },
      });
      setExportMessage(`Экспорт сохранен: ${targetPath}`);
      diagnostic.log("solver", "export leveling tables: готово", { path: targetPath });
    } catch (e) {
      const message = String(e?.message ?? e);
      setExportError(`Не удалось экспортировать таблицы: ${message}`);
      diagnostic.log("solver", "export leveling tables: ошибка", { error: message });
    } finally {
      setExportBusy(false);
    }
  };

  return (
    <div className="vizLayout">
      <aside className="vizSidebar">
        <div className="topbar">
          <div className="titleBlock">
            <div className="title">Плоскость пола — 3D + 2D карта Δ</div>
            <div className="subtitle">
              Визуализация строится из проекта: сохраненных точек и параметров поверхности.
            </div>
          </div>

          <div className="controls">
            <div className="ctrl">
              <div className="lbl">Усиление рельефа (3D)</div>
              <input
                type="number"
                value={heightExag}
                step="1"
                min="0.1"
                onChange={(e) => setHeightExag(Number(e.target.value))}
              />
            </div>
            <div className="ctrl">
              <div className="lbl">Offset Z (мм)</div>
              <input
                type="number"
                value={zOffset}
                step="1"
                onChange={(e) => setZOffset(Number(e.target.value))}
              />
            </div>

            <div className="ctrlRow">
              <div className="lbl">Референс для Δ</div>
              <div className="rowInline">
                <select value={refMode} onChange={(e) => setRefMode(e.target.value)}>
                  <option value="col-lsq">МНК по столбцам</option>
                  <option value="plane-lsq">МНК плоскость (z=a·x+b·y+c)</option>
                  <option value="horizontal">Горизонт (Z=const)</option>
                  <option value="optimal-leveling-plane">Оптимальная плоскость выравнивания</option>
                </select>
              </div>
            </div>

            {refMode === "optimal-leveling-plane" && (
              <div className="ctrlRow">
                <div className="lbl">Параметры выравнивания</div>
                <div className="levelingControls">
                  <div className="ctrl">
                    <div className="lbl">Допуск, мм</div>
                    <input
                      type="number"
                      min="0"
                      step="0.1"
                      value={getLevelingToleranceMm(project.surface)}
                      onChange={(e) =>
                        patchProject((prev) => ({
                          ...prev,
                          surface: { ...prev.surface, levelingToleranceMm: Number(e.target.value) },
                        }))
                      }
                    />
                  </div>
                  <div className="ctrl">
                    <div className="lbl">Стоимость cut</div>
                    <input
                      type="number"
                      min="0"
                      step="0.1"
                      value={getLevelingCutCost(project.surface)}
                      onChange={(e) =>
                        patchProject((prev) => ({
                          ...prev,
                          surface: { ...prev.surface, levelingCutCost: Number(e.target.value) },
                        }))
                      }
                    />
                  </div>
                  <div className="ctrl">
                    <div className="lbl">Стоимость fill</div>
                    <input
                      type="number"
                      min="0"
                      step="0.1"
                      value={getLevelingFillCost(project.surface)}
                      onChange={(e) =>
                        patchProject((prev) => ({
                          ...prev,
                          surface: { ...prev.surface, levelingFillCost: Number(e.target.value) },
                        }))
                      }
                    />
                  </div>
                  <label className="check check--nowrap" style={{ alignSelf: "end" }}>
                    <input
                      type="checkbox"
                      checked={getLevelingLowerOnlyTolerance(project.surface)}
                      onChange={(e) =>
                        patchProject((prev) => ({
                          ...prev,
                          surface: {
                            ...prev.surface,
                            levelingLowerOnlyTolerance: e.target.checked,
                          },
                        }))
                      }
                    />
                    Только ниже плоскости
                  </label>
                </div>
                <div className="smallInfo" style={{ marginTop: 0 }}>
                  {optimalLevelingBusy
                    ? "Пересчитываю оптимальную плоскость и план работ..."
                    : getLevelingLowerOnlyTolerance(project.surface)
                      ? "Если включено: итоговая поверхность не может быть выше оптимальной плоскости; ниже — не более чем на допуск."
                      : "Solver минимизирует взвешенную стоимость cut/fill с учетом допуска."}
                </div>
              </div>
            )}

            <div className="ctrlRow">
              <div className="lbl">Supporting plane</div>
              <div className="rowInline">
                <button
                  type="button"
                  className={supportPlane ? "actionBtn actionBtn--primary" : "actionBtn"}
                  onClick={onComputeSupportingPlane}
                  disabled={supportPlaneBusy || !grid}
                >
                  {supportPlaneBusy ? "Считаю плиту..." : "Рассчитать плиту сверху"}
                </button>
                <label className="check">
                  <input
                    type="checkbox"
                    checked={showSupportPlane}
                    onChange={(e) => setShowSupportPlane(e.target.checked)}
                    disabled={!supportPlane}
                  />
                  Показывать плиту на 3D поверхности
                </label>
              </div>
            </div>

            <div className="ctrlRow">
              <div className="lbl">Вид 3D</div>
              <ViewControls viewMode={viewMode} setViewMode={setViewMode} />
            </div>
            <div className="ctrl">
              <div className="lbl">Скорость перемещения камеры</div>
              <div
                style={{
                  display: "grid",
                  gridTemplateColumns: "1fr 92px",
                  gap: 10,
                  alignItems: "center",
                }}
              >
                <input
                  type="range"
                  min="0.2"
                  max="6"
                  step="0.2"
                  value={liveCameraPanSpeed}
                  onChange={(e) => onCameraPanRangeChange(e.target.value)}
                />
                <input
                  type="number"
                  min="0.2"
                  max="6"
                  step="0.2"
                  value={liveCameraPanSpeed}
                  onChange={(e) => onCameraPanNumberChange(e.target.value)}
                />
              </div>
            </div>

            <div className="ctrlRow">
              <div className="lbl">Визуальные переключатели</div>
              <div className="rowInline">
                <label className="check">
                  <input type="checkbox" checked={invertZ} onChange={(e) => setInvertZ(e.target.checked)} />
                  Без инверсии Z
                </label>
                <label className="check">
                  <input type="checkbox" checked={invertDelta} onChange={(e) => setInvertDelta(e.target.checked)} />
                  Без инверсии Δ
                </label>
                <label className="check">
                  <input type="checkbox" checked={flipX} onChange={(e) => setFlipX(e.target.checked)} />
                  Flip X
                </label>
                <label className="check">
                  <input type="checkbox" checked={flipY} onChange={(e) => setFlipY(e.target.checked)} />
                  Flip Y
                </label>
              </div>
            </div>

            <div className="ctrlRow">
              <div className="lbl">Цвета Δ</div>
              <div className="rowInline">
                <div className="colorPick">
                  <span className="miniLbl">впадина</span>
                  <input
                    type="color"
                    value={palette.neg}
                    onChange={(e) => setPalette((p) => ({ ...p, neg: e.target.value }))}
                  />
                </div>
                <div className="colorPick">
                  <span className="miniLbl">0</span>
                  <input
                    type="color"
                    value={palette.zero}
                    onChange={(e) => setPalette((p) => ({ ...p, zero: e.target.value }))}
                  />
                </div>
                <div className="colorPick">
                  <span className="miniLbl">бугор</span>
                  <input
                    type="color"
                    value={palette.pos}
                    onChange={(e) => setPalette((p) => ({ ...p, pos: e.target.value }))}
                  />
                </div>

                <div style={{ width: 1, height: 26, background: "#cbd5e1", margin: "0 6px" }} />

                <div className="rangeControl">
                  <span className="miniLbl">Масштаб цвета Δ (мм)</span>
                  <div className="rangeReadout">
                    <span>0 = белый</span>
                    <span>±{liveColorScaleAbs.toFixed(1)} = крайний цвет</span>
                  </div>
                  <div className="rangeSingle">
                    <input
                      className="rangeSlider"
                      type="range"
                      min={0.1}
                      max={colorScaleLimit}
                      step="0.1"
                      value={liveColorScaleAbs}
                      onChange={(e) => onColorScaleRangeChange(e.target.value)}
                    />
                  </div>
                </div>
              </div>
            </div>
          </div>

          <div className="panel tolerancePanel">
            <div className="panelTitle">Анализ допусков</div>
            <div className="toleranceModes">
              <button
                type="button"
                className={toleranceMode === "gradient" ? "miniModeBtn miniModeBtn--active" : "miniModeBtn"}
                onClick={() => setToleranceMode("gradient")}
              >
                Gradient only
              </button>
              <button
                type="button"
                className={toleranceMode === "gradient-markers" ? "miniModeBtn miniModeBtn--active" : "miniModeBtn"}
                onClick={() => setToleranceMode("gradient-markers")}
              >
                Gradient + critical markers
              </button>
              <button
                type="button"
                className={toleranceMode === "threshold" ? "miniModeBtn miniModeBtn--active" : "miniModeBtn"}
                onClick={() => setToleranceMode("threshold")}
              >
                Threshold map
              </button>
            </div>

            <div className="ctrl toleranceThreshold">
              <div className="lbl">Threshold, мм</div>
              <input
                type="number"
                value={criticalThreshold}
                step="0.1"
                onChange={(e) => setCriticalThreshold(Number(e.target.value))}
              />
            </div>

            <div className="toleranceStats">
              <div className="toleranceStat">
                <span>Critical points</span>
                <strong>{toleranceStats.criticalCount}</strong>
              </div>
              <div className="toleranceStat">
                <span>Max positive</span>
                <strong>
                  {toleranceStats.maxPositive == null ? "-" : `${toleranceStats.maxPositive.toFixed(3)} мм`}
                </strong>
              </div>
              <div className="toleranceStat">
                <span>Max negative</span>
                <strong>
                  {toleranceStats.maxNegative == null ? "-" : `${toleranceStats.maxNegative.toFixed(3)} мм`}
                </strong>
              </div>
            </div>

            <button
              type="button"
              className={showOnlyCritical ? "actionBtn actionBtn--primary" : "actionBtn"}
              onClick={() => setShowOnlyCritical((value) => !value)}
            >
              {showOnlyCritical ? "Показаны только критические" : "Показать только критические"}
            </button>
          </div>
        </div>
      </aside>

      <div className="vizMain">
        {supportPlaneError && <div className="error">{supportPlaneError}</div>}
        {refMode !== "optimal-leveling-plane" && optimalPlaneError && (
          <div className="error">{optimalPlaneError}</div>
        )}
        {refPack.refErr && <div className="error">{refPack.refErr}</div>}

        {grid && (
          <div className="infoStrip">
            <div>Сетка: {grid.xs.length}×{grid.ys.length}</div>
            <div>Точек проекта (project points): {project.points.length}</div>
            <div>Ref: {refPack.refInfo}</div>
            {refMode === "optimal-leveling-plane" && optimalLevelingPlane && (
              <div>
                Допуск:{" "}
                {(optimalLevelingPlane.toleranceMode ??
                  (getLevelingLowerOnlyTolerance(project.surface) ? "lower_only" : "symmetric")) ===
                "lower_only"
                  ? `[-${optimalLevelingPlane.toleranceMm.toFixed(2)}, 0] мм`
                  : `±${optimalLevelingPlane.toleranceMm.toFixed(2)} мм`}
                {` • cost cut=${optimalLevelingPlane.cutCost.toFixed(2)}`}
                {` • cost fill=${optimalLevelingPlane.fillCost.toFixed(2)}`}
              </div>
            )}
            {supportPlane && (
              <div>
                Supporting plane: z={supportPlane.a.toFixed(6)}·x + {supportPlane.b.toFixed(6)}·y +{" "}
                {supportPlane.c.toFixed(6)}
              </div>
            )}
            <div>МНК считается только по валидным точкам из текущего покрытия данных.</div>
          </div>
        )}

        {grid && (
          <div className="grid2">
            <SurfaceView
              title="3D: Реальная поверхность"
              grid={gridWithOffset ?? grid}
              values={(gridWithOffset ?? grid).z}
              supportPlaneGrid={showSupportPlane ? supportPlaneGrid : null}
              referencePlaneGrid={refMode === "optimal-leveling-plane" ? optimalLevelingPlaneGrid : null}
              residualGridForColors={null}
              heightExag={heightExag}
              invertZ={effectiveInvertZ}
              flipX={flipX}
              flipY={flipY}
              palette={palette}
              colorScaleAbs={liveColorScaleAbs}
              legendLabel={legendLabel}
              toleranceMode={toleranceMode}
              criticalThreshold={criticalThreshold}
              criticalCells={criticalCells}
              showOnlyCritical={showOnlyCritical}
              viewMode={viewMode}
              onHover={(h) => setHover(h ? { ...h, kind: "real3d" } : null)}
              showLegend={false}
              panSpeed={liveCameraPanSpeed}
            />

            <SurfaceView
              title={diffTitle}
                grid={gridWithOffset ?? grid}
                values={
                  refMode === "optimal-leveling-plane"
                    ? (gridWithOffset ?? grid).z
                    : (displayResidualGrid ?? (gridWithOffset ?? grid).z)
                }
                supportPlaneGrid={null}
                referencePlaneGrid={
                  refMode === "optimal-leveling-plane" ? optimalLevelingPlaneGrid : null
                }
                residualGridForColors={displayResidualGrid}
                refGrid={refGrid}
                heightExag={
                  refMode === "optimal-leveling-plane" ? heightExag : heightExag / unitToMm
                }
                invertZ={refMode === "optimal-leveling-plane" ? effectiveInvertZ : false}
                flipX={flipX}
                flipY={flipY}
                palette={
                  refMode === "optimal-leveling-plane"
                    ? { ...palette, pos: palette.neg, neg: palette.pos }
                    : palette
                }
                colorScaleAbs={liveColorScaleAbs}
                legendLabel={legendLabel}
                toleranceMode={toleranceMode}
                criticalThreshold={criticalThreshold}
                criticalCells={criticalCells}
                showOnlyCritical={showOnlyCritical}
                useDiscreteCells={refMode === "optimal-leveling-plane"}
                viewMode={viewMode}
                onHover={(h) => setHover(h ? { ...h, kind: "diff3d" } : null)}
                showLegend={true}
                panSpeed={liveCameraPanSpeed}
            />
          </div>
        )}

        {grid && displayResidualGrid && (
          <div style={{ marginTop: 12 }}>
            <Heatmap2DDiscrete
              title={heatmapTitle}
              grid={grid}
              realGrid={gridWithOffset ?? grid}
              refGrid={refGrid}
              residualGrid={displayResidualGrid}
              palette={palette}
              colorScaleAbs={liveColorScaleAbs}
              toleranceMode={toleranceMode}
              criticalThreshold={criticalThreshold}
              showOnlyCritical={showOnlyCritical}
              flipX={flipX}
              flipY={flipY}
              profileOverlay={profileOverlay}
              onHover={(h) => setHover(h ? { ...h, kind: "heat2d-cells" } : null)}
            />
          </div>
        )}

        {gridWithOffset && (
          <ProfileSliceView
            title="Профиль участка"
            realGrid={gridWithOffset}
            refGrid={refGrid}
            residualGrid={displayResidualGrid}
            zUnits={project.zUnits}
            invertDisplayZ={effectiveInvertZ}
            onSelectionChange={setProfileOverlay}
          />
        )}

        {refMode === "optimal-leveling-plane" && levelingSummary && (
          <div className="panel" style={{ marginTop: 12 }}>
            <div className="panelTitle">План выравнивания</div>
            <div className="rowInline" style={{ marginBottom: 8 }}>
              <button
                type="button"
                className="actionBtn actionBtn--ghost"
                onClick={handleExportLevelingTables}
                disabled={exportBusy || !levelingExportPayload}
              >
                {exportBusy ? "Экспортирую XLSX..." : "Экспорт таблиц (XLSX)"}
              </button>
            </div>
            <div className="toleranceStats">
              <div className="toleranceStat">
                <span>Срезать всего</span>
                <strong>{levelingSummary.totalCutVolumeLiters.toFixed(3)} л</strong>
              </div>
              <div className="toleranceStat">
                <span>Подлить всего</span>
                <strong>{levelingSummary.totalFillVolumeLiters.toFixed(3)} л</strong>
              </div>
              <div className="toleranceStat">
                <span>Макс. cut / fill</span>
                <strong>
                  {levelingSummary.maxCutMm.toFixed(2)} / {levelingSummary.maxFillMm.toFixed(2)} мм
                </strong>
              </div>
              <div className="toleranceStat">
                <span>Итоговая стоимость</span>
                <strong>{levelingSummary.totalCost.toFixed(2)}</strong>
              </div>
            </div>
            <div className="smallInfo">
              Рабочих точек: {levelingSummary.workPointCount}
              {` • суммарный cut=${levelingSummary.totalCutMm.toFixed(2)} мм`}
              {` • суммарный fill=${levelingSummary.totalFillMm.toFixed(2)} мм`}
              {optimalLevelingPlane
                ? ` • objective=${optimalLevelingPlane.objectiveCost.toFixed(2)}`
                : ""}
            </div>
            <div className="smallInfo">Экспорт замеров включает только реально измеренные точки.</div>
            {exportMessage ? <div className="smallInfo">{exportMessage}</div> : null}
            {exportError ? <div className="error" style={{ marginTop: 8 }}>{exportError}</div> : null}
          </div>
        )}

        {hover && (
          <div className="tooltip" style={getTooltipStyle(hover)}>
            <div>X: {hover.x?.toFixed?.(1)} | Y: {hover.y?.toFixed?.(1)}</div>

            {(hover.kind === "diff3d" || hover.kind === "heat2d" || hover.kind === "heat2d-cells") && (
              <>
                {Number.isFinite(hover.realZ) && (
                  <div>
                    Реальное Z: <b>{hover.realZ.toFixed(3)} {project.zUnits}</b>
                  </div>
                )}
                {Number.isFinite(hover.idealZ) && (
                  <div>
                    Идеальное Z: <b>{hover.idealZ.toFixed(3)} {project.zUnits}</b>
                  </div>
                )}
                {Number.isFinite(hover.value) && (
                  <div>
                    {refMode === "optimal-leveling-plane" ? "Работы" : "Δ"}:{" "}
                    <b>{hover.value.toFixed(3)} мм</b>
                  </div>
                )}
              </>
            )}
            {hover.kind === "real3d" && hover.value == null && (
              <div style={{ opacity: 0.8 }}>
                Для real3d я сейчас показываю только координаты (Δ тут не считается).
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
