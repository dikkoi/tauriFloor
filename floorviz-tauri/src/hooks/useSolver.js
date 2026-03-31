/**
 * Hook: useSolver — референс-плоскость, остатки Δ, опорная плита, оптимальное выравнивание.
 *
 * Задачи:
 * - Смещение Z: строит gridWithOffset (сетка + zOffset в мм).
 * - Референс для отклонений: по refMode считает опорную поверхность (горизонт, плоскость МНК,
 *   МНК по столбцам или оптимальная плоскость выравнивания через Tauri).
 * - Остатки: residualGrid = факт − референс в мм; при режиме optimal-leveling — карта работ (cut/fill).
 * - Supporting plane: вызов Tauri compute_supporting_plane, сетка для отрисовки опорной плиты.
 * - Optimal leveling: при выборе режима — вызов Tauri compute_optimal_leveling_plane, план cut/fill,
 *   levelingSummary (объёмы, стоимость).
 * - Допуски: toleranceStats (критические точки, max+/max−), colorScaleLimit для шкалы цвета.
 *
 * Вход: project, grid (из useProject), effectiveInvertZ, effectiveInvertDelta, criticalThreshold.
 * Владение: zOffset, refMode, supportPlane, optimalLevelingPlane, showSupportPlane.
 * Возврат: gridWithOffset, refPack, refGrid, residualGrid, displayResidualGrid, levelingSummary,
 * supportPlaneGrid, optimalLevelingPlaneGrid, toleranceStats, colorScaleLimit, заголовки, handleComputeSupportingPlane.
 */

import { useState, useMemo, useEffect, useCallback } from "react";
import { invoke } from "@tauri-apps/api/core";
import {
  fitPlaneLeastSquares,
  meanZ,
  buildColumnLSQRefGrid,
  buildPlaneGridFromCoefficients,
  buildPlaneGridFromMmCoefficients,
} from "@/math";
import {
  getLevelingToleranceMm,
  getLevelingCutCost,
  getLevelingFillCost,
  getLevelingLowerOnlyTolerance,
  buildLevelingWorkSummary,
} from "@/logic";
import { diagnostic } from "@/utils/diagnostic.js";

export function useSolver(project, grid, effectiveInvertZ, effectiveInvertDelta, criticalThreshold = 2) {
  const [zOffset, setZOffset] = useState(0);
  const [refMode, setRefMode] = useState("plane-lsq");
  const [supportPlane, setSupportPlane] = useState(null);
  const [supportPlaneBusy, setSupportPlaneBusy] = useState(false);
  const [supportPlaneError, setSupportPlaneError] = useState("");
  const [showSupportPlane, setShowSupportPlane] = useState(true);
  const [optimalLevelingPlane, setOptimalLevelingPlane] = useState(null);
  const [optimalLevelingBusy, setOptimalLevelingBusy] = useState(false);
  const [optimalPlaneError, setOptimalPlaneError] = useState("");

  const unitToMm = project?.zUnits === "cm" ? 10 : 1;

  const gridWithOffset = useMemo(() => {
    if (!grid) return null;
    return {
      ...grid,
      z: grid.z.map((row) =>
        row.map((v) => (Number.isFinite(v) ? v + zOffset : v))
      ),
    };
  }, [grid, zOffset]);

  const supportPlaneGrid = useMemo(
    () => buildPlaneGridFromCoefficients(gridWithOffset ?? grid, supportPlane),
    [grid, gridWithOffset, supportPlane]
  );

  const optimalLevelingPlaneGrid = useMemo(
    () =>
      buildPlaneGridFromMmCoefficients(
        gridWithOffset ?? grid,
        optimalLevelingPlane,
        unitToMm
      ),
    [grid, gridWithOffset, optimalLevelingPlane, unitToMm]
  );

  const levelingSummary = useMemo(
    () =>
      buildLevelingWorkSummary({
        grid: gridWithOffset ?? grid,
        cutGridMm: optimalLevelingPlane?.cutGridMm,
        fillGridMm: optimalLevelingPlane?.fillGridMm,
        cutCost: getLevelingCutCost(project?.surface),
        fillCost: getLevelingFillCost(project?.surface),
      }),
    [grid, gridWithOffset, optimalLevelingPlane, project?.surface]
  );

  useEffect(() => {
    setSupportPlane(null);
    setSupportPlaneError("");
  }, [project?.points, project?.surface, zOffset]);

  useEffect(() => {
    setOptimalLevelingPlane(null);
    setOptimalPlaneError("");
  }, [project?.points, project?.surface, zOffset]);

  useEffect(() => {
    if (refMode !== "optimal-leveling-plane") return undefined;
    const targetGrid = gridWithOffset ?? grid;
    if (!targetGrid?.xs?.length || !targetGrid?.ys?.length) {
      setOptimalLevelingPlane(null);
      setOptimalPlaneError("");
      return undefined;
    }

    let cancelled = false;
    const toleranceMode = getLevelingLowerOnlyTolerance(project.surface) ? "lower_only" : "symmetric";
    diagnostic.log("solver", "optimal leveling: запуск", {
      gridSize: `${targetGrid.xs.length}×${targetGrid.ys.length}`,
      toleranceMm: getLevelingToleranceMm(project.surface),
      cutCost: getLevelingCutCost(project.surface),
      fillCost: getLevelingFillCost(project.surface),
      toleranceMode,
    });
    const run = async () => {
      setOptimalLevelingBusy(true);
      setOptimalPlaneError("");
      try {
        const centerX =
          (targetGrid.xs[0] + targetGrid.xs[targetGrid.xs.length - 1]) / 2;
        const centerY =
          (targetGrid.ys[0] + targetGrid.ys[targetGrid.ys.length - 1]) / 2;
        diagnostic.time("solver", "optimal leveling solve");
        const result = await invoke("compute_optimal_leveling_plane", {
          request: {
            xs: targetGrid.xs,
            ys: targetGrid.ys,
            z: targetGrid.z.map((row) =>
              row.map((value) =>
                Number.isFinite(value) ? value * unitToMm : null
              )
            ),
            centerX,
            centerY,
            toleranceMm: getLevelingToleranceMm(project.surface),
            cutCost: getLevelingCutCost(project.surface),
            fillCost: getLevelingFillCost(project.surface),
            toleranceMode,
          },
        });
        diagnostic.timeEnd("solver", "optimal leveling solve");
        if (cancelled) return;
        diagnostic.log("solver", "optimal leveling: готово", {
          pointCount: result?.pointCount,
          a: result?.a,
          b: result?.b,
          c: result?.c,
          totalCutMm: result?.totalCutMm,
          totalFillMm: result?.totalFillMm,
          objectiveCost: result?.objectiveCost,
          toleranceMode: result?.toleranceMode ?? toleranceMode,
        });
        setOptimalLevelingPlane(result);
      } catch (e) {
        if (cancelled) return;
        diagnostic.log("solver", "optimal leveling: ошибка", { error: String(e?.message ?? e) });
        setOptimalLevelingPlane(null);
        setOptimalPlaneError(
          `Не удалось вычислить optimal leveling plane: ${String(e?.message ?? e)}`
        );
      } finally {
        if (!cancelled) setOptimalLevelingBusy(false);
      }
    };
    if (!targetGrid?.xs?.length || !targetGrid?.ys?.length) {
      return;
    }
    run();
    return () => {
      cancelled = true;
    };
  }, [refMode, grid, gridWithOffset, project?.surface, unitToMm]);

  const refPack = useMemo(() => {
    if (!gridWithOffset) return { refGrid: null, refInfo: "", refErr: "" };
    diagnostic.log("solver", "refPack пересчёт", { refMode });

    try {
      if (refMode === "horizontal") {
        const m = meanZ(gridWithOffset.z);
        const refInfo = `horizontal: z=${m.toFixed(4)} (в единицах CSV)`;
        diagnostic.log("solver", "reference plane вычислена", { refMode, refInfo });
        return {
          refGrid:
            grid?.xs?.length && grid?.ys?.length
              ? grid.ys.map(() => grid.xs.map(() => m))
              : null,
          refInfo,
          refErr: "",
        };
      }

      if (refMode === "plane-lsq") {
        const fit = fitPlaneLeastSquares(
          grid.xs,
          grid.ys,
          gridWithOffset.z
        );
        const refInfo = `plane-lsq: z=${fit.a.toFixed(6)}·x + ${fit.b.toFixed(6)}·y + ${fit.c.toFixed(6)}`;
        diagnostic.log("solver", "reference plane вычислена", { refMode, refInfo });
        return {
          refGrid: grid.ys.map((y) =>
            grid.xs.map((x) => fit.planeZ(x, y))
          ),
          refInfo,
          refErr: "",
        };
      }

      if (refMode === "optimal-leveling-plane") {
        if (optimalPlaneError) {
          return { refGrid: null, refInfo: "", refErr: optimalPlaneError };
        }
        if (!optimalLevelingPlaneGrid) {
          return {
            refGrid: null,
            refInfo: optimalLevelingBusy
              ? "optimal-leveling-plane: расчет..."
              : "optimal-leveling-plane: ожидание расчета",
            refErr: "",
          };
        }
        const refInfoOpt = `optimal-leveling-plane: z=${optimalLevelingPlane.a.toFixed(6)}·x + ${optimalLevelingPlane.b.toFixed(6)}·y + ${optimalLevelingPlane.c.toFixed(6)} мм`;
        diagnostic.log("solver", "reference plane вычислена", { refMode, refInfo: refInfoOpt });
        return {
          refGrid: optimalLevelingPlaneGrid.z,
          refInfo: refInfoOpt,
          refErr: "",
        };
      }

      const refGridCol = buildColumnLSQRefGrid(
        grid.xs,
        grid.ys,
        gridWithOffset.z
      );
      const refInfoCol = "col-lsq: для каждого X линия z=p·y+q";
      diagnostic.log("solver", "reference plane вычислена", { refMode, refInfo: refInfoCol });
      return {
        refGrid: refGridCol,
        refInfo: refInfoCol,
        refErr: "",
      };
    } catch (e) {
      diagnostic.log("solver", "reference plane ошибка", { refMode, refErr: String(e?.message ?? e) });
      return { refGrid: null, refInfo: "", refErr: String(e?.message ?? e) };
    }
  }, [
    gridWithOffset,
    refMode,
    grid,
    optimalLevelingPlaneGrid,
    optimalLevelingPlane,
    optimalPlaneError,
    optimalLevelingBusy,
  ]);

  const refGrid = refPack.refGrid;

  const residualGrid = useMemo(() => {
    if (!gridWithOffset || !refGrid) return null;
    const ny = grid.ys.length;
    const nx = grid.xs.length;
    const out = Array.from({ length: ny }, () => Array(nx).fill(NaN));

    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const z = gridWithOffset.z[j][i];
        const zr = refGrid[j][i];
        if (!Number.isFinite(z) || !Number.isFinite(zr)) continue;

        let d = (z - zr) * unitToMm;
        if (effectiveInvertDelta) d = -d;
        out[j][i] = d;
      }
    }

    let minR = Infinity, maxR = -Infinity, finiteCount = 0;
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const v = out[j][i];
        if (!Number.isFinite(v)) continue;
        finiteCount++;
        if (v < minR) minR = v;
        if (v > maxR) maxR = v;
      }
    }
    diagnostic.log("solver", "residual grid", {
      nx,
      ny,
      finiteCount,
      min: Number.isFinite(minR) ? minR : null,
      max: Number.isFinite(maxR) ? maxR : null,
    });
    return out;
  }, [gridWithOffset, refGrid, effectiveInvertDelta, unitToMm, grid]);

  const levelingWorkGrid = useMemo(() => {
    if (
      !optimalLevelingPlane?.cutGridMm ||
      !optimalLevelingPlane?.fillGridMm ||
      !grid?.xs?.length ||
      !grid?.ys?.length
    ) {
      return null;
    }
    return grid.ys.map((_, j) =>
      grid.xs.map((_, i) => {
        const rawCut = optimalLevelingPlane.cutGridMm?.[j]?.[i];
        const rawFill = optimalLevelingPlane.fillGridMm?.[j]?.[i];
        const hasCutData = rawCut != null && Number.isFinite(Number(rawCut));
        const hasFillData = rawFill != null && Number.isFinite(Number(rawFill));
        if (!hasCutData && !hasFillData) return NaN;
        const cutMm = hasCutData ? Number(rawCut) : 0;
        const fillMm = hasFillData ? Number(rawFill) : 0;
        return fillMm - cutMm;
      })
    );
  }, [optimalLevelingPlane, grid]);

  const levelingExportPayload = useMemo(() => {
    const sourceGrid = gridWithOffset ?? grid;
    if (
      refMode !== "optimal-leveling-plane" ||
      !sourceGrid?.xs?.length ||
      !sourceGrid?.ys?.length ||
      !optimalLevelingPlaneGrid?.z ||
      !levelingWorkGrid
    ) {
      return null;
    }

    const keyOf = (x, y) => `${Number(x).toFixed(6)}|${Number(y).toFixed(6)}`;
    const measuredCoords = new Set(
      (Array.isArray(project?.points) ? project.points : [])
        .filter((pt) => Number.isFinite(pt?.x) && Number.isFinite(pt?.y) && Number.isFinite(pt?.z))
        .map((pt) => keyOf(pt.x, pt.y))
    );
    if (!measuredCoords.size) return null;

    const currentMeasuredGrid = sourceGrid.ys.map((y, j) =>
      sourceGrid.xs.map((x, i) => {
        if (!measuredCoords.has(keyOf(x, y))) return null;
        const value = sourceGrid.z?.[j]?.[i];
        return Number.isFinite(value) ? Number(value) * unitToMm : null;
      })
    );

    const idealPlaneGrid = sourceGrid.ys.map((y, j) =>
      sourceGrid.xs.map((x, i) => {
        if (!measuredCoords.has(keyOf(x, y))) return null;
        const value = optimalLevelingPlaneGrid?.z?.[j]?.[i];
        return Number.isFinite(value) ? Number(value) * unitToMm : null;
      })
    );

    const workPlanGrid = sourceGrid.ys.map((y, j) =>
      sourceGrid.xs.map((x, i) => {
        if (!measuredCoords.has(keyOf(x, y))) return null;
        const value = levelingWorkGrid?.[j]?.[i];
        return Number.isFinite(value) ? Number(value) : null;
      })
    );

    return {
      projectName: project?.name || "project",
      refMode,
      toleranceMode:
        optimalLevelingPlane?.toleranceMode ??
        (getLevelingLowerOnlyTolerance(project?.surface) ? "lower_only" : "symmetric"),
      toleranceMm: Number(optimalLevelingPlane?.toleranceMm ?? getLevelingToleranceMm(project?.surface)),
      xs: sourceGrid.xs,
      ys: sourceGrid.ys,
      currentMeasuredGrid,
      idealPlaneGrid,
      workPlanGrid,
      zUnits: project?.zUnits || "mm",
      valueUnit: "mm",
    };
  }, [
    grid,
    gridWithOffset,
    refMode,
    optimalLevelingPlaneGrid,
    levelingWorkGrid,
    project,
    unitToMm,
    optimalLevelingPlane,
  ]);

  const deviationFromOptimalGrid = useMemo(() => {
    if (!gridWithOffset?.z || !optimalLevelingPlaneGrid?.z || !grid?.xs?.length || !grid?.ys?.length)
      return null;
    const ny = grid.ys.length;
    const nx = grid.xs.length;
    return grid.ys.map((_, j) =>
      grid.xs.map((_, i) => {
        const realZ = gridWithOffset.z[j][i];
        const planeZ = optimalLevelingPlaneGrid.z[j][i];
        if (!Number.isFinite(realZ) || !Number.isFinite(planeZ)) return NaN;
        return (realZ - planeZ) * unitToMm;
      })
    );
  }, [gridWithOffset, optimalLevelingPlaneGrid, grid, unitToMm]);

  const displayResidualGrid =
    refMode === "optimal-leveling-plane" && deviationFromOptimalGrid
      ? deviationFromOptimalGrid
      : residualGrid;

  const diffTitle =
    refMode === "optimal-leveling-plane"
      ? "3D: Отклонения от оптимальной плоскости"
      : "3D: Карта отклонений Δ";
  const heatmapTitle =
    refMode === "optimal-leveling-plane"
      ? "2D сверху: отклонения от оптимальной плоскости"
      : "2D сверху: дискретная карта по клеткам измерений";
  const legendLabel =
    refMode === "optimal-leveling-plane" ? "Δ (мм): срез / долив" : "Δ (мм)";

  const { toleranceStats, criticalCells } = useMemo(() => {
    const empty = {
      toleranceStats: { criticalCount: 0, maxPositive: null, maxNegative: null },
      criticalCells: [],
    };
    if (!displayResidualGrid?.length) return empty;

    const ny = displayResidualGrid.length;
    const nx = displayResidualGrid[0]?.length ?? 0;
    let criticalCount = 0;
    let maxPositive = -Infinity;
    let maxNegative = Infinity;
    const criticalCells = [];

    for (let j = 0; j < ny; j++) {
      const row = displayResidualGrid[j];
      for (let i = 0; i < nx; i++) {
        const value = row[i];
        if (!Number.isFinite(value)) continue;
        if (Math.abs(value) >= criticalThreshold) {
          criticalCount++;
          criticalCells.push({ i, j, residual: value });
        }
        if (value > maxPositive) maxPositive = value;
        if (value < maxNegative) maxNegative = value;
      }
    }

    return {
      toleranceStats: {
        criticalCount,
        maxPositive: Number.isFinite(maxPositive) ? maxPositive : null,
        maxNegative: Number.isFinite(maxNegative) ? maxNegative : null,
      },
      criticalCells,
    };
  }, [criticalThreshold, displayResidualGrid]);

  const colorScaleLimit = useMemo(() => {
    const maxPos = Math.abs(toleranceStats.maxPositive ?? 0);
    const maxNeg = Math.abs(toleranceStats.maxNegative ?? 0);
    const base = Math.max(2, criticalThreshold, maxPos, maxNeg);
    const limit = Math.min(25, Math.max(2, Math.ceil(base * 1.2)));
    diagnostic.log("solver", "color scale", {
      colorScaleLimit: limit,
      criticalThreshold,
      maxPositive: toleranceStats.maxPositive,
      maxNegative: toleranceStats.maxNegative,
      criticalCount: toleranceStats.criticalCount,
    });
    return limit;
  }, [criticalThreshold, toleranceStats.maxNegative, toleranceStats.maxPositive, toleranceStats.criticalCount]);

  useEffect(() => {
    const gNx = grid?.xs?.length ?? 0;
    const gNy = grid?.ys?.length ?? 0;
    const resRows = displayResidualGrid?.length ?? 0;
    const resCols = displayResidualGrid?.[0]?.length ?? 0;
    const refRows = refGrid?.length ?? 0;
    const refCols = refGrid?.[0]?.length ?? 0;

    let bugHint = null;
    if (displayResidualGrid && grid && (resRows !== gNy || resCols !== gNx)) {
      bugHint = "несовпадение размеров grid и residual — частая причина артефактов";
    } else if (refMode !== "horizontal" && !refGrid && gridWithOffset) {
      bugHint = "refGrid отсутствует при выбранном режиме референса";
    } else if (displayResidualGrid && toleranceStats.criticalCount === 0 && gNx * gNy > 0) {
      let finite = 0;
      for (const row of displayResidualGrid) for (const v of row) if (Number.isFinite(v)) finite++;
      if (finite === 0) bugHint = "residual grid полностью NaN — проверьте единицы (мм/см) и референс";
    }
    if (bugHint) {
      diagnostic.log("solver", "частая причина багов", { hint: bugHint, grid: `${gNx}×${gNy}`, residual: `${resRows}×${resCols}`, ref: `${refRows}×${refCols}` });
    }

    diagnostic.log("solver", "Сводка (главная строка)", {
      refMode,
      grid: `${gNx}×${gNy}`,
      refGrid: !!refGrid,
      residual: !!displayResidualGrid,
      range: [toleranceStats.maxNegative, toleranceStats.maxPositive],
      colorScaleLimit,
    });
  }, [refMode, grid, refGrid, displayResidualGrid, toleranceStats, colorScaleLimit, gridWithOffset]);

  const handleComputeSupportingPlane = useCallback(
    async (targetGrid, displayZSign) => {
      if (
        !targetGrid?.xs?.length ||
        !targetGrid?.ys?.length
      ) {
        setSupportPlane(null);
        setSupportPlaneError(
          "Сначала нужны точки проекта, чтобы построить опорную плиту."
        );
        return;
      }

      setSupportPlaneBusy(true);
      setSupportPlaneError("");
      diagnostic.log("solver", "supporting plane: запуск", {
        gridSize: `${targetGrid.xs.length}×${targetGrid.ys.length}`,
      });
      try {
        const centerX =
          (targetGrid.xs[0] + targetGrid.xs[targetGrid.xs.length - 1]) / 2;
        const centerY =
          (targetGrid.ys[0] + targetGrid.ys[targetGrid.ys.length - 1]) / 2;
        const result = await invoke("compute_supporting_plane", {
          request: {
            xs: targetGrid.xs,
            ys: targetGrid.ys,
            z: targetGrid.z.map((row) =>
              row.map((value) =>
                Number.isFinite(value) ? value * displayZSign : value
              )
            ),
            centerX,
            centerY,
          },
        });
        diagnostic.log("solver", "supporting plane: готово", {
          a: result?.a,
          b: result?.b,
          c: result?.c,
        });
        setSupportPlane({
          ...result,
          a: result.a * displayZSign,
          b: result.b * displayZSign,
          c: result.c * displayZSign,
        });
        setShowSupportPlane(true);
      } catch (e) {
        diagnostic.log("solver", "supporting plane: ошибка", {
          error: String(e?.message ?? e),
        });
        setSupportPlane(null);
        setSupportPlaneError(
          `Не удалось построить supporting plane: ${String(e?.message ?? e)}`
        );
      } finally {
        setSupportPlaneBusy(false);
      }
    },
    []
  );

  return {
    zOffset,
    setZOffset,
    refMode,
    setRefMode,
    unitToMm,
    gridWithOffset,
    refPack,
    refGrid,
    residualGrid,
    displayResidualGrid,
    levelingSummary,
    levelingWorkGrid,
    levelingExportPayload,
    supportPlane,
    setSupportPlane,
    supportPlaneBusy,
    supportPlaneError,
    supportPlaneGrid,
    showSupportPlane,
    setShowSupportPlane,
    optimalLevelingPlane,
    optimalLevelingBusy,
    optimalPlaneError,
    optimalLevelingPlaneGrid,
    diffTitle,
    heatmapTitle,
    legendLabel,
    toleranceStats,
    criticalCells,
    colorScaleLimit,
    handleComputeSupportingPlane,
  };
}
