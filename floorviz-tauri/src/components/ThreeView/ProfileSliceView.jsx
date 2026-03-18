/**
 * Module: Profile slice view (2D profile chart).
 */
import React, { useState, useMemo, useEffect } from "react";
import { fitLineLeastSquares, buildRuleSupportLine } from "@/math";

export function ProfileSliceView({
  title,
  realGrid,
  refGrid,
  residualGrid,
  zUnits,
  invertDisplayZ,
  onSelectionChange,
}) {
  const gapUnitToMm = zUnits === "cm" ? 10 : 1;
  const [sliceAxis, setSliceAxis] = useState("x");
  const [sliceCoord, setSliceCoord] = useState(null);
  const [segmentLengthM, setSegmentLengthM] = useState(2.0);
  const [segmentStart, setSegmentStart] = useState(null);
  const [showSegmentOnly, setShowSegmentOnly] = useState(true);
  const [showGlobalIdeal, setShowGlobalIdeal] = useState(true);
  const [showLocalIdeal, setShowLocalIdeal] = useState(true);
  const [showRuleLine, setShowRuleLine] = useState(true);
  const [profileScale, setProfileScale] = useState(1);
  const [gapThresholdMm, setGapThresholdMm] = useState(2);
  const [hoverSample, setHoverSample] = useState(null);

  const coordOptions = useMemo(() => {
    if (!realGrid) return [];
    return sliceAxis === "x" ? realGrid.ys ?? [] : realGrid.xs ?? [];
  }, [realGrid, sliceAxis]);

  const coordStep = useMemo(() => {
    if (coordOptions.length < 2) return 1;
    let minStep = Infinity;
    for (let i = 1; i < coordOptions.length; i++) {
      const step = coordOptions[i] - coordOptions[i - 1];
      if (step > 0 && step < minStep) minStep = step;
    }
    return Number.isFinite(minStep) ? minStep : 1;
  }, [coordOptions]);

  useEffect(() => {
    if (!coordOptions.length) {
      setSliceCoord(null);
      return;
    }
    setSliceCoord((prev) => (coordOptions.includes(prev) ? prev : coordOptions[0]));
  }, [coordOptions]);

  const profile = useMemo(() => {
    if (!realGrid || !coordOptions.length || sliceCoord == null) return null;

    if (sliceAxis === "x") {
      const j = realGrid.ys.indexOf(sliceCoord);
      if (j < 0) return null;
      const samples = realGrid.xs.map((x, i) => ({
        pos: x,
        realZ: realGrid.z?.[j]?.[i] ?? NaN,
        idealZ: refGrid?.[j]?.[i] ?? NaN,
        delta: residualGrid?.[j]?.[i] ?? NaN,
      }));
      return {
        alongLabel: "X",
        fixedLabel: "Y",
        fixedCoord: sliceCoord,
        samples,
      };
    }

    const i = realGrid.xs.indexOf(sliceCoord);
    if (i < 0) return null;
    const samples = realGrid.ys.map((y, j) => ({
      pos: y,
      realZ: realGrid.z?.[j]?.[i] ?? NaN,
      idealZ: refGrid?.[j]?.[i] ?? NaN,
      delta: residualGrid?.[j]?.[i] ?? NaN,
    }));
    return {
      alongLabel: "Y",
      fixedLabel: "X",
      fixedCoord: sliceCoord,
      samples,
    };
  }, [coordOptions, realGrid, refGrid, residualGrid, sliceAxis, sliceCoord]);

  const profileStep = useMemo(() => {
    if (!profile?.samples?.length || profile.samples.length < 2) return 1;
    let minStep = Infinity;
    for (let i = 1; i < profile.samples.length; i++) {
      const step = profile.samples[i].pos - profile.samples[i - 1].pos;
      if (step > 0 && step < minStep) minStep = step;
    }
    return Number.isFinite(minStep) ? minStep : 1;
  }, [profile]);

  useEffect(() => {
    if (!profile?.samples?.length) {
      setSegmentStart(null);
      return;
    }
    const minPos = profile.samples[0]?.pos ?? 0;
    const maxPos = profile.samples[profile.samples.length - 1]?.pos ?? 0;
    const segmentLength = Math.max(10, Number(segmentLengthM) * 100 || 200);
    const maxStart = Math.max(minPos, maxPos - segmentLength);
    setSegmentStart((prev) => {
      if (!Number.isFinite(prev)) return minPos;
      return Math.min(maxStart, Math.max(minPos, prev));
    });
  }, [profile, segmentLengthM]);

  const segmentData = useMemo(() => {
    if (!profile?.samples?.length || segmentStart == null) return null;
    const displayZ = (value) => {
      if (!Number.isFinite(value)) return NaN;
      return invertDisplayZ ? -value : value;
    };

    const minPos = profile.samples[0]?.pos ?? 0;
    const maxPos = profile.samples[profile.samples.length - 1]?.pos ?? 0;
    const segmentLength = Math.max(10, Number(segmentLengthM) * 100 || 200);
    const maxStart = Math.max(minPos, maxPos - segmentLength);
    const start = Math.min(maxStart, Math.max(minPos, segmentStart));
    const end = Math.min(maxPos, start + segmentLength);

    let segmentSamples = profile.samples.filter((sample) => sample.pos >= start && sample.pos <= end);
    if (!segmentSamples.length) {
      const nearest = profile.samples.reduce((best, sample) =>
        best == null || Math.abs(sample.pos - start) < Math.abs(best.pos - start) ? sample : best
      , null);
      segmentSamples = nearest ? [nearest] : [];
    }

    const visibleSamples = showSegmentOnly ? segmentSamples : profile.samples;
    return {
      displayZ,
      start,
      end,
      segmentSamples,
      visibleSamples,
      visibleStart: visibleSamples[0]?.pos ?? start,
      visibleEnd: visibleSamples[visibleSamples.length - 1]?.pos ?? end,
      maxStart,
    };
  }, [invertDisplayZ, profile, segmentLengthM, segmentStart, showSegmentOnly]);

  const localIdeal = useMemo(() => {
    if (!segmentData?.segmentSamples?.length) return null;
    const valid = segmentData.segmentSamples.filter((sample) => Number.isFinite(segmentData.displayZ(sample.realZ)));
    if (valid.length < 2) return null;
    const ts = valid.map((sample) => sample.pos);
    const zs = valid.map((sample) => segmentData.displayZ(sample.realZ));
    const fit = fitLineLeastSquares(ts, zs);
    if (!fit) return null;
    return {
      values: segmentData.segmentSamples.map((sample) => ({
        pos: sample.pos,
        z: fit.lineZ(sample.pos),
      })),
      p: fit.p,
      q: fit.q,
    };
  }, [segmentData]);

  const ruleLine = useMemo(() => {
    if (!segmentData?.segmentSamples?.length) return null;
    return buildRuleSupportLine(
      segmentData.segmentSamples,
      segmentData.displayZ,
      segmentData.start,
      segmentData.end
    );
  }, [segmentData]);

  const chart = useMemo(() => {
    if (!profile?.samples?.length || !segmentData?.visibleSamples?.length) return null;

    const rawValues = [
      ...segmentData.visibleSamples.flatMap((sample) => [
        segmentData.displayZ(sample.realZ),
        segmentData.displayZ(sample.idealZ),
      ]),
      ...(localIdeal?.values?.map((item) => item.z) ?? []),
      ...(ruleLine?.values?.map((item) => item.z) ?? []),
    ].filter(Number.isFinite);
    if (!rawValues.length) return null;

    const rawMinZ = Math.min(...rawValues);
    const rawMaxZ = Math.max(...rawValues);
    const rawCenter = (rawMinZ + rawMaxZ) / 2;
    const rawHalfRange = Math.max(0.5, (rawMaxZ - rawMinZ) / 2);
    const scaledHalfRange = rawHalfRange / Math.max(0.2, profileScale);
    let minZ = rawCenter - scaledHalfRange * 1.12;
    let maxZ = rawCenter + scaledHalfRange * 1.12;
    if (minZ === maxZ) {
      minZ = rawCenter - 1;
      maxZ = rawCenter + 1;
    }

    const width = 920;
    const height = 260;
    const padL = 56;
    const padR = 18;
    const padT = 16;
    const padB = 34;
    const plotW = width - padL - padR;
    const plotH = height - padT - padB;
    const minPos = segmentData.visibleStart;
    const maxPos = segmentData.visibleEnd;
    const posSpan = Math.max(1e-9, maxPos - minPos);
    const zSpan = Math.max(1e-9, maxZ - minZ);

    const xToPx = (value) => padL + ((value - minPos) / posSpan) * plotW;
    const zToPy = (value) => padT + (1 - (value - minZ) / zSpan) * plotH;

    const polyline = (items, accessor) =>
      items
        .map((item) => ({ pos: item.pos, value: accessor(item) }))
        .filter((item) => Number.isFinite(item.value))
        .map((item) => `${xToPx(item.pos)},${zToPy(item.value)}`)
        .join(" ");
    const globalIdealProjections =
      segmentData.visibleSamples
        ?.map((sample) => {
          if (!Number.isFinite(sample.realZ) || !Number.isFinite(sample.idealZ)) return null;
          const floorZ = segmentData.displayZ(sample.realZ);
          const idealZ = segmentData.displayZ(sample.idealZ);
          if (!Number.isFinite(floorZ) || !Number.isFinite(idealZ)) return null;
          const gapMmRaw = (idealZ - floorZ) * gapUnitToMm;
          const gapMm = Math.round((gapMmRaw + Number.EPSILON) * 100) / 100;
          if (Math.abs(gapMm) + 1e-9 < gapThresholdMm) return null;
          const px = xToPx(sample.pos);
          const pyFloor = zToPy(floorZ);
          const pyIdeal = zToPy(idealZ);
          return { px, pyFloor, pyIdeal, gapMm };
        })
        .filter(Boolean) ?? [];

    const ruleLineProjections =
      ruleLine?.gapPoints
        ?.map((point) => {
          const gapMmRaw = point.gap * gapUnitToMm;
          const gapMm = Math.round((gapMmRaw + Number.EPSILON) * 100) / 100;
          return { ...point, gapMm };
        })
        ?.filter((point) => Math.abs(point.gapMm) + 1e-9 >= gapThresholdMm)
        .map((point) => {
          const ax = xToPx(ruleLine.supportA.pos);
          const ay = zToPy(ruleLine.supportA.z);
          const bx = xToPx(ruleLine.supportB.pos);
          const by = zToPy(ruleLine.supportB.z);
          const px = xToPx(point.pos);
          const py = zToPy(point.floorZ);
          const abx = bx - ax;
          const aby = by - ay;
          const ab2 = abx * abx + aby * aby;
          if (ab2 <= 1e-9) return null;
          const t = ((px - ax) * abx + (py - ay) * aby) / ab2;
          const projX = ax + abx * t;
          const projY = ay + aby * t;
          return {
            px,
            py,
            projX,
            projY,
            gapMm: point.gapMm,
          };
        })
        .filter(Boolean) ?? [];

    return {
      width,
      height,
      padL,
      padT,
      plotW,
      plotH,
      minZ,
      maxZ,
      xToPx,
      zToPy,
      displayZ: segmentData.displayZ,
      realPoints: polyline(segmentData.visibleSamples, (sample) => segmentData.displayZ(sample.realZ)),
      idealPoints: polyline(segmentData.visibleSamples, (sample) => segmentData.displayZ(sample.idealZ)),
      localIdealPoints: localIdeal ? polyline(localIdeal.values, (item) => item.z) : "",
      ruleLinePoints: ruleLine ? polyline(ruleLine.values, (item) => item.z) : "",
      ruleLineProjections,
      globalIdealProjections,
    };
  }, [gapThresholdMm, gapUnitToMm, localIdeal, profile, profileScale, ruleLine, segmentData]);

  const hoverGlobalProjection = useMemo(() => {
    if (!chart || !segmentData || !showGlobalIdeal || !hoverSample) return null;
    if (!Number.isFinite(hoverSample.realZ) || !Number.isFinite(hoverSample.idealZ)) return null;
    const floorZ = segmentData.displayZ(hoverSample.realZ);
    const idealZ = segmentData.displayZ(hoverSample.idealZ);
    if (!Number.isFinite(floorZ) || !Number.isFinite(idealZ)) return null;
    const gapMmRaw = (idealZ - floorZ) * gapUnitToMm;
    const gapMm = Math.round((gapMmRaw + Number.EPSILON) * 100) / 100;
    const px = chart.xToPx(hoverSample.pos);
    const pyFloor = chart.zToPy(floorZ);
    const pyIdeal = chart.zToPy(idealZ);
    return { px, pyFloor, pyIdeal, gapMm };
  }, [chart, segmentData, showGlobalIdeal, hoverSample, gapUnitToMm]);

  useEffect(() => {
    if (!segmentData || sliceCoord == null) return;
    onSelectionChange?.({
      axis: sliceAxis,
      coord: sliceCoord,
      start: segmentData.start,
      end: segmentData.end,
    });
  }, [onSelectionChange, segmentData, sliceAxis, sliceCoord]);

  return (
    <div className="panel" style={{ marginTop: 12 }}>
      <div className="panelTitle">{title}</div>
      <div style={{ display: "flex", gap: 12, flexWrap: "wrap", marginBottom: 10 }}>
        <div className="ctrl" style={{ minWidth: 220 }}>
          <div className="lbl">Направление среза</div>
          <select value={sliceAxis} onChange={(e) => setSliceAxis(e.target.value)}>
            <option value="x">Вдоль X (фиксированный Y)</option>
            <option value="y">Вдоль Y (фиксированный X)</option>
          </select>
        </div>
        <div className="ctrl" style={{ minWidth: 320, flex: "1 1 320px" }}>
          <div className="lbl">
            {sliceAxis === "x" ? "Координата Y" : "Координата X"}: {sliceCoord ?? "-"}
          </div>
          <input
            style={{ width: "100%" }}
            type="range"
            min={coordOptions[0] ?? 0}
            max={coordOptions[coordOptions.length - 1] ?? 0}
            step={coordStep}
            value={sliceCoord ?? coordOptions[0] ?? 0}
            onChange={(e) => setSliceCoord(Number(e.target.value))}
            disabled={!coordOptions.length}
          />
          <div style={{ display: "flex", justifyContent: "center", gap: 10, marginTop: 8, width: "100%" }}>
            <button
              type="button"
              className="actionBtn actionBtn--ghost tableActionBtn"
              onClick={() =>
                setSliceCoord((prev) => {
                  const currentIndex = coordOptions.indexOf(prev);
                  const nextIndex = Math.max(0, currentIndex - 1);
                  return coordOptions[nextIndex] ?? coordOptions[0] ?? 0;
                })
              }
              disabled={!coordOptions.length}
            >
              ←
            </button>
            <button
              type="button"
              className="actionBtn actionBtn--ghost tableActionBtn"
              onClick={() =>
                setSliceCoord((prev) => {
                  const currentIndex = coordOptions.indexOf(prev);
                  const nextIndex = Math.min(coordOptions.length - 1, currentIndex + 1);
                  return coordOptions[nextIndex] ?? coordOptions[coordOptions.length - 1] ?? 0;
                })
              }
              disabled={!coordOptions.length}
            >
              →
            </button>
          </div>
        </div>
        <div className="ctrl" style={{ minWidth: 140 }}>
          <div className="lbl">Длина участка, м</div>
          <input
            type="number"
            min="0.1"
            step="0.1"
            value={segmentLengthM}
            onChange={(e) => setSegmentLengthM(Math.max(0.1, Number(e.target.value) || 0.1))}
          />
        </div>
        <div className="ctrl" style={{ minWidth: 180 }}>
          <div className="lbl">Масштаб профиля</div>
          <input
            type="range"
            min="0.5"
            max="6"
            step="0.1"
            value={profileScale}
            onChange={(e) => setProfileScale(Number(e.target.value))}
          />
          <div className="smallInfo" style={{ marginTop: 4 }}>x{profileScale.toFixed(1)}</div>
        </div>
        <div className="ctrl" style={{ minWidth: 180 }}>
          <div className="lbl">Порог gap, мм</div>
          <input
            type="range"
            min="0"
            max="3"
            step="0.5"
            value={gapThresholdMm}
            onChange={(e) => setGapThresholdMm(Number(e.target.value))}
          />
          <div className="smallInfo" style={{ marginTop: 4 }}>{gapThresholdMm.toFixed(1)} мм</div>
        </div>
        <div className="ctrl" style={{ minWidth: 320, flex: "1 1 320px" }}>
          <div className="lbl">
            Начало участка: {segmentData ? `${segmentData.start.toFixed(1)} -> ${segmentData.end.toFixed(1)}` : "-"}
          </div>
          <input
            style={{ width: "100%" }}
            type="range"
            min={profile?.samples?.[0]?.pos ?? 0}
            max={segmentData?.maxStart ?? profile?.samples?.[0]?.pos ?? 0}
            step={profileStep}
            value={segmentStart ?? profile?.samples?.[0]?.pos ?? 0}
            onChange={(e) => setSegmentStart(Number(e.target.value))}
            disabled={!segmentData}
          />
          <div style={{ display: "flex", justifyContent: "center", gap: 10, marginTop: 8, width: "100%" }}>
            <button
              type="button"
              className="actionBtn actionBtn--ghost tableActionBtn"
              onClick={() =>
                setSegmentStart((prev) => {
                  const min = profile?.samples?.[0]?.pos ?? 0;
                  return Math.max(min, (Number(prev) || 0) - profileStep);
                })
              }
              disabled={!segmentData}
            >
              ←
            </button>
            <button
              type="button"
              className="actionBtn actionBtn--ghost tableActionBtn"
              onClick={() =>
                setSegmentStart((prev) => {
                  const max = segmentData?.maxStart ?? (profile?.samples?.[0]?.pos ?? 0);
                  return Math.min(max, (Number(prev) || 0) + profileStep);
                })
              }
              disabled={!segmentData}
            >
              →
            </button>
          </div>
        </div>
        <div className="ctrl" style={{ minWidth: 160 }}>
          <div className="lbl">Показ</div>
          <label className="check">
            <input
              type="checkbox"
              checked={showSegmentOnly}
              onChange={(e) => setShowSegmentOnly(e.target.checked)}
            />
            Только выбранный участок
          </label>
        </div>
        <div className="ctrl" style={{ minWidth: 220 }}>
          <div className="lbl">Дополнительные линии</div>
          <label className="check">
            <input
              type="checkbox"
              checked={showGlobalIdeal}
              onChange={(e) => setShowGlobalIdeal(e.target.checked)}
            />
            Глобальный идеал
          </label>
          <label className="check">
            <input
              type="checkbox"
              checked={showLocalIdeal}
              onChange={(e) => setShowLocalIdeal(e.target.checked)}
            />
            Локальный идеал участка
          </label>
          <label className="check">
            <input
              type="checkbox"
              checked={showRuleLine}
              onChange={(e) => setShowRuleLine(e.target.checked)}
            />
            Линия правила / convex hull
          </label>
        </div>
      </div>

      {!chart || !profile || !segmentData ? (
        <div className="smallInfo">Недостаточно данных для построения профиля.</div>
      ) : (
        <>
          <div className="canvasWrap" style={{ height: 280, padding: 0 }}>
            <svg
              viewBox={`0 0 ${chart.width} ${chart.height}`}
              style={{ width: "100%", height: "100%", display: "block" }}
              onMouseLeave={() => setHoverSample(null)}
            >
              <rect x="0" y="0" width={chart.width} height={chart.height} fill="#f3f5f8" />
              <rect
                x={chart.padL}
                y={chart.padT}
                width={chart.plotW}
                height={chart.plotH}
                fill="rgba(255,255,255,0.78)"
                stroke="rgba(15,23,42,0.16)"
              />

              {[0, 0.25, 0.5, 0.75, 1].map((t) => {
                const y = chart.padT + chart.plotH * t;
                const value = chart.maxZ - (chart.maxZ - chart.minZ) * t;
                return (
                  <g key={`gy-${t}`}>
                    <line
                      x1={chart.padL}
                      y1={y}
                      x2={chart.padL + chart.plotW}
                      y2={y}
                      stroke="rgba(148,163,184,0.28)"
                    />
                    <text x={chart.padL - 8} y={y + 4} fontSize="11" textAnchor="end" fill="#475569">
                      {value.toFixed(2)}
                    </text>
                  </g>
                );
              })}

              {!showSegmentOnly && (
                <>
                  <line
                    x1={chart.xToPx(segmentData.start)}
                    y1={chart.padT}
                    x2={chart.xToPx(segmentData.start)}
                    y2={chart.padT + chart.plotH}
                    stroke="rgba(16,185,129,0.9)"
                    strokeDasharray="5 4"
                  />
                  <line
                    x1={chart.xToPx(segmentData.end)}
                    y1={chart.padT}
                    x2={chart.xToPx(segmentData.end)}
                    y2={chart.padT + chart.plotH}
                    stroke="rgba(16,185,129,0.9)"
                    strokeDasharray="5 4"
                  />
                </>
              )}

              {segmentData.visibleSamples.map((sample, idx) => (
                <g key={`gx-${sample.pos}`}>
                  <line
                    x1={chart.xToPx(sample.pos)}
                    y1={chart.padT}
                    x2={chart.xToPx(sample.pos)}
                    y2={chart.padT + chart.plotH}
                    stroke="rgba(148,163,184,0.16)"
                  />
                  {(idx === 0 ||
                    idx === segmentData.visibleSamples.length - 1 ||
                    idx % Math.max(1, Math.ceil(segmentData.visibleSamples.length / 8)) === 0) && (
                    <text
                      x={chart.xToPx(sample.pos)}
                      y={chart.padT + chart.plotH + 18}
                      fontSize="11"
                      textAnchor="middle"
                      fill="#475569"
                    >
                      {sample.pos}
                    </text>
                  )}
                </g>
              ))}

              {showGlobalIdeal && chart.idealPoints && (
                <polyline
                  points={chart.idealPoints}
                  fill="none"
                  stroke="#2563eb"
                  strokeWidth="2"
                  strokeDasharray="6 5"
                />
              )}
              {showLocalIdeal && chart.localIdealPoints && (
                <polyline
                  points={chart.localIdealPoints}
                  fill="none"
                  stroke="#10b981"
                  strokeWidth="2.2"
                  strokeDasharray="8 4"
                />
              )}
              {showRuleLine && chart.ruleLinePoints && (
                <polyline
                  points={chart.ruleLinePoints}
                  fill="none"
                  stroke="#f59e0b"
                  strokeWidth="2.8"
                />
              )}
              {chart.realPoints && (
                <polyline
                  points={chart.realPoints}
                  fill="none"
                  stroke="#0f172a"
                  strokeWidth="2.5"
                />
              )}

              {segmentData.visibleSamples.map((sample) => (
                Number.isFinite(sample.realZ) ? (
                  <circle
                    key={`real-${sample.pos}`}
                    cx={chart.xToPx(sample.pos)}
                    cy={chart.zToPy(chart.displayZ(sample.realZ))}
                    r="3.2"
                    fill="#111827"
                    onMouseEnter={() => setHoverSample(sample)}
                  />
                ) : null
              ))}
              {showGlobalIdeal && segmentData.visibleSamples.map((sample) => (
                Number.isFinite(sample.idealZ) ? (
                  <circle
                    key={`ideal-${sample.pos}`}
                    cx={chart.xToPx(sample.pos)}
                    cy={chart.zToPy(chart.displayZ(sample.idealZ))}
                    r="2.4"
                    fill="#2563eb"
                    onMouseEnter={() => setHoverSample(sample)}
                  />
                ) : null
              ))}
              {hoverGlobalProjection && (
                <g key={`hover-global-gap-${hoverGlobalProjection.px}`}>
                  <line
                    x1={hoverGlobalProjection.px}
                    y1={hoverGlobalProjection.pyFloor}
                    x2={hoverGlobalProjection.px}
                    y2={hoverGlobalProjection.pyIdeal}
                    stroke="#1d4ed8"
                    strokeWidth="2.4"
                    strokeDasharray="4 3"
                  />
                  <circle
                    cx={hoverGlobalProjection.px}
                    cy={hoverGlobalProjection.pyFloor}
                    r="3.4"
                    fill="#1d4ed8"
                    stroke="#ffffff"
                    strokeWidth="1.1"
                  />
                  <rect
                    x={hoverGlobalProjection.px + 6}
                    y={(hoverGlobalProjection.pyFloor + hoverGlobalProjection.pyIdeal) / 2 - 11}
                    width={90}
                    height={20}
                    rx={6}
                    fill="rgba(255,255,255,0.96)"
                    stroke="rgba(37,99,235,0.55)"
                  />
                  <text
                    x={hoverGlobalProjection.px + 51}
                    y={(hoverGlobalProjection.pyFloor + hoverGlobalProjection.pyIdeal) / 2 + 3}
                    fontSize="11"
                    textAnchor="middle"
                    fill="#1d4ed8"
                    fontWeight="700"
                  >
                    {hoverGlobalProjection.gapMm.toFixed(2)} мм
                  </text>
                </g>
              )}
              {showGlobalIdeal && chart.globalIdealProjections && chart.globalIdealProjections.map((projection, idx) => (
                <g key={`global-gap-proj-${idx}-${projection.px}`}>
                  <line
                    x1={projection.px}
                    y1={projection.pyFloor}
                    x2={projection.px}
                    y2={projection.pyIdeal}
                    stroke="#2563eb"
                    strokeWidth="2"
                    strokeDasharray="6 4"
                  />
                  <circle
                    cx={projection.px}
                    cy={projection.pyFloor}
                    r="3.2"
                    fill="#2563eb"
                    stroke="#ffffff"
                    strokeWidth="1"
                  />
                  <rect
                    x={projection.px + 6}
                    y={(projection.pyFloor + projection.pyIdeal) / 2 - 11}
                    width={82}
                    height={20}
                    rx={6}
                    fill="rgba(255,255,255,0.92)"
                    stroke="rgba(37,99,235,0.45)"
                  />
                  <text
                    x={projection.px + 47}
                    y={(projection.pyFloor + projection.pyIdeal) / 2 + 3}
                    fontSize="11"
                    textAnchor="middle"
                    fill="#1d4ed8"
                    fontWeight="700"
                  >
                    {projection.gapMm.toFixed(2)} мм
                  </text>
                </g>
              ))}
              {showRuleLine && ruleLine && (
                <>
                  <circle
                    cx={chart.xToPx(ruleLine.supportA.pos)}
                    cy={chart.zToPy(ruleLine.supportA.z)}
                    r="4.2"
                    fill="#f59e0b"
                    stroke="#ffffff"
                    strokeWidth="1.2"
                  />
                  <circle
                    cx={chart.xToPx(ruleLine.supportB.pos)}
                    cy={chart.zToPy(ruleLine.supportB.z)}
                    r="4.2"
                    fill="#f59e0b"
                    stroke="#ffffff"
                    strokeWidth="1.2"
                  />
                  {chart.ruleLineProjections.map((projection, idx) => (
                    <g key={`gap-proj-${idx}-${projection.px}`}>
                      <line
                        x1={projection.px}
                        y1={projection.py}
                        x2={projection.projX}
                        y2={projection.projY}
                        stroke="#ef4444"
                        strokeWidth="2"
                        strokeDasharray="6 4"
                      />
                      <circle
                        cx={projection.px}
                        cy={projection.py}
                        r="4"
                        fill="#ef4444"
                        stroke="#ffffff"
                        strokeWidth="1"
                      />
                      <rect
                        x={Math.min(projection.px, projection.projX) + 6}
                        y={(projection.py + projection.projY) / 2 - 11}
                        width={82}
                        height={20}
                        rx={6}
                        fill="rgba(255,255,255,0.92)"
                        stroke="rgba(239,68,68,0.45)"
                      />
                      <text
                        x={Math.min(projection.px, projection.projX) + 47}
                        y={(projection.py + projection.projY) / 2 + 3}
                        fontSize="11"
                        textAnchor="middle"
                        fill="#b91c1c"
                        fontWeight="700"
                      >
                        {projection.gapMm.toFixed(2)} мм
                      </text>
                    </g>
                  ))}
                </>
              )}
            </svg>
          </div>
          <div className="smallInfo">
            Срез: {profile.alongLabel} при фиксированном {profile.fixedLabel}={profile.fixedCoord}. Показан
            участок {segmentData.start.toFixed(1)}..{segmentData.end.toFixed(1)} по {profile.alongLabel}.
            {invertDisplayZ ? " Профиль отображается в логике глубины: ямы направлены вниз." : ""}
          </div>
          <div className="smallInfo">
            <span style={{ color: "#111827", fontWeight: 700 }}>Черная</span> - реальный профиль
            {" • "}
            <span style={{ color: "#2563eb", fontWeight: 700 }}>Синяя пунктирная</span> - глобальный идеал
            {" • "}
            <span style={{ color: "#10b981", fontWeight: 700 }}>Зеленая пунктирная</span> - локальный идеал
            участка
            {" • "}
            <span style={{ color: "#f59e0b", fontWeight: 700 }}>Оранжевая</span> - линия правила / convex hull.
            {" • "}
            <span style={{ color: "#ef4444", fontWeight: 700 }}>Красная</span> - все gap выше порога.
          </div>
          {showRuleLine && ruleLine && (
            <div className="smallInfo">
              Линия правила: опоры в {ruleLine.supportA.pos} и {ruleLine.supportB.pos}
              {` • max gap=${(ruleLine.maxGap * gapUnitToMm).toFixed(3)} мм`}
              {` • mean gap=${(ruleLine.meanGap * gapUnitToMm).toFixed(3)} мм`}
              {` • показано превышений: ${chart.ruleLineProjections.length}`}
              {ruleLine.stable ? " • опоры устойчивые" : " • найден запасной вариант без строгой проверки устойчивости"}
            </div>
          )}
          <div className="smallInfo">
            Диапазон Δ на видимом профиле:{" "}
            {(() => {
              const deltas = segmentData.visibleSamples.map((sample) => sample.delta).filter(Number.isFinite);
              if (!deltas.length) return "-";
              const min = Math.min(...deltas);
              const max = Math.max(...deltas);
              return `${min.toFixed(3)} .. ${max.toFixed(3)} мм`;
            })()}
            {` • единицы профиля Z: ${zUnits}`}
          </div>
        </>
      )}
    </div>
  );
}
