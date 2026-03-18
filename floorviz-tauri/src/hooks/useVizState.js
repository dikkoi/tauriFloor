/**
 * Hook: visualization UI state (height exag, palette, view mode, etc.).
 */
import { useState } from "react";

export function useVizState() {
  const [heightExag, setHeightExag] = useState(5);
  const [invertZ, setInvertZ] = useState(false);
  const [invertDelta, setInvertDelta] = useState(false);
  const [flipX, setFlipX] = useState(false);
  const [flipY, setFlipY] = useState(false);
  const [palette, setPalette] = useState({
    neg: "#2563eb",
    zero: "#f8fafc",
    pos: "#ef4444",
  });
  const [colorScaleAbs, setColorScaleAbs] = useState(2.0);
  const [toleranceMode, setToleranceMode] = useState("gradient-markers");
  const [criticalThreshold, setCriticalThreshold] = useState(2.0);
  const [showOnlyCritical, setShowOnlyCritical] = useState(false);
  const [viewMode, setViewMode] = useState("free");
  const [cameraPanSpeed, setCameraPanSpeed] = useState(2.2);
  const [profileOverlay, setProfileOverlay] = useState(null);
  const [hover, setHover] = useState(null);

  return {
    heightExag,
    setHeightExag,
    effectiveInvertZ: !invertZ,
    effectiveInvertDelta: !invertDelta,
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
  };
}
