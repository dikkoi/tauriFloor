/**
 * Hook: visualization UI state (persisted prefs + transient hover/profile).
 */
import { useState } from "react";
import { useUserPrefsStore } from "@/stores/userPrefsStore";

export function useVizState() {
  const heightExag = useUserPrefsStore((s) => s.heightExag);
  const setHeightExag = useUserPrefsStore((s) => s.setHeightExag);
  const invertZ = useUserPrefsStore((s) => s.invertZ);
  const setInvertZ = useUserPrefsStore((s) => s.setInvertZ);
  const invertDelta = useUserPrefsStore((s) => s.invertDelta);
  const setInvertDelta = useUserPrefsStore((s) => s.setInvertDelta);
  const flipX = useUserPrefsStore((s) => s.flipX);
  const setFlipX = useUserPrefsStore((s) => s.setFlipX);
  const flipY = useUserPrefsStore((s) => s.flipY);
  const setFlipY = useUserPrefsStore((s) => s.setFlipY);
  const palette = useUserPrefsStore((s) => s.palette);
  const setPalette = useUserPrefsStore((s) => s.setPalette);
  const colorScaleAbs = useUserPrefsStore((s) => s.colorScaleAbs);
  const setColorScaleAbs = useUserPrefsStore((s) => s.setColorScaleAbs);
  const toleranceMode = useUserPrefsStore((s) => s.toleranceMode);
  const setToleranceMode = useUserPrefsStore((s) => s.setToleranceMode);
  const criticalThreshold = useUserPrefsStore((s) => s.criticalThreshold);
  const setCriticalThreshold = useUserPrefsStore((s) => s.setCriticalThreshold);
  const showOnlyCritical = useUserPrefsStore((s) => s.showOnlyCritical);
  const setShowOnlyCritical = useUserPrefsStore((s) => s.setShowOnlyCritical);
  const viewMode = useUserPrefsStore((s) => s.viewMode);
  const setViewMode = useUserPrefsStore((s) => s.setViewMode);
  const cameraPanSpeed = useUserPrefsStore((s) => s.cameraPanSpeed);
  const setCameraPanSpeed = useUserPrefsStore((s) => s.setCameraPanSpeed);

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
