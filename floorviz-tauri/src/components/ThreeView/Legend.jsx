/**
 * Legend for residual/Δ color scale in 3D view.
 */

export function Legend({ palette, label }) {
  return (
    <div
      style={{
        position: "absolute",
        right: 10,
        bottom: 10,
        width: 190,
        background: "rgba(255,255,255,0.92)",
        border: "1px solid rgba(148,163,184,0.55)",
        borderRadius: 12,
        padding: 10,
        fontSize: 12,
        color: "#0f172a",
        backdropFilter: "blur(6px)",
      }}
    >
      <div style={{ fontWeight: 750, marginBottom: 6 }}>{label}</div>
      <div
        style={{
          height: 12,
          borderRadius: 999,
          border: "1px solid rgba(148,163,184,0.7)",
          background: `linear-gradient(90deg, ${palette.neg} 0%, ${palette.zero} 50%, ${palette.pos} 100%)`,
        }}
      />
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          marginTop: 6,
          color: "#475569",
        }}
      >
        <span>-</span>
        <span>0</span>
        <span>+</span>
      </div>
    </div>
  );
}
