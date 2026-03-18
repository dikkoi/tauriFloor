/**
 * View mode buttons for 3D camera (free, top, side X, side Y).
 */

export function ViewControls({ viewMode, setViewMode }) {
  const btn = (id, text) => (
    <button
      onClick={() => setViewMode(id)}
      style={{
        padding: "7px 10px",
        borderRadius: 10,
        border: viewMode === id ? "1px solid #2563eb" : "1px solid #cbd5e1",
        background: viewMode === id ? "#dbeafe" : "#f8fafc",
        color: "#0f172a",
        cursor: "pointer",
        fontWeight: 650,
        fontSize: 12,
      }}
    >
      {text}
    </button>
  );

  return (
    <div
      style={{
        display: "flex",
        gap: 8,
        flexWrap: "wrap",
        alignItems: "center",
      }}
    >
      {btn("free", "Свободно")}
      {btn("topYaw", "Сверху (вращать влево/вправо)")}
      {btn("sideX", "Сбоку X")}
      {btn("sideY", "Сбоку Y")}
    </div>
  );
}
