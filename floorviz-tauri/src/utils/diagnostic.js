const disabled =
  typeof localStorage !== "undefined" &&
  localStorage.getItem("floorviz_diagnostic_off") === "1";

function log(scope, message, data) {
  if (disabled) return;

  if (data !== undefined) {
    console.log(`[FloorViz] [${scope}] ${message}`, data);
  } else {
    console.log(`[FloorViz] [${scope}] ${message}`);
  }
}

function time(scope, label) {
  if (disabled) return;
  console.time(`[FloorViz] [${scope}] ${label}`);
}

function timeEnd(scope, label) {
  if (disabled) return;
  console.timeEnd(`[FloorViz] [${scope}] ${label}`);
}

function warn(scope, message, data) {
  if (disabled) return;

  if (data !== undefined) {
    console.warn(`[FloorViz] [${scope}] ${message}`, data);
  } else {
    console.warn(`[FloorViz] [${scope}] ${message}`);
  }
}

function error(scope, message, data) {
  if (data !== undefined) {
    console.error(`[FloorViz] [${scope}] ${message}`, data);
  } else {
    console.error(`[FloorViz] [${scope}] ${message}`);
  }
}

export const diagnostic = {
  log,
  warn,
  error,
  time,
  timeEnd,
};