// Small SVG chart helpers (no external libraries: the page policy only allows same-origin scripts).
const NS = "http://www.w3.org/2000/svg";

export function svg(tag, attrs = {}, children = []) {
  const element = document.createElementNS(NS, tag);
  for (const [key, value] of Object.entries(attrs)) if (value !== undefined && value !== null) element.setAttribute(key, value);
  for (const child of children) element.append(child);
  return element;
}
function text(x, y, value, attrs = {}) { const t = svg("text", {x, y, ...attrs}); t.textContent = value; return t; }

/** Score ring 0-100. */
export function ring(score, {size = 148, label = "score", tone = "good"} = {}) {
  const r = size / 2 - 12, c = 2 * Math.PI * r, value = score ?? 0;
  const root = svg("svg", {viewBox: `0 0 ${size} ${size}`, class: "ring " + tone, role: "img",
    "aria-label": score === null || score === undefined ? "No score" : `${label} ${score} out of 100`});
  root.append(svg("circle", {cx: size / 2, cy: size / 2, r, class: "ring-track"}),
    svg("circle", {cx: size / 2, cy: size / 2, r, class: "ring-value", "stroke-dasharray": `${c * value / 100} ${c}`,
      transform: `rotate(-90 ${size / 2} ${size / 2})`}),
    text(size / 2, size / 2 + 6, score ?? "–", {class: "ring-number", "text-anchor": "middle"}),
    text(size / 2, size / 2 + 26, "/ 100", {class: "ring-unit", "text-anchor": "middle"}));
  return root;
}

/** Line chart with optional reference lines. series: [{name, cls, values:[{x:label, y}]}]; refs: [{y, label, cls}] */
export function lineChart({series, refs = [], height = 220, yLabel = "", invert = false, yMin, yMax, format = v => v}) {
  const width = 500, pad = {l: 44, r: 78, t: 16, b: 34};
  const labels = series[0]?.values.map(v => v.x) || [];
  const ys = series.flatMap(s => s.values.map(v => v.y)).concat(refs.map(r => r.y)).filter(v => v !== null && v !== undefined);
  let lo = yMin ?? Math.min(...ys), hi = yMax ?? Math.max(...ys);
  if (!isFinite(lo) || !isFinite(hi)) { lo = 0; hi = 1; }
  if (hi - lo < 1e-6) { lo -= 1; hi += 1; }
  const span = hi - lo; lo -= span * .08; hi += span * .08;
  const X = i => pad.l + (labels.length <= 1 ? (width - pad.l - pad.r) / 2 : i * (width - pad.l - pad.r) / (labels.length - 1));
  const Y = v => invert ? pad.t + (v - lo) / (hi - lo) * (height - pad.t - pad.b) : height - pad.b - (v - lo) / (hi - lo) * (height - pad.t - pad.b);
  const root = svg("svg", {viewBox: `0 0 ${width} ${height}`, class: "chart", role: "img", "aria-label": yLabel});
  for (let k = 0; k <= 4; k++) {
    const v = lo + (hi - lo) * k / 4, y = Y(v);
    root.append(svg("line", {x1: pad.l, x2: width - pad.r, y1: y, y2: y, class: "gridline"}),
      text(pad.l - 8, y + 4, format(Math.round(v * 10) / 10), {class: "axis", "text-anchor": "end"}));
  }
  labels.forEach((label, i) => root.append(text(X(i), height - 12, label, {class: "axis", "text-anchor": "middle"})));
  for (const ref of refs) {
    const y = Y(ref.y);
    root.append(svg("line", {x1: pad.l, x2: width - pad.r, y1: y, y2: y, class: "ref " + (ref.cls || "")}),
      text(width - pad.r + 6, y + 4, ref.label, {class: "ref-label " + (ref.cls || "")}));
  }
  for (const s of series) {
    const pts = s.values.map((v, i) => v.y === null || v.y === undefined ? null : [X(i), Y(v.y)]).filter(Boolean);
    if (pts.length > 1) root.append(svg("path", {d: "M" + pts.map(p => p.join(",")).join("L"), class: "line " + s.cls}));
    s.values.forEach((v, i) => {
      if (v.y === null || v.y === undefined) return;
      const dot = svg("circle", {cx: X(i), cy: Y(v.y), r: 5, class: "point " + s.cls});
      const tip = svg("title"); tip.textContent = `${s.name} · ${v.x}: ${format(v.y)}`; dot.append(tip);
      root.append(dot);
    });
  }
  return root;
}

/** Sparkline for list cards. */
export function sparkline(values, cls = "score") {
  const width = 120, height = 36, clean = values.filter(v => v !== null && v !== undefined);
  const root = svg("svg", {viewBox: `0 0 ${width} ${height}`, class: "spark", "aria-hidden": "true"});
  if (clean.length < 2) return root;
  const lo = Math.min(...clean, 0), hi = Math.max(...clean, 100);
  const pts = values.map((v, i) => v === null ? null : [4 + i * (width - 8) / (values.length - 1), height - 4 - (v - lo) / (hi - lo) * (height - 8)]).filter(Boolean);
  root.append(svg("path", {d: "M" + pts.map(p => p.join(",")).join("L"), class: "line " + cls}),
    svg("circle", {cx: pts.at(-1)[0], cy: pts.at(-1)[1], r: 3.5, class: "point " + cls}));
  return root;
}

/** Horizontal pace scale: healthy..severe band with the patient's left/right markers. */
export function paceScale({reference, left, right, unit = "s"}) {
  const width = 420, height = 96, pad = 20;
  const lo = Math.min(reference.healthy.p25, left ?? Infinity, right ?? Infinity) * .9;
  const hi = Math.max(reference.severe.p75, left ?? 0, right ?? 0) * 1.05;
  const X = v => pad + (v - lo) / (hi - lo) * (width - 2 * pad);
  const root = svg("svg", {viewBox: `0 0 ${width} ${height}`, class: "scale", role: "img",
    "aria-label": `Seconds per repetition: left ${left ?? "none"}, right ${right ?? "none"}`});
  const zones = [["healthy", lo, (reference.healthy.median + reference.moderate.median) / 2],
    ["moderate", (reference.healthy.median + reference.moderate.median) / 2, (reference.moderate.median + reference.severe.median) / 2],
    ["severe", (reference.moderate.median + reference.severe.median) / 2, hi]];
  for (const [name, a, b] of zones) {
    root.append(svg("rect", {x: X(a), y: 34, width: Math.max(0, X(b) - X(a)), height: 14, class: "zone " + name}),
      text((X(a) + X(b)) / 2, 66, name === "healthy" ? "Typical healthy" : name === "moderate" ? "Slower" : "Much slower",
        {class: "zone-label", "text-anchor": "middle"}));
  }
  for (const [side, value] of [["L", left], ["R", right]]) {
    if (value === null || value === undefined) continue;
    const x = X(value);
    root.append(svg("line", {x1: x, x2: x, y1: 24, y2: 52, class: "marker " + side}),
      svg("circle", {cx: x, cy: 18, r: 10, class: "marker-dot " + side}),
      text(x, 22, side, {class: "marker-text", "text-anchor": "middle"}));
  }
  root.append(text(pad, 86, `${Math.round(lo * 10) / 10} ${unit}`, {class: "axis"}),
    text(width - pad, 86, `${Math.round(hi * 10) / 10} ${unit}`, {class: "axis", "text-anchor": "end"}));
  return root;
}

/** Semi-circular bend gauge (degrees). */
export function bendGauge(value, reference) {
  const size = 200, cx = 100, cy = 100, r = 78, max = 150;
  const angle = v => Math.PI * (1 - Math.min(max, Math.max(0, v)) / max);
  const point = (v, rr = r) => [cx + rr * Math.cos(angle(v)), cy - rr * Math.sin(angle(v))];
  const arc = (a, b, cls) => {
    const [x1, y1] = point(a), [x2, y2] = point(b);
    return svg("path", {d: `M${x1},${y1} A${r},${r} 0 0 1 ${x2},${y2}`, class: "gauge " + cls});
  };
  const root = svg("svg", {viewBox: `0 0 ${size} 124`, class: "bend", role: "img", "aria-label": `Peak bend ${value ?? "unknown"} degrees`});
  root.append(arc(0, max, "track"));
  if (reference) root.append(arc(reference.healthy.p25, Math.min(max, reference.healthy.p75), "healthy"));
  if (value !== null && value !== undefined) {
    root.append(arc(0, value, "value"));
    const [x, y] = point(value, r);
    root.append(svg("circle", {cx: x, cy: y, r: 7, class: "gauge-dot"}));
  }
  root.append(text(cx, cy - 6, value === null || value === undefined ? "–" : Math.round(value) + "°", {class: "gauge-number", "text-anchor": "middle"}),
    text(cx, cy + 16, "peak bend", {class: "ring-unit", "text-anchor": "middle"}),
    text(cx - r, cy + 20, "0°", {class: "axis", "text-anchor": "middle"}),
    text(cx + r, cy + 20, max + "°", {class: "axis", "text-anchor": "middle"}));
  return root;
}

/** Session timeline: one lane per side, coloured by exercise. */
export function timeline(items) {
  const width = 720, laneH = 26, pad = {l: 44, r: 12, t: 8, b: 26};
  const end = Math.max(1, ...items.map(i => i.end_s));
  const height = pad.t + 2 * (laneH + 10) + pad.b;
  const X = v => pad.l + v / end * (width - pad.l - pad.r);
  const root = svg("svg", {viewBox: `0 0 ${width} ${height}`, class: "timeline", role: "img", "aria-label": "Session timeline by side"});
  ["L", "R"].forEach((side, lane) => {
    const y = pad.t + lane * (laneH + 10);
    root.append(svg("rect", {x: pad.l, y, width: width - pad.l - pad.r, height: laneH, rx: 6, class: "lane"}),
      text(pad.l - 10, y + laneH / 2 + 5, side === "L" ? "Left" : "Right", {class: "axis", "text-anchor": "end"}));
    for (const item of items.filter(i => i.side === side && i.kind !== "none_detected")) {
      const block = svg("rect", {x: X(item.start_s), y: y + 3, width: Math.max(2, X(item.end_s) - X(item.start_s)), height: laneH - 6, rx: 3, class: "seg " + item.kind});
      const tip = svg("title"); tip.textContent = `${item.kind.replaceAll("_", " ")} · ${item.start_s}–${item.end_s} s`; block.append(tip);
      root.append(block);
    }
  });
  const minutes = end / 60, step = minutes > 6 ? 120 : minutes > 2 ? 60 : 30;
  for (let t = 0; t <= end; t += step) root.append(text(X(t), height - 6, Math.round(t / 60 * 10) / 10 + " min", {class: "axis", "text-anchor": "middle"}));
  return root;
}

/** Rolling area chart for the monitoring page. */
export function areaChart(values, {height = 160, cls = "latency", unit = "ms"} = {}) {
  const width = 500, pad = {l: 40, r: 10, t: 10, b: 24};
  const hi = Math.max(1, ...values.map(v => v.y)) * 1.15;
  const X = i => pad.l + (values.length <= 1 ? 0 : i * (width - pad.l - pad.r) / (values.length - 1));
  const Y = v => height - pad.b - v / hi * (height - pad.t - pad.b);
  const root = svg("svg", {viewBox: `0 0 ${width} ${height}`, class: "chart", role: "img", "aria-label": "Live chart"});
  for (let k = 0; k <= 3; k++) {
    const v = hi * k / 3;
    root.append(svg("line", {x1: pad.l, x2: width - pad.r, y1: Y(v), y2: Y(v), class: "gridline"}),
      text(pad.l - 6, Y(v) + 4, Math.round(v) + "", {class: "axis", "text-anchor": "end"}));
  }
  if (values.length > 1) {
    const line = values.map((v, i) => `${X(i)},${Y(v.y)}`).join("L");
    root.append(svg("path", {d: `M${X(0)},${Y(0)}L${line}L${X(values.length - 1)},${Y(0)}Z`, class: "area " + cls}),
      svg("path", {d: "M" + line, class: "line " + cls}));
  }
  root.append(text(width - pad.r, height - 6, unit + " · last " + values.length + " samples", {class: "axis", "text-anchor": "end"}));
  return root;
}
