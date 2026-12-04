"use strict";
const MAG_ZOOM = 8;
const MAG_SPAN = 41;
const MAG_SIZE = MAG_ZOOM * MAG_SPAN;
const RING_RADIUS = 7;
const MIN_LOOK_MS = 250;
const MAX_CLICK_MOVE = 2;
const PRELOAD_BEHIND = 3, PRELOAD_AHEAD = 6;
const VISIBILITY_NAMES = { 0: "no ball", 1: "ball", 2: "ball, hard to see", 3: "cannot tell" };
const RING_COLOURS = { 1: "#3f3", 2: "#fa0" };
const KEY_NAMES = { " ": "Space", ArrowLeft: "Left", ArrowRight: "Right" };
const TOKEN_HEADER = "X-Label-Write-Token";
const RETURN_PROBLEM = "the window has only just come back to the front: look at the frame first";

const view = document.getElementById("view"), viewCtx = view.getContext("2d");
const mag = document.getElementById("mag"), magCtx = mag.getContext("2d");
const statusEl = document.getElementById("status"), helpEl = document.getElementById("help");
const barEl = document.getElementById("bar");

const state = {
  numFrames: 0,
  width: 0, height: 0,
  frameCacheBuster: "",
  writeToken: "",
  labels: {},
  current: 0,
  showMarks: true,
  showingPrevious: false,
  helpShown: false,
  saving: false,
  error: "",
  fatal: "",
  note: "",
  refused: [],
  pointer: null,
};
const images = new Map();
let painted = null;
let awaitingPaintAfterReturn = false;
let press = null;

function paintedNow(frame) {
  return { frame, since: performance.now(), afterReturn: awaitingPaintAfterReturn };
}

function pressOnView(e) {
  return {
    frame: state.current, problem: labelProblem(), touch: e.pointerType === "touch",
    clientX: e.clientX, clientY: e.clientY, rect: view.getBoundingClientRect(),
  };
}

let drawPending = false;
function scheduleDraw() {
  if (drawPending) return;
  drawPending = true;
  requestAnimationFrame(() => { drawPending = false; draw(); });
}

function frameImage(frame) {
  let image = images.get(frame);
  if (!image) {
    image = new Image();
    image.onload = scheduleDraw;
    image.onerror = () => { image.failed = true; scheduleDraw(); };
    image.src = `/frames/${frame}?run=${state.frameCacheBuster}`;
    images.set(frame, image);
  }
  return image;
}

function ready(image) { return image.complete && image.naturalWidth > 0; }

function preload() {
  const { current, numFrames } = state;
  for (let i = current - PRELOAD_BEHIND; i <= current + PRELOAD_AHEAD; i++) {
    if (i < 0 || i >= numFrames) continue;
    if (images.get(i)?.failed) images.delete(i);
    frameImage(i);
  }
  for (const i of [...images.keys()])
    if (i < current - 2 * PRELOAD_BEHIND || i > current + 2 * PRELOAD_AHEAD) images.delete(i);
}

function frameProblem(frame) {
  const image = frameImage(frame), { width, height } = state;
  if (image.failed) return `frame ${frame} failed to load (go to another frame and back to retry)`;
  if (!ready(image)) return `frame ${frame} is still loading`;
  if (image.naturalWidth !== width || image.naturalHeight !== height)
    return `frame ${frame} is ${image.naturalWidth}x${image.naturalHeight}, not ${width}x${height}`;
  return null;
}

function inputClosed() { return !state.numFrames || !!state.fatal; }

function labelProblem() {
  const frame = state.current;
  if (state.showingPrevious) return "B was held: the previous frame was showing";
  const problem = frameProblem(frame);
  if (problem) return problem;
  if (!painted || painted.frame !== frame)
    return awaitingPaintAfterReturn ? RETURN_PROBLEM : "too fast: the frame is not on screen yet";
  if (performance.now() - painted.since < MIN_LOOK_MS)
    return painted.afterReturn ? RETURN_PROBLEM : "too fast: look at the frame first";
  return null;
}

function clickProblem(down, up, rect) {
  if (!down) return "the click did not start on the frame";
  if (down.touch) return "touch is not taken, as it has no magnifier: use a mouse or touchpad";
  if (down.frame !== state.current) return `the click started on frame ${down.frame}`;
  if (down.problem) return down.problem;
  if (Math.hypot(up.clientX - down.clientX, up.clientY - down.clientY) > MAX_CLICK_MOVE)
    return "the pointer moved during the click";
  if (["left", "top", "width", "height"].some((side) => rect[side] !== down.rect[side]))
    return "the page layout changed during the click";
  return labelProblem();
}

function windowReturned() {
  painted = null;
  awaitingPaintAfterReturn = true;
  if (press) press.problem ||= RETURN_PROBLEM;
  scheduleDraw();
}

function clearRefusalsUnlessSaving() {
  if (!state.saving) state.refused = [];
}

function refuseIfSaving(what) {
  if (!state.saving) return false;
  const refusal = `${what} on frame ${state.current} NOT done: the last change was still being saved`;
  if (!state.refused.includes(refusal)) state.refused.push(refusal);
  scheduleDraw();
  return true;
}

function whenIdle(action) {
  return (what) => { if (!refuseIfSaving(what)) action(); };
}

function shownFrame() {
  const { current, showingPrevious } = state;
  return showingPrevious && current > 0 ? current - 1 : current;
}

function draw() {
  drawStatus();
  helpEl.hidden = !state.helpShown;
  if (!state.numFrames) return;
  const scale = resizeViewToFit(placeStageAboveBar());
  const shown = shownFrame(), image = frameImage(shown);
  viewCtx.fillStyle = "#000";
  viewCtx.fillRect(0, 0, state.width * scale.x, state.height * scale.y);
  if (ready(image)) {
    viewCtx.imageSmoothingEnabled = scale.x < 1;
    viewCtx.imageSmoothingQuality = "high";
    viewCtx.drawImage(image, 0, 0, state.width * scale.x, state.height * scale.y);
  }
  if (frameProblem(shown)) painted = null;
  else if (!painted || painted.frame !== shown) {
    painted = paintedNow(shown);
    awaitingPaintAfterReturn = false;
  }
  if (state.showMarks) drawMarks(viewCtx, scale, 0, 0);
  drawMagnifier(image);
}

function placeStageAboveBar() {
  // Rounded up, so that a fractional height (at 125% scaling, say) cannot
  // cover the frame's last row
  const bar = Math.ceil(barEl.getBoundingClientRect().height);
  document.documentElement.style.setProperty("--bar", bar + "px");
  return bar;
}

function resizeViewToFit(bar) {
  const fit = Math.min(innerWidth / state.width, (innerHeight - bar) / state.height);
  const dpr = devicePixelRatio || 1;
  const pixelWidth = Math.max(1, Math.round(state.width * fit * dpr));
  const pixelHeight = Math.max(1, Math.round(state.height * fit * dpr));
  if (view.width !== pixelWidth || view.height !== pixelHeight) {  // resizing clears it
    view.width = pixelWidth;
    view.height = pixelHeight;
  }
  view.style.width = pixelWidth / dpr + "px";
  view.style.height = pixelHeight / dpr + "px";
  viewCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { x: pixelWidth / dpr / state.width, y: pixelHeight / dpr / state.height };
}

function drawMarks(ctx, scale, startU, startV) {
  const { labels, current } = state;
  const at = (label) => [
    LabelMath.labelToView(label.x, scale.x, startU), LabelMath.labelToView(label.y, scale.y, startV),
  ];
  for (const [back, alpha] of [[2, 0.35], [1, 0.6]]) {
    const label = labels[current - back];
    if (!label || label.x == null) continue;
    ctx.fillStyle = `rgba(0, 220, 255, ${alpha})`;
    ctx.beginPath();
    ctx.arc(...at(label), scale.x > 2 ? 4 : 2, 0, 2 * Math.PI);
    ctx.fill();
  }
  const label = labels[current];
  if (label && label.x != null) {
    ctx.strokeStyle = RING_COLOURS[label.visibility];
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(...at(label), RING_RADIUS * scale.x + 3, 0, 2 * Math.PI);
    ctx.stroke();
  }
}

function drawMagnifier(image) {
  const { pointer, width, height } = state;
  mag.hidden = !pointer || !ready(image);
  if (mag.hidden) return;
  const rect = view.getBoundingClientRect();
  const u = LabelMath.toSourceEdge(pointer.clientX, rect.left, rect.width, width);
  const v = LabelMath.toSourceEdge(pointer.clientY, rect.top, rect.height, height);
  const rightHalf = pointer.clientX > innerWidth / 2;
  mag.style.left = rightHalf ? "8px" : "auto";
  mag.style.right = rightHalf ? "auto" : "8px";
  const dpr = devicePixelRatio || 1, pixels = Math.round(MAG_SIZE * dpr);
  if (mag.width !== pixels) {
    mag.width = pixels;
    mag.height = pixels;
  }
  mag.style.width = mag.style.height = MAG_SIZE + "px";
  magCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const startU = u - MAG_SPAN / 2, startV = v - MAG_SPAN / 2;
  const u0 = Math.max(0, startU), v0 = Math.max(0, startV);
  const u1 = Math.min(width, startU + MAG_SPAN), v1 = Math.min(height, startV + MAG_SPAN);
  magCtx.fillStyle = "#222";
  magCtx.fillRect(0, 0, MAG_SIZE, MAG_SIZE);
  magCtx.imageSmoothingEnabled = false;
  if (u1 > u0 && v1 > v0)
    magCtx.drawImage(image, u0, v0, u1 - u0, v1 - v0,
      (u0 - startU) * MAG_ZOOM, (v0 - startV) * MAG_ZOOM, (u1 - u0) * MAG_ZOOM, (v1 - v0) * MAG_ZOOM);
  if (state.showMarks) drawMarks(magCtx, { x: MAG_ZOOM, y: MAG_ZOOM }, startU, startV);
  const centre = MAG_SIZE / 2, gap = 1.5 * MAG_ZOOM;
  magCtx.strokeStyle = "rgba(255, 40, 40, 0.9)";
  magCtx.lineWidth = 1;
  magCtx.beginPath();
  magCtx.moveTo(0, centre); magCtx.lineTo(centre - gap, centre);
  magCtx.moveTo(centre + gap, centre); magCtx.lineTo(MAG_SIZE, centre);
  magCtx.moveTo(centre, 0); magCtx.lineTo(centre, centre - gap);
  magCtx.moveTo(centre, centre + gap); magCtx.lineTo(centre, MAG_SIZE);
  magCtx.stroke();
}

function describe(label) {
  if (!label) return "unlabelled";
  const at = label.x == null ? "" : ` at (${label.x.toFixed(2)}, ${label.y.toFixed(2)})`;
  return `${VISIBILITY_NAMES[label.visibility]} (${label.visibility})${at}`;
}

function drawStatus() {
  const { numFrames, labels, current, error, fatal, note, refused } = state;
  statusEl.classList.toggle("error", !!(error || fatal || refused.length));
  if (fatal || !numFrames) {
    statusEl.textContent = fatal || error || "Loading…";
    return;
  }
  const parts = [
    `Frame ${current} (0–${numFrames - 1})`,
    `${Object.keys(labels).length} of ${numFrames} labelled`,
    `this frame: ${describe(labels[current])}`,
  ];
  if (state.showingPrevious) parts.push("SHOWING PREVIOUS FRAME");
  if (!state.showMarks) parts.push("marks hidden");
  if (state.saving) parts.push("saving…");
  if (note) parts.push(note);
  if (error) parts.unshift(error);
  parts.unshift(...refused);
  statusEl.textContent = parts.join("   ·   ");
}

function goTo(frame) {
  state.current = LabelMath.clamp(frame, 0, state.numFrames - 1);
  state.note = "";
  state.error = "";
  preload();
  scheduleDraw();
}

function goToFirstUnlabelled() {
  const frame = LabelMath.firstUnlabelled(state.labels, state.numFrames);
  if (frame < 0) { state.note = "every frame is labelled"; scheduleDraw(); } else goTo(frame);
}

async function fetchJson(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const err = new Error(`${response.status} ${(await response.text()).trim()}`);
    err.status = response.status;
    throw err;
  }
  return response.json();
}

function sendChange(frame, method, body) {
  return fetchJson(`/api/labels/${frame}`, {
    method,
    headers: { "Content-Type": "application/json", [TOKEN_HEADER]: state.writeToken },
    body,
  });
}

function reportFailureAndStopIfTakenOver(frame, done, err) {
  if (err.status === 409)
    state.fatal = "Another tab or a newer run has taken over: reload this page. " +
      `Frame ${frame} was NOT ${done}, and nothing more can be from this page (${err.message}).`;
  state.error = err.status
    ? `Frame ${frame} NOT ${done} (${err.message})`
    : `Frame ${frame} may not have been ${done} (${err.message}): reload the page to check`;
}

function saveLabelUnless(problem, visibility, x, y) {
  if (problem) refuseLabel(problem);
  else saveLabel(visibility, x, y);
}

function refuseLabel(problem) {
  state.note = "";
  state.error = `Frame ${state.current} NOT saved: ${problem}`;
  scheduleDraw();
}

async function saveLabel(visibility, x, y) {
  const frame = state.current, before = state.labels[frame];
  state.note = "";
  state.saving = true;
  scheduleDraw();
  try {
    state.labels[frame] = await sendChange(frame, "PUT", JSON.stringify({ visibility, x, y }));
    state.error = "";
    const notes = before ? [`frame ${frame} replaced: was ${describe(before)}`] : [];
    if (frame + 1 < state.numFrames) goTo(frame + 1);
    else {
      notes.push("that was the last frame");
      painted = null;
    }
    state.note = notes.join("; ");
  } catch (err) {
    reportFailureAndStopIfTakenOver(frame, "saved", err);
  } finally {
    state.saving = false;
    scheduleDraw();
  }
}

async function clearLabel() {
  const frame = state.current;
  if (!(frame in state.labels)) {
    state.note = `frame ${frame} has no label to clear`;
    scheduleDraw();
    return;
  }
  state.saving = true;
  scheduleDraw();
  try {
    await sendChange(frame, "DELETE");
    delete state.labels[frame];
    state.error = "";
    state.note = `cleared frame ${frame}`;
  } catch (err) {
    reportFailureAndStopIfTakenOver(frame, "cleared", err);
  } finally {
    state.saving = false;
    scheduleDraw();
  }
}

view.addEventListener("pointermove", (e) => {
  state.pointer = { clientX: e.clientX, clientY: e.clientY };
  scheduleDraw();
});
view.addEventListener("pointerleave", () => { state.pointer = null; scheduleDraw(); });
view.addEventListener("pointerdown", (e) => {
  press = e.button !== 0 ? null : pressOnView(e);
});
view.addEventListener("click", (e) => {
  const down = press;
  press = null;
  if (e.button !== 0 || inputClosed()) return;
  clearRefusalsUnlessSaving();
  if (refuseIfSaving("the click")) return;
  const rect = view.getBoundingClientRect();
  saveLabelUnless(clickProblem(down, e, rect), e.shiftKey ? 2 : 1,
    LabelMath.clickToLabel(e.clientX, rect.left, rect.width, state.width),
    LabelMath.clickToLabel(e.clientY, rect.top, rect.height, state.height));
});

function labelKey(visibility) {
  return whenIdle(() => saveLabelUnless(labelProblem(), visibility, null, null));
}
function toggleHelp() { state.helpShown = !state.helpShown; }

const MOVES = { ArrowLeft: -1, a: -1, ArrowRight: 1, d: 1 };
const KEY_ACTIONS = {
  h: toggleHelp,
  "?": toggleHelp,
  Escape: () => { state.helpShown = false; },
  t: () => { state.showMarks = !state.showMarks; },
  b: () => {
    if (state.current > 0) state.showingPrevious = true;
    else state.note = "frame 0 has no previous frame";
  },
  n: labelKey(0),
  " ": labelKey(0),
  u: labelKey(3),
  Backspace: whenIdle(clearLabel),
  Delete: whenIdle(clearLabel),
  g: whenIdle(goToFirstUnlabelled),
};
for (const [key, step] of Object.entries(MOVES))
  KEY_ACTIONS[key] = whenIdle(() => goTo(state.current + step));

addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey || inputClosed()) return;
  const key = e.key.length === 1 ? e.key.toLowerCase() : e.key;
  if (!KEY_ACTIONS[key] || (key === "Escape" && !state.helpShown)) return;
  e.preventDefault();
  if (e.repeat && !(key in MOVES)) return;
  clearRefusalsUnlessSaving();
  KEY_ACTIONS[key](KEY_NAMES[key] || (key.length === 1 ? key.toUpperCase() : key));
  scheduleDraw();
});
addEventListener("keyup", (e) => {
  if (e.key.toLowerCase() === "b" && state.showingPrevious) {
    state.showingPrevious = false;
    state.note = "";
    scheduleDraw();
  }
});
addEventListener("blur", () => { state.showingPrevious = false; scheduleDraw(); });
addEventListener("focus", windowReturned);
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible") windowReturned();
});
addEventListener("resize", scheduleDraw);

(async function start() {
  try {
    const clip = await fetchJson("/api/state");
    state.numFrames = clip.frames;
    state.width = clip.width;
    state.height = clip.height;
    state.frameCacheBuster = clip.frame_cache_buster;
    state.writeToken = clip.write_token;
    state.labels = clip.labels;
    const first = LabelMath.firstUnlabelled(state.labels, state.numFrames);
    state.current = first < 0 ? 0 : first;
    if (first < 0) state.note = "every frame is labelled";
    preload();
  } catch (err) {
    state.error = `Cannot load the clip: ${err.message}`;
  }
  scheduleDraw();
})();
