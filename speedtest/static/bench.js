// The speed-test page. It times the V2 U-Net (model.js) on this device's
// graphics chip through TensorFlow.js: every width in the weight pack,
// smallest first, on the first backend in BACKENDS that works. Each output is
// checked against PyTorch's. Every result is saved before the next network
// starts, so a browser that gives up part of the way through still leaves the
// earlier ones.
"use strict";

// In order of preference.
const BACKENDS = [
  { name: "webgpu", label: "WebGPU" },
  { name: "webgl", label: "WebGL" },
];
const HEATMAPS = 3;
const FRAME_BUDGET_MS = 1000 / 30; // a live overlay at 30 frames a second
// After the first pass, which also compiles the shaders: at least minRuns
// passes, then more until maxRuns or budgetMs, whichever comes first.
const TIMING = { minRuns: 3, maxRuns: 40, budgetMs: 6000 };
const RUN_TIMEOUT_MS = 120000;
const START_TIMEOUT_MS = 30000; // for a backend to start
const SAVE_TIMEOUT_MS = 10000; // for the store to take one record
// Once a network takes longer than this on a backend, the wider ones are not
// tried there: they would take minutes and say nothing new.
const SKIP_WIDER_MS = 1000;
// A pass during which the page was hidden (another tab, a locked screen) is
// not a measurement. More than this many in one timing and it is given up.
const MAX_HIDDEN_PASSES = 5;
const SUSTAIN = { seconds: 180, bucketSeconds: 15 };
// Largest difference from PyTorch's heatmaps, which are in [0, 1]. Full
// float32 arithmetic stays far below MATCHES; a phone's WebGL works in half
// precision and lands between the two.
const MATCHES = 2e-3;
const CLOSE = 5e-2;

const el = (id) => document.getElementById(id);
const state = {
  session: `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`,
  run: 0, // presses of Run, so a second run does not overwrite the first's records
  sustains: 0, // the same for the three-minute run
  manifest: null,
  weights: {}, // variant name -> its weight files, joined
  rows: [],
  busy: false,
  stop: false,
  saved: 0,
  saveFailed: false,
  hides: 0, // times the page became hidden
  awake: null, // whether the browser agreed to keep the screen on
  chip: null, // the graphics chip, as the backend in use names it
  gpuErrors: [], // errors the graphics chip reported outside any call
};

function message(error) {
  return error instanceof Error ? error.message : String(error);
}

function setStatus(text) {
  el("status").textContent = text;
}

function formatMs(ms) {
  return ms < 100 ? ms.toFixed(1) : String(Math.round(ms));
}

function variantName(variant) {
  return variant.base_channels === 64 ? "V2" : `1/${64 / variant.base_channels} width`;
}

function gmacsText(variant) {
  return `${(variant.macs / 1e9).toFixed(1)} GMACs`;
}

function variantLabel(variant) {
  return `${variantName(variant)}, ${gmacsText(variant)}`;
}

// The backend and the variant a result row names (no variant on a row for a
// backend that did not start).
function backendOf(row) {
  return BACKENDS.find((backend) => backend.name === row.backend);
}

function variantOf(row) {
  return state.manifest.variants.find((variant) => variant.name === row.variant);
}

function withTimeout(promise, ms, what) {
  let timer;
  const late = new Promise((_, reject) => {
    timer = setTimeout(() => reject(new Error(`${what}: nothing after ${ms / 1000} s`)), ms);
  });
  return Promise.race([promise, late]).finally(() => clearTimeout(timer));
}

// ---- Saving ----------------------------------------------------------------

// The page's shared store when it is published as an artifact, where Claude
// reads the results; null anywhere else. Asked for on the first save, so a
// host without one cannot stop the page from starting.
let store = null;
function getStore() {
  if (!store) {
    try {
      store = Promise.resolve(window.claude.use("db")).catch(() => null);
    } catch {
      store = Promise.resolve(null);
    }
  }
  return store;
}

// One write at a time. Returns a promise that settles when this record has
// been written or has failed; it never rejects. A write the store does not
// answer within SAVE_TIMEOUT_MS counts as failed, so one lost answer neither
// holds up the records behind it nor leaves the page saying all was saved.
let saving = Promise.resolve();
function save(collection, id, data) {
  // Through JSON, so the record holds nothing the store refuses (NaN, undefined).
  const record = JSON.parse(
    JSON.stringify({ session: state.session, at: new Date().toISOString(), ...data }),
  );
  window.dispatchEvent(new CustomEvent("speedtest:record", { detail: { collection, id, record } }));
  saving = saving
    .then(async () => {
      const db = await getStore();
      if (!db) throw new Error("this page has no store");
      await withTimeout(db.collection(collection).doc(id).set(record), SAVE_TIMEOUT_MS, "saving");
      state.saved += 1;
    })
    .catch(() => {
      state.saveFailed = true;
    })
    .then(drawSaved);
  return saving;
}

function drawSaved() {
  if (state.saveFailed) {
    el("saved").textContent =
      "The results could not be saved from this page. Send a screenshot of the table instead.";
  } else if (state.saved) {
    el("saved").textContent = "Results saved where Claude can read them.";
  }
}

// ---- The device ------------------------------------------------------------

document.addEventListener("visibilitychange", () => {
  if (document.hidden) state.hides += 1;
});

function describeDevice() {
  return {
    userAgent: navigator.userAgent,
    screen: `${screen.width}x${screen.height} at ${window.devicePixelRatio}x`,
    cores: navigator.hardwareConcurrency || null,
    framed: window.self !== window.top,
    tfjs: tf.version.tfjs,
    webgpu: "gpu" in navigator,
    screenKeptOn: state.awake,
  };
}

function drawDevice() {
  const parts = [`WebGPU is ${"gpu" in navigator ? "offered" : "not offered"} by this browser.`];
  if (state.chip) parts.unshift(`Graphics chip: ${state.chip}.`);
  if (state.awake === false) {
    parts.push("The browser would not keep the screen on: touch it now and then so it does not lock.");
  }
  el("device").textContent = parts.join(" ");
}

// What the backend in use says it runs on. The same chip can be named
// differently by the two backends, and a laptop can have two chips.
function backendFacts(backend) {
  const facts = { gpu: null };
  try {
    const active = tf.backend();
    if (backend.name === "webgpu") {
      const info = active.adapterInfo || {};
      facts.gpu = [info.vendor, info.architecture].filter(Boolean).join(" ") || null;
    } else {
      const gl = active.gpgpu.gl;
      const names = gl.getExtension("WEBGL_debug_renderer_info");
      facts.gpu = gl.getParameter(names ? names.UNMASKED_RENDERER_WEBGL : gl.RENDERER);
      facts.float32 = tf.env().getBool("WEBGL_RENDER_FLOAT32_ENABLED");
    }
  } catch {
    // An internal of TensorFlow.js that is not where it was: the row goes without.
  }
  return facts;
}

// ---- Loading and running ---------------------------------------------------

async function fetchOk(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  return response;
}

async function loadTensors(variant) {
  if (!state.weights[variant.name]) {
    setStatus(`Downloading the weights for ${variantLabel(variant)} (${Math.round(variant.bytes / 1e6)} MB)`);
    const chunks = [];
    for (const file of variant.files) chunks.push(await (await fetchOk(file)).arrayBuffer());
    const joined = PackMath.joinChunks(chunks);
    if (joined.byteLength !== variant.bytes) {
      throw new Error(
        `the weights for ${variantName(variant)} are ${joined.byteLength} bytes, not ${variant.bytes}`,
      );
    }
    state.weights[variant.name] = joined;
  }
  return PackMath.splitTensors(state.weights[variant.name], variant.tensors);
}

async function selectBackend(backend) {
  if (tf.getBackend() === backend.name) return;
  let started;
  try {
    started = await withTimeout(tf.setBackend(backend.name), START_TIMEOUT_MS, `starting ${backend.label}`);
  } catch (error) {
    throw new Error(`${backend.label} did not start: ${message(error)}`);
  }
  if (!started) throw new Error(`${backend.label} is not available in this browser`);
  const facts = backendFacts(backend);
  if (facts.gpu) state.chip = facts.gpu;
  drawDevice();
  // WebGPU reports running out of memory and invalid commands here, not from
  // the call that caused them.
  const device = tf.backend().device;
  if (device && device.addEventListener) {
    device.addEventListener("uncapturederror", (event) => {
      state.gpuErrors.push(event.error ? event.error.message : "unknown error");
    });
  }
}

// Drop the backend in use with everything it holds on the graphics chip.
// TensorFlow.js keeps the buffers of freed tensors for reuse and never gives
// them back, so without this the memory of every network tried would add up,
// and a phone ends a page that holds too much.
function releaseBackend() {
  if (!tf.getBackend()) return;
  const device = tf.backend().device;
  tf.engine().reset();
  if (device && device.destroy) device.destroy();
}

// One pass: the network, then the heatmaps read back from the graphics chip,
// which is what makes the browser finish the work and what an app would wait
// for. `hidden` says the page was out of sight for some of it.
async function runOnce(model, input) {
  const hides = state.hides;
  const hiddenAtStart = document.hidden;
  const started = performance.now();
  const output = model.forward(input);
  try {
    const data = await withTimeout(output.data(), RUN_TIMEOUT_MS, "one pass");
    const ms = performance.now() - started;
    return { ms, data, hidden: hiddenAtStart || state.hides !== hides };
  } finally {
    output.dispose();
  }
}

// Build `variant` on `backend`, hand it and the fixed input to `use`, and
// release the backend afterwards, which frees both.
async function withModel(backend, variant, use) {
  try {
    const tensors = await loadTensors(variant);
    await selectBackend(backend);
    const { height, width, channels } = state.manifest.input;
    const model = TrackNetJs.build(tf, tensors);
    const input = tf.tensor4d(PackMath.fixedInput(height, width, channels), [1, height, width, channels]);
    return await use(model, input);
  } finally {
    releaseBackend();
  }
}

async function measure(backend, variant, model, input) {
  const { height, width } = state.manifest.input;
  const first = await runOnce(model, input);
  const error = PackMath.referenceError(
    first.data, height, width, HEATMAPS, state.manifest.reference_stride, variant.reference,
  );
  const times = [];
  let hiddenPasses = 0;
  const started = performance.now();
  while (
    times.length < TIMING.maxRuns &&
    (times.length < TIMING.minRuns || performance.now() - started < TIMING.budgetMs)
  ) {
    const pass = await runOnce(model, input);
    if (!pass.hidden) {
      times.push(pass.ms);
    } else if (++hiddenPasses > MAX_HIDDEN_PASSES) {
      throw new Error("the page was hidden or the screen locked: keep it open and in front");
    }
  }
  return {
    ...backendFacts(backend),
    firstMs: first.ms,
    ...PackMath.summarize(times),
    hiddenPasses,
    maxError: error.max,
    meanError: error.mean,
    memory: tf.memory(),
  };
}

// The output is PyTorch's, to within what half precision costs. False for NaN.
function rightOutput(row) {
  return row.maxError <= CLOSE;
}

async function runAll() {
  if (!state.manifest) state.manifest = await (await fetchOk("manifest.json")).json();
  state.run += 1;
  state.rows = [];
  el("rows").replaceChildren();
  el("sustain").hidden = true;
  drawDevice();
  // Every record has an id of its own, so no document is ever written twice.
  save("sessions", `${state.session}-${state.run}`, { run: state.run, ...describeDevice() });
  for (const backend of BACKENDS) {
    try {
      await selectBackend(backend);
    } catch (error) {
      await addRow({ backend: backend.name, error: message(error) });
      continue;
    }
    let stop = null; // why the wider networks are not run, once one says so
    for (const variant of state.manifest.variants) {
      const row = {
        backend: backend.name,
        variant: variant.name,
        baseChannels: variant.base_channels,
        gmacs: variant.macs / 1e9,
      };
      if (stop) {
        await addRow({ ...row, skipped: stop });
        continue;
      }
      setStatus(`${backend.label}: timing ${variantLabel(variant)}`);
      state.gpuErrors = [];
      try {
        Object.assign(
          row,
          await withModel(backend, variant, (model, input) => measure(backend, variant, model, input)),
        );
        if (!rightOutput(row)) {
          stop = `not run: ${variantName(variant)} gave the wrong output`;
        } else if (row.median > SKIP_WIDER_MS) {
          stop = `not run: ${variantName(variant)} already took ${formatMs(row.median)} ms`;
        }
      } catch (error) {
        row.error = message(error);
        stop = `not run: ${variantName(variant)} failed`;
      }
      if (state.gpuErrors.length) row.gpuErrors = state.gpuErrors;
      await addRow(row);
    }
    // A later backend is a fallback: it adds nothing once one has worked, and
    // WebGL holds several times the memory, which a phone may not give.
    if (timedRows().length) break;
  }
  setStatus("Done.");
  offerSustained();
}

// ---- Results ---------------------------------------------------------------

function cell(text, className) {
  const td = document.createElement("td");
  td.textContent = text;
  if (className) td.className = className;
  return td;
}

function checkCell(maxError) {
  if (maxError <= MATCHES) return cell("matches PyTorch", "good");
  if (maxError <= CLOSE) return cell(`close: off by up to ${maxError.toFixed(3)}`, "warn");
  return cell(`wrong: off by up to ${maxError.toFixed(2)}`, "bad");
}

// Show the row and save it. Resolves once the save has succeeded or failed.
function addRow(row) {
  state.rows.push(row);
  const saved = save("runs", `${state.session}-${state.run}-${row.backend}-${row.variant || "start"}`, {
    run: state.run,
    ...row,
  });
  const backend = backendOf(row);
  const variant = variantOf(row);
  const tr = document.createElement("tr");
  // The network, with what it ran on and its cost on a second line.
  const network = cell(variant ? variantName(variant) : "All sizes");
  const detail = document.createElement("small");
  detail.textContent = variant ? `${backend.label} · ${gmacsText(variant)}` : backend.label;
  network.append(detail);
  tr.append(network);
  if (row.error || row.skipped) {
    const untimed = cell(row.error || row.skipped, row.error ? "bad" : "muted");
    untimed.colSpan = 3;
    tr.append(untimed);
  } else {
    const fits = rightOutput(row) && row.median <= FRAME_BUDGET_MS;
    tr.append(
      cell(formatMs(row.median), "number"),
      cell((1000 / row.median).toFixed(1), fits ? "number good" : "number"),
      checkCell(row.maxError),
    );
  }
  const empty = el("rows").querySelector(".empty");
  if (empty) empty.remove();
  el("rows").append(tr);
  return saved;
}

// ---- The three-minute run --------------------------------------------------

function timedRows() {
  return state.rows.filter((row) => !row.error && !row.skipped && rightOutput(row));
}

// Offer every row that ran and gave the right output, starting on the largest
// network that kept up with 30 frames a second, or failing that the fastest.
function offerSustained() {
  const rows = timedRows();
  if (!rows.length) return;
  const select = el("sustain-target");
  select.replaceChildren();
  rows.forEach((row, index) => {
    const option = document.createElement("option");
    option.value = String(index);
    option.textContent = `${variantLabel(variantOf(row))} on ${backendOf(row).label} (${formatMs(row.median)} ms)`;
    select.append(option);
  });
  const inBudget = rows.filter((row) => row.median <= FRAME_BUDGET_MS);
  const choice = inBudget.length
    ? inBudget.reduce((best, row) => (row.gmacs > best.gmacs ? row : best))
    : rows.reduce((best, row) => (row.median < best.median ? row : best));
  select.value = String(rows.indexOf(choice));
  el("sustain").hidden = false;
}

async function runSustained() {
  const row = timedRows()[Number(el("sustain-target").value)];
  const backend = backendOf(row);
  const variant = variantOf(row);
  const bucketCount = Math.ceil(SUSTAIN.seconds / SUSTAIN.bucketSeconds);
  const buckets = Array.from({ length: bucketCount }, () => []);
  let hiddenPasses = 0;
  let error = null;
  state.sustains += 1;
  state.gpuErrors = [];
  el("sustain-rows").replaceChildren();
  el("sustain-stop").hidden = false;
  try {
    await withModel(backend, variant, async (model, input) => {
      await runOnce(model, input);
      const started = performance.now();
      for (;;) {
        const elapsed = (performance.now() - started) / 1000;
        if (state.stop || elapsed >= SUSTAIN.seconds) break;
        setStatus(`${backend.label}, ${variantLabel(variant)}: ${Math.floor(elapsed)} of ${SUSTAIN.seconds} s`);
        const pass = await runOnce(model, input);
        if (pass.hidden) hiddenPasses += 1;
        else buckets[Math.floor(elapsed / SUSTAIN.bucketSeconds)].push(pass.ms);
      }
    });
  } catch (caught) {
    error = message(caught);
  }
  el("sustain-stop").hidden = true;
  const summary = buckets
    .map((times, index) => ({ fromSecond: index * SUSTAIN.bucketSeconds, times }))
    .filter((bucket) => bucket.times.length)
    .map(({ fromSecond, times }) => ({ fromSecond, ...PackMath.summarize(times) }));
  for (const bucket of summary) {
    const tr = document.createElement("tr");
    tr.append(
      cell(`${bucket.fromSecond}–${bucket.fromSecond + SUSTAIN.bucketSeconds} s`),
      cell(formatMs(bucket.median), "number"),
      cell(String(bucket.runs), "number"),
    );
    el("sustain-rows").append(tr);
  }
  save("sustained", `${state.session}-${state.run}-${row.backend}-${row.variant}-${state.sustains}`, {
    run: state.run,
    backend: row.backend,
    variant: row.variant,
    stopped: state.stop,
    screenKeptOn: state.awake,
    hiddenPasses,
    gpuErrors: state.gpuErrors,
    error,
    buckets: summary,
  });
  if (error) throw new Error(error);
  const last = summary[summary.length - 1];
  const outcome =
    summary.length > 1
      ? `Done: ${formatMs(summary[0].median)} ms per frame at the start, ${formatMs(last.median)} ms at the end.`
      : "Done.";
  const dropped = hiddenPasses
    ? ` ${hiddenPasses} passes were left out because the page was hidden: the device cooled meanwhile.`
    : "";
  setStatus(outcome + dropped);
}

// ---- Controls --------------------------------------------------------------

async function keepAwake() {
  try {
    return await navigator.wakeLock.request("screen");
  } catch {
    return null; // not offered or refused: the test still runs
  }
}

function setBusy(busy) {
  state.busy = busy;
  el("run").disabled = busy;
  el("sustain-run").disabled = busy;
}

// Run `task` with the buttons off and the screen kept on; show what stopped it.
async function guarded(task) {
  if (state.busy) return;
  setBusy(true);
  state.stop = false;
  const lock = await keepAwake();
  state.awake = Boolean(lock);
  try {
    if (typeof tf === "undefined") throw new Error("TensorFlow.js did not load");
    await task();
  } catch (error) {
    setStatus(`Stopped: ${message(error)}`);
    save("failures", `${state.session}-${Date.now().toString(36)}`, { error: message(error) });
  } finally {
    if (lock) lock.release().catch(() => {});
    setBusy(false);
  }
}

el("run").addEventListener("click", () => guarded(runAll));
el("sustain-run").addEventListener("click", () => guarded(runSustained));
el("sustain-stop").addEventListener("click", () => {
  state.stop = true;
});
