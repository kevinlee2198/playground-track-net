// The speed-test page. It times the V2 U-Net (model.js) on this device's
// graphics chip through TensorFlow.js: every backend in BACKENDS, every width
// in the weight pack, smallest first. Each output is checked against
// PyTorch's, and every result is saved as soon as it exists, so a browser
// that gives up part of the way through still leaves the earlier ones.
"use strict";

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
// Once a network takes longer than this on a backend, the wider ones are not
// tried there: they would take minutes and say nothing new.
const SKIP_WIDER_MS = 1000;
const SUSTAIN = { seconds: 180, bucketSeconds: 15 };
// Largest difference from PyTorch's heatmaps, which are in [0, 1]. Full
// float32 arithmetic stays far below MATCHES; a phone's WebGL works in half
// precision and lands between the two.
const MATCHES = 2e-3;
const CLOSE = 5e-2;

const el = (id) => document.getElementById(id);
const state = {
  session: `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`,
  manifest: null,
  weights: {}, // variant name -> its weight files, joined
  rows: [],
  busy: false,
  stop: false,
  saved: 0,
  saveFailed: false,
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

function variantLabel(variant) {
  return `${variantName(variant)}, ${(variant.macs / 1e9).toFixed(1)} GMACs`;
}

// ---- Saving ----------------------------------------------------------------

// The page's shared store when it is published as an artifact, where Claude
// reads the results; null anywhere else. One write at a time.
const store = window.claude ? window.claude.use("db").catch(() => null) : Promise.resolve(null);
let saving = Promise.resolve();

function save(collection, id, data) {
  // Through JSON, so the record holds nothing the store refuses (NaN, undefined).
  const record = JSON.parse(
    JSON.stringify({ session: state.session, at: new Date().toISOString(), ...data }),
  );
  window.dispatchEvent(new CustomEvent("speedtest:record", { detail: { collection, id, record } }));
  saving = saving
    .then(async () => {
      const db = await store;
      if (!db) throw new Error("this page has no store");
      await db.collection(collection).doc(id).set(record);
      state.saved += 1;
    })
    .catch(() => {
      state.saveFailed = true;
    })
    .then(drawSaved);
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

async function describeDevice() {
  const device = {
    userAgent: navigator.userAgent,
    screen: `${screen.width}x${screen.height} at ${window.devicePixelRatio}x`,
    cores: navigator.hardwareConcurrency || null,
    framed: window.self !== window.top,
    tfjs: tf.version.tfjs,
    webgpu: "gpu" in navigator,
    adapter: null,
    webglRenderer: null,
  };
  try {
    const adapter = device.webgpu ? await navigator.gpu.requestAdapter() : null;
    if (adapter && adapter.info) {
      const { vendor, architecture, device: model, description } = adapter.info;
      device.adapter = { vendor, architecture, device: model, description };
    } else if (device.webgpu) {
      device.adapter = adapter ? {} : "none offered";
    }
  } catch (error) {
    device.adapter = `failed: ${message(error)}`;
  }
  try {
    const gl = document.createElement("canvas").getContext("webgl2");
    const names = gl && gl.getExtension("WEBGL_debug_renderer_info");
    device.webglRenderer = gl ? gl.getParameter(names ? names.UNMASKED_RENDERER_WEBGL : gl.RENDERER) : null;
  } catch (error) {
    device.webglRenderer = `failed: ${message(error)}`;
  }
  return device;
}

function drawDevice(device) {
  const adapter = device.adapter && typeof device.adapter === "object" ? device.adapter : {};
  const chip = [adapter.vendor, adapter.architecture].filter(Boolean).join(" ") || device.webglRenderer;
  el("device").textContent =
    `Graphics chip: ${chip || "not reported"}. ` +
    `WebGPU is ${device.webgpu ? "offered" : "not offered"} by this browser.`;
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
    state.weights[variant.name] = PackMath.joinChunks(chunks);
  }
  return PackMath.splitTensors(state.weights[variant.name], variant.tensors);
}

async function selectBackend(backend) {
  if (tf.getBackend() === backend.name) return;
  let started;
  try {
    started = await tf.setBackend(backend.name);
    await tf.ready();
  } catch (error) {
    throw new Error(`${backend.label} did not start: ${message(error)}`);
  }
  if (!started) throw new Error(`${backend.label} is not available in this browser`);
}

function withTimeout(promise, ms) {
  let timer;
  const late = new Promise((_, reject) => {
    timer = setTimeout(() => reject(new Error(`no result after ${ms / 1000} s`)), ms);
  });
  return Promise.race([promise, late]).finally(() => clearTimeout(timer));
}

// One pass: the network, then the heatmaps read back from the graphics chip,
// which is what makes the browser finish the work and what an app would wait
// for.
async function runOnce(model, input) {
  const started = performance.now();
  const output = model.forward(input);
  try {
    const data = await withTimeout(output.data(), RUN_TIMEOUT_MS);
    return { ms: performance.now() - started, data };
  } finally {
    output.dispose();
  }
}

// Build `variant` on `backend`, hand it and the fixed input to `use`, and free
// both afterwards.
async function withModel(backend, variant, use) {
  const tensors = await loadTensors(variant);
  await selectBackend(backend);
  const { height, width, channels } = state.manifest.input;
  const model = TrackNetJs.build(tf, tensors);
  const input = tf.tensor4d(PackMath.fixedInput(height, width, channels), [1, height, width, channels]);
  try {
    return await use(model, input);
  } finally {
    input.dispose();
    model.dispose();
  }
}

async function measure(model, input, variant) {
  const { height, width } = state.manifest.input;
  const first = await runOnce(model, input);
  const error = PackMath.referenceError(
    first.data, height, width, HEATMAPS, state.manifest.reference_stride, variant.reference,
  );
  const times = [];
  const started = performance.now();
  while (
    times.length < TIMING.maxRuns &&
    (times.length < TIMING.minRuns || performance.now() - started < TIMING.budgetMs)
  ) {
    times.push((await runOnce(model, input)).ms);
  }
  return {
    firstMs: first.ms,
    ...PackMath.summarize(times),
    maxError: error.max,
    meanError: error.mean,
  };
}

async function runAll() {
  if (!state.manifest) state.manifest = await (await fetchOk("manifest.json")).json();
  const device = await describeDevice();
  drawDevice(device);
  save("sessions", state.session, device);
  state.rows = [];
  el("rows").replaceChildren();
  el("sustain").hidden = true;
  for (const backend of BACKENDS) {
    try {
      await selectBackend(backend);
    } catch (error) {
      addRow({ backend: backend.name, error: message(error) });
      continue;
    }
    let slow = null; // why the wider networks are skipped, once one was too slow
    for (const variant of state.manifest.variants) {
      const row = {
        backend: backend.name,
        variant: variant.name,
        baseChannels: variant.base_channels,
        gmacs: variant.macs / 1e9,
      };
      if (slow) {
        addRow({ ...row, skipped: slow });
        continue;
      }
      setStatus(`${backend.label}: timing ${variantLabel(variant)}`);
      try {
        Object.assign(row, await withModel(backend, variant, (model, input) => measure(model, input, variant)));
        if (row.median > SKIP_WIDER_MS) {
          slow = `not run: ${variantName(variant)} already took ${formatMs(row.median)} ms`;
        }
      } catch (error) {
        row.error = message(error);
      }
      addRow(row);
    }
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
  return cell(`wrong: off by up to ${Number(maxError).toFixed(2)}`, "bad");
}

function addRow(row) {
  state.rows.push(row);
  save("runs", `${state.session}-${row.backend}-${row.variant || "start"}`, row);
  const backend = BACKENDS.find((candidate) => candidate.name === row.backend);
  const variant = state.manifest.variants.find((candidate) => candidate.name === row.variant);
  const tr = document.createElement("tr");
  // The network, with what it ran on and its cost on a second line.
  const network = cell(variant ? variantName(variant) : "All sizes");
  const detail = document.createElement("small");
  detail.textContent = variant
    ? `${backend.label} · ${(variant.macs / 1e9).toFixed(1)} GMACs`
    : backend.label;
  network.append(detail);
  tr.append(network);
  if (row.error || row.skipped) {
    const untimed = cell(row.error || row.skipped, row.error ? "bad" : "muted");
    untimed.colSpan = 3;
    tr.append(untimed);
  } else {
    const fits = row.median <= FRAME_BUDGET_MS;
    tr.append(
      cell(formatMs(row.median), "number"),
      cell((1000 / row.median).toFixed(1), `number ${fits ? "good" : ""}`),
      checkCell(row.maxError),
    );
  }
  const empty = el("rows").querySelector(".empty");
  if (empty) empty.remove();
  el("rows").append(tr);
}

// ---- The three-minute run --------------------------------------------------

function timedRows() {
  return state.rows.filter((row) => !row.error && !row.skipped);
}

// Offer every row that ran, starting on the largest network that kept up
// with 30 frames a second, or failing that the fastest one.
function offerSustained() {
  const rows = timedRows();
  if (!rows.length) return;
  const select = el("sustain-target");
  select.replaceChildren();
  rows.forEach((row, index) => {
    const variant = state.manifest.variants.find((candidate) => candidate.name === row.variant);
    const backend = BACKENDS.find((candidate) => candidate.name === row.backend);
    const option = document.createElement("option");
    option.value = String(index);
    option.textContent = `${variantLabel(variant)} on ${backend.label} (${formatMs(row.median)} ms)`;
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
  const backend = BACKENDS.find((candidate) => candidate.name === row.backend);
  const variant = state.manifest.variants.find((candidate) => candidate.name === row.variant);
  const bucketCount = Math.ceil(SUSTAIN.seconds / SUSTAIN.bucketSeconds);
  const buckets = Array.from({ length: bucketCount }, () => []);
  let error = null;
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
        buckets[Math.floor(elapsed / SUSTAIN.bucketSeconds)].push((await runOnce(model, input)).ms);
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
  save("sustained", `${state.session}-${row.backend}-${row.variant}`, {
    backend: row.backend,
    variant: row.variant,
    stopped: state.stop,
    error,
    buckets: summary,
  });
  if (error) throw new Error(error);
  const last = summary[summary.length - 1];
  setStatus(
    summary.length > 1
      ? `Done: ${formatMs(summary[0].median)} ms per frame at the start, ${formatMs(last.median)} ms at the end.`
      : "Done.",
  );
}

// ---- Controls --------------------------------------------------------------

async function keepAwake() {
  try {
    return await navigator.wakeLock.request("screen");
  } catch {
    return null; // not offered or refused: the test still runs
  }
}

// Run `task` with the buttons off and the screen kept on; show what stopped it.
async function guarded(task) {
  if (state.busy) return;
  state.busy = true;
  state.stop = false;
  el("run").disabled = true;
  el("sustain-run").disabled = true;
  const lock = await keepAwake();
  try {
    if (typeof tf === "undefined") throw new Error("TensorFlow.js did not load");
    await task();
  } catch (error) {
    setStatus(`Stopped: ${message(error)}`);
    save("failures", `${state.session}-${Date.now().toString(36)}`, { error: message(error) });
  } finally {
    if (lock) lock.release().catch(() => {});
    state.busy = false;
    el("run").disabled = false;
    el("sustain-run").disabled = false;
  }
}

el("run").addEventListener("click", () => guarded(runAll));
el("sustain-run").addEventListener("click", () => guarded(runSustained));
el("sustain-stop").addEventListener("click", () => {
  state.stop = true;
});
