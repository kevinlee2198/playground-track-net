"use strict";

const BACKENDS = [
  { name: "webgpu", label: "WebGPU" },
  { name: "webgl", label: "WebGL" },
];
const HEATMAPS = 3;
const FRAME_BUDGET_MS = 1000 / 30;
const TIMING = { minRuns: 3, maxRuns: 40, budgetMs: 6000 };
const RUN_TIMEOUT_MS = 120000;
const START_TIMEOUT_MS = 30000;
const SAVE_TIMEOUT_MS = 10000;
const SAVE_RETRY_MS = 1000;
const DOWNLOAD_TIMEOUT_MS = 120000;
const MAX_GPU_ERRORS_KEPT = 10;
const HIDDEN_MESSAGE = "the page was hidden or the screen locked: keep it open and in front";
const SKIP_WIDER_MS = 1000;
const MAX_HIDDEN_PASSES = 5;
const SUSTAIN = { seconds: 180, bucketSeconds: 15 };
const MATCHES = 2e-3;
const CLOSE = 5e-2;

const el = (id) => document.getElementById(id);
const state = {
  session: `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`,
  run: 0,
  sustains: 0,
  manifest: null,
  weights: {},
  rows: [],
  busy: false,
  stop: false,
  saved: 0,
  saveFailed: false,
  hides: 0,
  awake: null,
  chip: null,
  lock: null,
  gpuErrors: [],
  gpuErrorCount: 0,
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

function backendOf(row) {
  return BACKENDS.find((backend) => backend.name === row.backend);
}

function variantOf(row) {
  return state.manifest.variants.find((variant) => variant.name === row.variant);
}

function withTimeout(promise, ms, what) {
  let timer;
  const late = new Promise((_, reject) => {
    const error = new Error(`${what}: nothing after ${ms / 1000} s`);
    timer = setTimeout(() => reject(Object.assign(error, { timedOut: true })), ms);
  });
  return Promise.race([promise, late]).finally(() => clearTimeout(timer));
}

function pause(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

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

let saving = Promise.resolve();
function save(collection, id, data) {
  const record = JSON.parse(
    JSON.stringify({ session: state.session, at: new Date().toISOString(), ...data }),
  );
  window.dispatchEvent(new CustomEvent("speedtest:record", { detail: { collection, id, record } }));
  saving = saving
    .then(async () => {
      const db = await getStore();
      if (!db) throw new Error("this page has no store");
      const write = () =>
        withTimeout(db.collection(collection).doc(id).set(record), SAVE_TIMEOUT_MS, "saving");
      try {
        await write();
      } catch (error) {
        if (error?.timedOut) throw error;
        await pause(SAVE_RETRY_MS);
        await write();
      }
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

document.addEventListener("visibilitychange", () => {
  if (document.hidden) state.hides += 1;
  else if (state.busy) keepAwake(); // the browser drops the lock when the page is hidden
});

function whenVisible() {
  if (!document.hidden) return Promise.resolve();
  return new Promise((resolve) => {
    const check = () => {
      if (document.hidden) return;
      document.removeEventListener("visibilitychange", check);
      resolve();
    };
    document.addEventListener("visibilitychange", check);
  });
}

function clearGpuErrors() {
  state.gpuErrors = [];
  state.gpuErrorCount = 0;
}

function noteGpuError(text) {
  state.gpuErrorCount += 1;
  if (state.gpuErrors.length < MAX_GPU_ERRORS_KEPT) state.gpuErrors.push(text);
}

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
  } catch {}
  return facts;
}

async function fetchOk(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  return response;
}

async function download(url, read) {
  const get = () => withTimeout(fetchOk(url).then(read), DOWNLOAD_TIMEOUT_MS, url);
  try {
    return await get();
  } catch {
    return await get();
  }
}

async function loadTensors(variant) {
  if (!state.weights[variant.name]) {
    setStatus(`Downloading the weights for ${variantLabel(variant)} (${Math.round(variant.bytes / 1e6)} MB)`);
    const chunks = [];
    for (const file of variant.files) {
      chunks.push(await download(file, (response) => PackMath.readChunk(file, response)));
    }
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
  // TensorFlow.js names a backend as the one in use before it has started
  // it, so the name alone does not say that one is running.
  if (tf.getBackend() === backend.name && tf.engine().backendInstance) return;
  try {
    let started;
    try {
      started = await withTimeout(tf.setBackend(backend.name), START_TIMEOUT_MS, `starting ${backend.label}`);
    } catch (error) {
      throw new Error(`${backend.label} did not start: ${message(error)}`);
    }
    if (!started) throw new Error(`${backend.label} is not available in this browser`);
  } catch (error) {
    // A start that failed or is still pending makes TensorFlow.js refuse
    // every later call, on any backend, until the engine is reset.
    releaseBackend();
    throw error;
  }
  const facts = backendFacts(backend);
  if (facts.gpu) state.chip = facts.gpu;
  drawDevice();
  watchDevice();
}

// WebGPU reports running out of memory, invalid commands and a lost device
// on the device, not from the call that caused them.
function watchDevice() {
  try {
    const device = tf.backend().device;
    if (!device) return;
    device.addEventListener("uncapturederror", (event) => {
      noteGpuError(event.error ? event.error.message : "unknown error");
    });
    if (device.lost) {
      device.lost.then((info) => {
        if (info.reason !== "destroyed") noteGpuError(`device lost: ${info.message}`);
      });
    }
  } catch {}
}

// TensorFlow.js keeps the buffers of freed tensors for reuse and never gives
// them back.
function releaseBackend() {
  const engine = tf.engine();
  const devices = Object.values(engine.registry || {})
    .map((backend) => backend && backend.device)
    .filter(Boolean);
  engine.reset();
  for (const device of devices) device.destroy();
}

// One pass: the network, then the heatmaps read back from the graphics chip,
// which is what makes the browser finish the work.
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
  const check = (pass) =>
    PackMath.referenceError(
      pass.data, height, width, HEATMAPS, state.manifest.reference_stride, variant.reference,
    );
  const first = await runOnce(model, input);
  let last = first;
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
      last = pass;
    } else if (++hiddenPasses > MAX_HIDDEN_PASSES) {
      throw new Error(HIDDEN_MESSAGE);
    }
  }
  const firstError = check(first);
  return {
    ...backendFacts(backend),
    firstMs: first.ms,
    ...PackMath.summarize(times),
    hiddenPasses,
    maxError: Math.max(firstError.max, check(last).max),
    meanError: firstError.mean,
    memory: tf.memory(),
  };
}

async function timeNetwork(backend, variant) {
  try {
    await loadTensors(variant);
  } catch (error) {
    throw Object.assign(new Error(message(error)), { interruption: "download" });
  }
  for (let retried = false; ; retried = true) {
    await whenVisible();
    const hides = state.hides;
    clearGpuErrors();
    try {
      return await withModel(backend, variant, (model, input) => measure(backend, variant, model, input));
    } catch (error) {
      if (state.hides === hides) throw error;
      if (retried) throw Object.assign(new Error(HIDDEN_MESSAGE), { interruption: "hidden" });
      setStatus("Paused: bring this page back to the front to go on.");
      await whenVisible();
      setStatus(`${backend.label}: timing ${variantLabel(variant)} again`);
    }
  }
}

function rightOutput(row) {
  return row.maxError <= CLOSE && !row.gpuErrorCount;
}

function usable(row) {
  return !row.error && !row.skipped && rightOutput(row);
}

async function runAll() {
  if (!state.manifest) state.manifest = await download("manifest.json", (response) => response.json());
  state.run += 1;
  state.rows = [];
  el("rows").replaceChildren();
  el("sustain").hidden = true;
  drawDevice();
  save("sessions", `${state.session}-${state.run}`, { run: state.run, ...describeDevice() });
  for (const backend of BACKENDS) {
    try {
      await selectBackend(backend);
    } catch (error) {
      await addRow({ backend: backend.name, error: message(error) });
      continue;
    }
    let stop = null;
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
      await save("attempts", `${state.session}-${state.run}-${backend.name}-${variant.name}`, {
        run: state.run,
        backend: backend.name,
        variant: variant.name,
      });
      try {
        Object.assign(row, await timeNetwork(backend, variant));
      } catch (error) {
        row.error = message(error);
        if (error?.interruption) row.interruption = error.interruption;
      }
      if (state.gpuErrorCount) {
        Object.assign(row, { gpuErrors: state.gpuErrors, gpuErrorCount: state.gpuErrorCount });
      }
      const name = variantName(variant);
      if (row.error) {
        if (!row.interruption) stop = `not run: ${name} failed`;
      } else if (row.gpuErrorCount) {
        stop = `not run: ${name} had graphics errors`;
      } else if (!rightOutput(row)) {
        stop = `not run: ${name} gave the wrong output`;
      } else if (row.median > SKIP_WIDER_MS) {
        stop = `not run: ${name} already took ${formatMs(row.median)} ms`;
      }
      await addRow(row);
    }
    if (state.rows.some((row) => row.interruption || usable(row))) break;
  }
  if (tf.engine().backendInstance) releaseBackend();
  setStatus("Done.");
  offerSustained();
}

function cell(text, className) {
  const td = document.createElement("td");
  td.textContent = text;
  if (className) td.className = className;
  return td;
}

function checkCell({ maxError, gpuErrors, gpuErrorCount }) {
  if (gpuErrorCount) return cell(`graphics errors (${gpuErrorCount}): ${gpuErrors[0]}`, "bad");
  if (maxError <= MATCHES) return cell("matches PyTorch", "good");
  if (maxError <= CLOSE) return cell(`close: off by up to ${maxError.toFixed(3)}`, "warn");
  return cell(`wrong: off by up to ${maxError.toFixed(2)}`, "bad");
}

function addRow(row) {
  state.rows.push(row);
  const saved = save("runs", `${state.session}-${state.run}-${row.backend}-${row.variant || "start"}`, {
    run: state.run,
    ...row,
  });
  const backend = backendOf(row);
  const variant = variantOf(row);
  const tr = document.createElement("tr");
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
      checkCell(row),
    );
  }
  const empty = el("rows").querySelector(".empty");
  if (empty) empty.remove();
  el("rows").append(tr);
  return saved;
}

function timedRows() {
  return state.rows.filter(usable);
}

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
  clearGpuErrors();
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
    gpuErrorCount: state.gpuErrorCount,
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

async function keepAwake() {
  let lock = null;
  try {
    lock = await navigator.wakeLock.request("screen");
  } catch {}
  if (lock && !state.busy) {
    lock.release().catch(() => {});
    return;
  }
  state.lock = lock;
  state.awake = Boolean(lock);
}

function setBusy(busy) {
  state.busy = busy;
  el("run").disabled = busy;
  el("sustain-run").disabled = busy;
}

async function guarded(task) {
  if (state.busy) return;
  setBusy(true);
  state.stop = false;
  await keepAwake();
  try {
    if (typeof tf === "undefined") throw new Error("TensorFlow.js did not load");
    await task();
  } catch (error) {
    setStatus(`Stopped: ${message(error)}`);
    save("failures", `${state.session}-${Date.now().toString(36)}`, { error: message(error) });
  } finally {
    if (state.lock) state.lock.release().catch(() => {});
    state.lock = null;
    setBusy(false);
  }
}

el("run").addEventListener("click", () => guarded(runAll));
el("sustain-run").addEventListener("click", () => guarded(runSustained));
el("sustain-stop").addEventListener("click", () => {
  state.stop = true;
});
