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
const SAVE_RETRY_MS = 1000; // before the one more try the store asks for after a refusal
const DOWNLOAD_TIMEOUT_MS = 120000; // for one file of the pack
const MAX_GPU_ERRORS_KEPT = 10; // a record has a size limit; the count is kept in full
const HIDDEN_MESSAGE = "the page was hidden or the screen locked: keep it open and in front";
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
  lock: null, // the screen wake lock, while a test runs
  // Errors the graphics chip reported outside any call, for the network being
  // timed: the first MAX_GPU_ERRORS_KEPT of them, and how many there were.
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

// The backend and the variant a result row names (no variant on a row for a
// backend that did not start).
function backendOf(row) {
  return BACKENDS.find((backend) => backend.name === row.backend);
}

function variantOf(row) {
  return state.manifest.variants.find((variant) => variant.name === row.variant);
}

// Rejects with an error marked `timedOut` if `promise` has not settled in time.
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
      const write = () =>
        withTimeout(db.collection(collection).doc(id).set(record), SAVE_TIMEOUT_MS, "saving");
      try {
        await write();
      } catch (error) {
        // One more try after a refusal, as the store asks. Not after a
        // timeout: that write may still land, and two must not overlap.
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

// ---- The device ------------------------------------------------------------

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

// The whole of `url`, as `read` takes it from the response. A phone's
// connection drops and stalls, so a failure or DOWNLOAD_TIMEOUT_MS without an
// answer gets one more try.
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
  } catch {
    // An internal of TensorFlow.js that is not where it was: the rows go without.
  }
}

// Drop every backend started, with everything it holds on the graphics chip.
// TensorFlow.js keeps the buffers of freed tensors for reuse and never gives
// them back, so without this the memory of every network tried would add up,
// and a phone ends a page that holds too much.
function releaseBackend() {
  const engine = tf.engine();
  const devices = Object.values(engine.registry || {})
    .map((backend) => backend && backend.device)
    .filter(Boolean);
  engine.reset();
  for (const device of devices) device.destroy();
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
  // The last pass is checked as well as the first: a chip that has run out
  // of memory part of the way can skip work, which is fast and wrong.
  const firstError = check(first);
  return {
    ...backendFacts(backend),
    firstMs: first.ms,
    ...PackMath.summarize(times),
    hiddenPasses,
    maxError: Math.max(firstError.max, check(last).max), // NaN if either is
    meanError: firstError.mean,
    memory: tf.memory(),
  };
}

// Time `variant` on `backend`. A failure while the page was out of sight
// says nothing about the device (the browser suspends the graphics chip and
// fires every timer late), so the network is run once more when the page is
// back. An error marked `interruption` is one the backend is not to blame for.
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

// The output is PyTorch's, to within what half precision costs, and the
// graphics chip reported no error while making it. False for NaN.
function rightOutput(row) {
  return row.maxError <= CLOSE && !row.gpuErrorCount;
}

// A row with a timing that can be believed.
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
      // Saved before the network runs: if the browser ends the page during
      // it, an attempt without a result says which network that was.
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
    // A later backend is a fallback for one that does not work. It is not
    // tried once this one has timed a network (it would add nothing, and
    // WebGL holds several times the memory), nor when a network here was
    // stopped by a hidden page or a failed download, which says nothing
    // against this backend.
    if (state.rows.some((row) => row.interruption || usable(row))) break;
  }
  // The backend started above, if no network got as far as using it.
  if (tf.engine().backendInstance) releaseBackend();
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

function checkCell({ maxError, gpuErrors, gpuErrorCount }) {
  if (gpuErrorCount) return cell(`graphics errors (${gpuErrorCount}): ${gpuErrors[0]}`, "bad");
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
      checkCell(row),
    );
  }
  const empty = el("rows").querySelector(".empty");
  if (empty) empty.remove();
  el("rows").append(tr);
  return saved;
}

// ---- The three-minute run --------------------------------------------------

function timedRows() {
  return state.rows.filter(usable);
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

// ---- Controls --------------------------------------------------------------

// Ask the browser to keep the screen on. Asked again each time the page
// comes back to the front during a test, since hiding it drops the lock.
async function keepAwake() {
  let lock = null;
  try {
    lock = await navigator.wakeLock.request("screen");
  } catch {
    // Not offered or refused: the test still runs.
  }
  if (lock && !state.busy) {
    lock.release().catch(() => {}); // the test ended while the browser was answering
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

// Run `task` with the buttons off and the screen kept on; show what stopped it.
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
