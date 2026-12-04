// Tests of the speed-test page's script (speedtest/static/bench.js), run in a
// vm context after the real pack_math.js, with stubs for the DOM, the clock
// and timers, fetch, TensorFlow.js, the network (model.js), the wake lock and
// the artifact's store. Time is fake: a pass takes the milliseconds its script
// says, and the clock jumps to the next timer whenever the page waits. Run by
// tests/test_speedtest.py:
//   node tests/js/speedtest_page_test.js speedtest/static
// Prints {"passed": [names], "failed": [{name, message}]} as JSON.
"use strict";
const fs = require("fs");
const path = require("path");
const vm = require("vm");
const assert = require("assert/strict");

const STATIC = process.argv[2];
const SCRIPTS = ["pack_math.js", "bench.js"].map((name) => ({
  name,
  source: fs.readFileSync(path.join(STATIC, name), "utf8"),
}));

// The page's settings as the tests expect them. Written out here, not read
// from the page, so that a changed threshold fails a case.
const MATCHES = 2e-3;
const CLOSE = 5e-2;
const SKIP_WIDER_MS = 1000;
const MAX_HIDDEN_PASSES = 5;
const RUN_TIMEOUT_MS = 120000;
const START_TIMEOUT_MS = 30000;
const SAVE_TIMEOUT_MS = 10000;
const SAVE_RETRY_MS = 1000;
const DOWNLOAD_TIMEOUT_MS = 120000;
const MAX_GPU_ERRORS_KEPT = 10;
const HIDDEN_MESSAGE = "the page was hidden or the screen locked: keep it open and in front";
const PAUSED = "Paused: bring this page back to the front to go on.";
const SAVED = "Results saved where Claude can read them.";
const NOT_SAVED = "The results could not be saved from this page. Send a screenshot of the table instead.";
const TIMING = { minRuns: 3, maxRuns: 40, budgetMs: 6000 };
const DOC_ID = /^[A-Za-z0-9_\-.~:@+]+$/;

const EPOCH = Date.UTC(2026, 11, 2, 9, 0, 0);
const INPUT = { height: 4, width: 6, channels: 9 };
const STRIDE = 2; // samples rows 1 and 3, columns 1, 3 and 5
const SAMPLED = 2 * 3 * 3;
const NETWORKS = [
  { name: "w8", base_channels: 8, macs: 1.6e9, values: 6 },
  { name: "w16", base_channels: 16, macs: 6.4e9, values: 10 },
  { name: "v2", base_channels: 64, macs: 101.4e9, values: 14 },
];

function makeManifest() {
  return {
    input: { ...INPUT },
    reference_stride: STRIDE,
    variants: NETWORKS.map((network, index) => ({
      name: network.name,
      base_channels: network.base_channels,
      macs: network.macs,
      bytes: network.values * 4,
      files: [`${network.name}-0.bin`, `${network.name}-1.bin`],
      tensors: [{ name: `${network.name}.weight`, shape: [network.values], offset: 0 }],
      reference: Array.from({ length: SAMPLED }, (_, i) => (i + 1) / 20 + index / 100),
    })),
  };
}

function weightValues(index) {
  return Float32Array.from({ length: NETWORKS[index].values }, (_, i) => index * 100 + i / 4);
}

// Each network's weights, cut into two files.
function weightFiles() {
  const files = {};
  NETWORKS.forEach((network, index) => {
    const bytes = new Uint8Array(weightValues(index).buffer);
    files[`${network.name}-0.bin`] = bytes.slice(0, 8).buffer;
    files[`${network.name}-1.bin`] = bytes.slice(8).buffer;
  });
  return files;
}

// Heatmaps equal to the reference on the sampling grid, but for the first
// value compared, which is `error` off or NaN.
function heatmaps(variant, { error = 0, nan = false }) {
  const { height, width } = INPUT;
  const out = new Float32Array(height * width * 3).fill(0.75);
  let i = 0;
  for (let y = STRIDE >> 1; y < height; y += STRIDE) {
    for (let x = STRIDE >> 1; x < width; x += STRIDE) {
      for (let k = 0; k < 3; k++) out[(y * width + x) * 3 + k] = variant.reference[i++];
    }
  }
  const first = ((STRIDE >> 1) * width + (STRIDE >> 1)) * 3;
  out[first] = nan ? NaN : out[first] + error;
  return out;
}

class FakeElement {
  constructor(tagName, id = null) {
    this.tagName = tagName.toUpperCase();
    this.id = id;
    this.childNodes = [];
    this.parentNode = null;
    this.className = "";
    this.hidden = false;
    this.disabled = false;
    this.value = "";
    this.colSpan = 1;
    this.listeners = {};
  }
  get textContent() {
    return this.childNodes.map((node) => (typeof node === "string" ? node : node.textContent)).join("");
  }
  set textContent(text) {
    this.replaceChildren(String(text));
    if (this.onText) this.onText(String(text));
  }
  get children() {
    return this.childNodes.filter((node) => typeof node !== "string");
  }
  // The text directly in this element, without its children's.
  get ownText() {
    return this.childNodes.filter((node) => typeof node === "string").join("");
  }
  adopt(node) {
    if (typeof node !== "string") {
      node.remove();
      node.parentNode = this;
    }
    this.childNodes.push(node);
  }
  append(...nodes) {
    for (const node of nodes) {
      this.adopt(node);
      if (this.onAppend) this.onAppend(node);
    }
  }
  replaceChildren(...nodes) {
    for (const child of this.children) child.parentNode = null;
    this.childNodes = [];
    for (const node of nodes) this.adopt(node);
  }
  remove() {
    if (!this.parentNode) return;
    const siblings = this.parentNode.childNodes;
    siblings.splice(siblings.indexOf(this), 1);
    this.parentNode = null;
  }
  querySelector(selector) {
    assert.match(selector, /^\.[\w-]+$/, "only class selectors are stubbed");
    for (const child of this.children) {
      if (child.className.split(" ").includes(selector.slice(1))) return child;
      const inner = child.querySelector(selector);
      if (inner) return inner;
    }
    return null;
  }
  addEventListener(type, listener) {
    (this.listeners[type] ||= []).push(listener);
  }
}

const unhandled = [];
process.on("unhandledRejection", (reason) => unhandled.push(String(reason && reason.stack ? reason.stack : reason)));
const savedIds = []; // every document id any case's page saved under

// The page loaded afresh. Options:
//   backends: {webgpu, webgl}: "ok" | "unavailable" | "throws" | "hangs", what every setBackend
//     does, or (call) => one of those for the call-th setBackend of that backend
//   engineAtLoad: fields the TensorFlow.js engine has before the page runs
//   passes: ({backend, variant, n, build}) => {ms, error, nan, hangs, throws, hiddenAtStart,
//     hideDuring, hides, gpuError, gpuErrors, deviceLost} for the n-th pass (0 is the first,
//     untimed one) of the build-th model built; `hides` hides the page for good, `gpuErrors`
//     is a number of errors, `deviceLost` the reason the device is lost for
//   buildFails: (backend, variant) => true to make TrackNetJs.build throw
//   store: ({collection, id, nth, tries}) => "ok" | "rejects" | "never" | ms to settle after,
//     for the nth set, the tries-th to that document
//   claude: "ok" | "absent" | "use throws" | "use null" | "use rejects"
//   wakeLock: "granted" | "refused" | "absent";  tf: false for none
//   fetches: (url, attempt) => "ok" | "never" | an HTTP status, for the attempt-th fetch of url
//   manifestStatus: HTTP status of manifest.json;  file: (name, buffer) => the buffer served
function makePage(options = {}) {
  const o = {
    backends: {},
    passes: () => ({}),
    buildFails: () => false,
    store: () => "ok",
    claude: "ok",
    wakeLock: "granted",
    tf: true,
    fetches: () => "ok",
    manifestStatus: 200,
    file: (name, buffer) => buffer,
    ...options,
  };
  const clock = { now: 0 };
  const timers = [];
  let timerIds = 0;
  const manifest = makeManifest();
  const files = weightFiles();
  const page = {
    clock,
    manifest,
    log: [], // {what, detail, at}
    sets: [], // {collection, id, record, startedAt, settledAt}
    events: [],
    builds: [],
    outputs: [],
    devices: [],
    inputs: [],
    statuses: [],
    fetches: {},
    locks: [],
    hidden: false,
    lastBuild: null,
    inFlight: 0,
    maxInFlight: 0,
    docListeners: {},
  };
  const note = (what, detail) => page.log.push({ what, detail, at: clock.now });

  function setTimeoutFake(fn, ms = 0, ...args) {
    const id = ++timerIds;
    timers.push({ id, due: clock.now + Math.max(0, ms), run: () => fn(...args) });
    return id;
  }
  function clearTimeoutFake(id) {
    const index = timers.findIndex((timer) => timer.id === id);
    if (index >= 0) timers.splice(index, 1);
  }
  function fireNextTimer() {
    if (!timers.length) return false;
    timers.sort((a, b) => a.due - b.due || a.id - b.id);
    const timer = timers.shift();
    clock.now = Math.max(clock.now, timer.due);
    timer.run();
    return true;
  }

  const variantNamed = (name) => manifest.variants.find((variant) => variant.name === name);
  const specOf = (build, n) => ({
    ms: 10,
    ...o.passes({ backend: build.backend, variant: build.variant, n, build: build.index }),
  });

  // ---- The DOM
  const els = {};
  for (const id of [
    "run", "status", "device", "rows", "sustain", "sustain-target",
    "sustain-run", "sustain-stop", "sustain-rows", "saved",
  ]) {
    els[id] = new FakeElement(id === "rows" || id === "sustain-rows" ? "tbody" : "div", id);
  }
  els.sustain.hidden = true;
  els["sustain-stop"].hidden = true;
  const empty = new FakeElement("tr");
  empty.className = "empty";
  empty.append(new FakeElement("td"));
  els.rows.append(empty);
  els.status.onText = (text) => page.statuses.push({ text, at: clock.now });
  els.rows.onAppend = () => note("row");

  const document = {
    // A pass's script can have the page hidden when that pass starts.
    get hidden() {
      return page.hidden || Boolean(page.lastBuild && specOf(page.lastBuild, page.lastBuild.passes).hiddenAtStart);
    },
    getElementById: (id) => els[id] || null,
    createElement: (tag) => new FakeElement(tag),
    addEventListener: (type, listener) => {
      (page.docListeners[type] ||= []).push(listener);
    },
    removeEventListener: (type, listener) => {
      const listeners = page.docListeners[type] || [];
      if (listeners.includes(listener)) listeners.splice(listeners.indexOf(listener), 1);
    },
  };
  page.setHidden = (hidden) => {
    page.hidden = hidden;
    for (const listener of [...(page.docListeners.visibilitychange || [])]) listener({});
  };

  // ---- The window, the store and the device
  const db = {
    collection: (collection) => ({
      doc: (id) => ({
        set(record) {
          const entry = {
            collection,
            id,
            nth: page.sets.length,
            tries: page.sets.filter((earlier) => earlier.collection === collection && earlier.id === id).length,
            record: JSON.parse(JSON.stringify(record)),
            startedAt: clock.now,
            settledAt: null,
          };
          page.sets.push(entry);
          note("set", `${collection}/${id.slice(page.state.session.length + 1)}`);
          page.inFlight += 1;
          page.maxInFlight = Math.max(page.maxInFlight, page.inFlight);
          const settle = () => {
            page.inFlight -= 1;
            entry.settledAt = clock.now;
          };
          const how = o.store(entry);
          if (how === "never") return new Promise(() => {});
          if (typeof how === "number") return new Promise((resolve) => setTimeoutFake(() => resolve(settle()), how));
          settle();
          return how === "rejects" ? Promise.reject(new page.Error("quota exceeded")) : Promise.resolve();
        },
      }),
    }),
  };
  const window = {
    devicePixelRatio: 3,
    dispatchEvent(event) {
      const detail = JSON.parse(JSON.stringify(event.detail));
      page.events.push({ type: event.type, ...detail });
      savedIds.push(detail.id);
      return true;
    },
  };
  window.self = window;
  window.top = window;
  if (o.claude !== "absent") {
    window.claude = {
      use(what) {
        assert.equal(what, "db");
        if (o.claude === "use throws") throw new page.Error("no such capability");
        if (o.claude === "use null") return Promise.resolve(null);
        if (o.claude === "use rejects") return Promise.reject(new page.Error("refused"));
        return Promise.resolve(db);
      },
    };
  }
  class CustomEvent {
    constructor(type, init = {}) {
      this.type = type;
      this.detail = init.detail;
    }
  }
  const navigator = { userAgent: "TestPhone/1.0", hardwareConcurrency: 8, gpu: {} };
  if (o.wakeLock !== "absent") {
    navigator.wakeLock = {
      request(type) {
        assert.equal(type, "screen");
        if (o.wakeLock === "refused") return Promise.reject(new page.Error("NotAllowedError"));
        const lock = { released: false, release: async () => (lock.released = true) };
        page.locks.push(lock);
        return Promise.resolve(lock);
      },
    };
  }

  async function fetchFake(url) {
    page.fetches[url] = (page.fetches[url] || 0) + 1;
    note("fetch", url);
    const how = o.fetches(url, page.fetches[url] - 1);
    if (how === "never") return new Promise(() => {});
    if (typeof how === "number") return { ok: false, status: how };
    if (url === "manifest.json") {
      return {
        ok: o.manifestStatus === 200,
        status: o.manifestStatus,
        json: async () => structuredClone(manifest),
      };
    }
    assert.ok(url in files, `no file ${url}`);
    const buffer = o.file(url, files[url].slice(0));
    return { ok: true, status: 200, arrayBuffer: async () => buffer };
  }

  // ---- TensorFlow.js and the network
  // As TensorFlow.js 4.22.0's engine: setBackend names the backend in use
  // before it has started, and the name stays after a start that fails or
  // hangs; a start under way makes the library refuse every call, on any
  // backend, until reset() clears it with every backend started.
  const engine = {
    registry: {},
    backendInstance: null,
    backendName: null,
    pending: false,
    reset() {
      note("reset", engine.backendName);
      Object.assign(engine, { registry: {}, backendInstance: null, backendName: null, pending: false });
    },
    ...o.engineAtLoad,
  };
  const startCalls = { webgpu: 0, webgl: 0 };
  function started() {
    if (engine.pending) {
      throw new page.Error(`Backend '${engine.backendName}' has not yet been initialized. Make sure to await tf.ready() or await tf.setBackend() before calling other methods`);
    }
    if (!engine.backendInstance) throw new page.Error("no backend has started");
    return engine.backendInstance;
  }
  function startBackend(name) {
    if (name === "webgl") {
      const gl = {
        RENDERER: 0x1f01,
        getExtension: (extension) => (extension === "WEBGL_debug_renderer_info" ? { UNMASKED_RENDERER_WEBGL: 0x9246 } : null),
        getParameter: (parameter) => (parameter === 0x9246 ? "Mali-G78" : "WebKit WebGL"),
      };
      return { gpgpu: { gl } };
    }
    let lose;
    const device = {
      listeners: {},
      destroyed: false,
      lost: new Promise((resolve) => (lose = resolve)),
      addEventListener(type, listener) {
        (this.listeners[type] ||= []).push(listener);
      },
      fire(type, event) {
        for (const listener of this.listeners[type] || []) listener(event);
      },
      lose: (reason) => lose({ reason, message: `the device was lost (${reason})` }),
      destroy() {
        this.destroyed = true;
        note("destroy");
        device.lose("destroyed"); // as WebGPU does
      },
    };
    page.devices.push(device);
    return { adapterInfo: { vendor: "apple", architecture: "metal-3" }, device };
  }
  const tf = {
    version: { tfjs: "4.22.0" },
    getBackend: () => engine.backendName,
    setBackend(name) {
      const plan = o.backends[name] || "ok";
      const how = typeof plan === "function" ? plan(startCalls[name]++) : plan;
      note("setBackend", name);
      engine.backendName = name;
      if (engine.registry[name]) {
        engine.backendInstance = engine.registry[name];
        return Promise.resolve(true);
      }
      engine.backendInstance = null;
      if (how === "hangs") {
        engine.pending = true;
        return new Promise(() => {});
      }
      if (how === "throws") return Promise.reject(new page.Error(`no ${name} adapter`));
      if (how === "unavailable") return Promise.resolve(false);
      engine.registry[name] = startBackend(name);
      engine.backendInstance = engine.registry[name];
      return Promise.resolve(true);
    },
    backend: started,
    engine: () => engine,
    env: () => ({ getBool: (flag) => flag === "WEBGL_RENDER_FLOAT32_ENABLED" }),
    memory: () => ({ numTensors: 2, numBytes: 4096 }),
    tensor4d(values, shape) {
      started();
      page.inputs.push({ values: Array.from(values), shape: [...shape] });
      return { shape };
    },
  };
  const TrackNetJs = {
    build(tfArgument, tensors) {
      assert.equal(tfArgument, tf);
      const active = started(); // making the weights' tensors needs a backend
      const backend = engine.backendName;
      const variant = Object.keys(tensors)[0].split(".")[0];
      const build = { index: page.builds.length, backend, variant, tensors, passes: 0 };
      page.builds.push(build);
      note("build", `${backend}/${variant}`);
      if (o.buildFails(backend, variant)) throw new page.Error("shader compilation failed");
      page.lastBuild = build;
      return {
        forward() {
          const spec = specOf(build, build.passes);
          build.passes += 1;
          if (spec.hides) page.setHidden(true);
          const device = active.device;
          if ("gpuError" in spec) device.fire("uncapturederror", spec.gpuError === null ? {} : { error: { message: spec.gpuError } });
          for (let i = 1; i <= (spec.gpuErrors || 0); i++) device.fire("uncapturederror", { error: { message: `error ${i}` } });
          if (spec.deviceLost) device.lose(spec.deviceLost);
          if (spec.throws) throw new page.Error(spec.throws);
          if (spec.hideDuring) {
            setTimeoutFake(() => {
              page.setHidden(true);
              page.setHidden(false);
            }, spec.ms / 2);
          }
          const output = {
            disposed: false,
            data: () =>
              spec.hangs
                ? new Promise(() => {})
                : new Promise((resolve) => setTimeoutFake(() => resolve(heatmaps(variantNamed(variant), spec)), spec.ms)),
            dispose() {
              output.disposed = true;
            },
          };
          page.outputs.push(output);
          return output;
        },
        dispose() {},
      };
    },
  };

  // ---- The context
  class FakeDate extends Date {
    constructor(...args) {
      if (args.length) super(...args);
      else super(EPOCH + clock.now);
    }
    static now() {
      return EPOCH + clock.now;
    }
  }
  const sandbox = {
    window,
    document,
    navigator,
    screen: { width: 390, height: 844 },
    performance: { now: () => clock.now },
    fetch: fetchFake,
    setTimeout: setTimeoutFake,
    clearTimeout: clearTimeoutFake,
    CustomEvent,
    TrackNetJs,
    Date: FakeDate,
    Math: Object.assign(Object.create(Math), { random: () => 0.5 }),
    console,
  };
  if (o.tf) sandbox.tf = tf;
  vm.createContext(sandbox);
  // Errors the page sees must be its own realm's, as a browser's would be.
  page.Error = vm.runInContext("Error", sandbox);
  for (const { name, source } of SCRIPTS) vm.runInContext(source, sandbox, { filename: name });

  // Through descriptors, so that the getter stays a getter. The scripts'
  // top-level constants are the page's own objects: a case may change SUSTAIN.
  Object.defineProperties(page, Object.getOwnPropertyDescriptors({
    els,
    PackMath: vm.runInContext("PackMath", sandbox),
    state: vm.runInContext("state", sandbox),
    SUSTAIN: vm.runInContext("SUSTAIN", sandbox),
    get status() {
      return els.status.textContent;
    },
    // What the listener returns: guarded()'s promise for Run and the long run.
    click(id) {
      const listeners = els[id].listeners.click || [];
      assert.equal(listeners.length, 1, `${id} has one click listener`);
      return listeners[0]({});
    },
    // Lets the page run, firing timers in order (and so moving the clock),
    // until `until` (a promise, or a function returning true) is done.
    async drive(until) {
      let done = until;
      if (typeof until !== "function") {
        let settled = false;
        Promise.resolve(until).then(
          () => (settled = true),
          () => (settled = true),
        );
        done = () => settled;
      }
      for (let steps = 0; ; steps++) {
        for (let i = 0; i < 2; i++) await new Promise((resolve) => setImmediate(resolve));
        if (done()) return;
        assert.ok(steps < 20000, "the page never got there");
        assert.ok(fireNextTimer(), `the page is stuck, nothing pending; status: ${page.status}`);
      }
    },
    async press(id) {
      await page.drive(page.click(id));
      return page;
    },
    rows: () =>
      els.rows.children.map((tr) => {
        const [network, ...cells] = tr.children;
        return {
          network: network.ownText,
          detail: network.children.length ? network.children[0].textContent : null,
          cells: cells.map((td) => td.textContent),
          classes: cells.map((td) => td.className),
          spans: cells.map((td) => td.colSpan),
        };
      }),
    sustainRows: () => els["sustain-rows"].children.map((tr) => tr.children.map((td) => td.textContent)),
    options: () => els["sustain-target"].children.map((option) => [option.value, option.textContent]),
    records: (collection) => page.sets.filter((entry) => entry.collection === collection),
    logged: (what) => page.log.filter((entry) => entry.what === what),
    waiting: () => timers.length === 0, // only an outside event can move the page on
  }));
  return page;
}

function pick(record, keys) {
  return Object.fromEntries(keys.map((key) => [key, record[key]]));
}

function startsAndResets(page) {
  return page.log
    .filter((entry) => entry.what === "setBackend" || entry.what === "reset")
    .map((entry) => `${entry.what} ${entry.detail}`);
}

// Presses `id`, bringing the page back to the front whenever it is hidden and
// waiting for that. Resolves to the times at which it said it was paused.
async function pressThroughPauses(page, id) {
  let settled = false;
  page.click(id).then(() => (settled = true));
  const pauses = [];
  for (;;) {
    await page.drive(() => settled || (page.hidden && (page.status === PAUSED || page.waiting())));
    if (settled) return pauses;
    if (page.status === PAUSED) pauses.push(page.clock.now);
    page.setHidden(false);
  }
}

// After every model built, the backend is released (engine().reset()) before
// the next one is built and before the page is done; every WebGPU device
// started is destroyed.
function assertReleasedAfterEveryBuild(page) {
  let open = null;
  for (const entry of page.log) {
    if (entry.what === "build") {
      assert.equal(open, null, `${entry.detail} built while ${open} still held its backend`);
      open = entry.detail;
    } else if (entry.what === "reset") {
      open = null;
    }
  }
  assert.equal(open, null, `${open} never released its backend`);
  assert.deepEqual(page.devices.map((device) => device.destroyed), page.devices.map(() => true), "devices destroyed");
}

// No set() to a document starts while an earlier one to it is unanswered: a
// late answer could otherwise land after, and overwrite, the newer record.
function assertNoOverlapPerDocument(page) {
  page.sets.forEach((entry, index) => {
    const pending = page.sets
      .slice(0, index)
      .filter((earlier) => earlier.collection === entry.collection && earlier.id === entry.id)
      .filter((earlier) => earlier.settledAt === null || earlier.settledAt > entry.startedAt);
    assert.deepEqual(pending.map((earlier) => earlier.startedAt), [], `${entry.collection}/${entry.id} written over a pending write`);
  });
}

const tests = {
  // ---- 1. A working WebGPU

  async "a working WebGPU times every network in manifest order, saves each and never starts WebGL"() {
    const page = await makePage().press("run");
    const session = page.state.session;
    assert.deepEqual(page.rows(), [
      ["1/8 width", "WebGPU · 1.6 GMACs"],
      ["1/4 width", "WebGPU · 6.4 GMACs"],
      ["V2", "WebGPU · 101.4 GMACs"],
    ].map(([network, detail]) => ({
      network,
      detail,
      cells: ["10.0", "100.0", "matches PyTorch"],
      classes: ["number", "number good", "good"],
      spans: [1, 1, 1],
    })));
    const runs = page.records("runs");
    assert.deepEqual(runs.map((entry) => entry.id), ["w8", "w16", "v2"].map((name) => `${session}-1-webgpu-${name}`));
    runs.forEach((entry, index) => {
      const variant = page.manifest.variants[index];
      assert.deepEqual(pick(entry.record, ["session", "run", "backend", "variant", "baseChannels", "gmacs", "gpu"]), {
        session,
        run: 1,
        backend: "webgpu",
        variant: variant.name,
        baseChannels: variant.base_channels,
        gmacs: variant.macs / 1e9,
        gpu: "apple metal-3",
      });
      assert.deepEqual(pick(entry.record, ["firstMs", "runs", "median", "p95", "min", "max", "hiddenPasses"]), {
        firstMs: 10, runs: 40, median: 10, p95: 10, min: 10, max: 10, hiddenPasses: 0,
      });
      assert.ok(entry.record.maxError < 1e-6, `maxError ${entry.record.maxError}`);
      assert.deepEqual(entry.record.memory, { numTensors: 2, numBytes: 4096 });
      assert.ok(!("gpuErrors" in entry.record));
    });
    assert.deepEqual(page.logged("setBackend").map((entry) => entry.detail), ["webgpu", "webgpu", "webgpu"]);
    assert.deepEqual(page.builds.map((build) => `${build.backend}/${build.variant}`), ["webgpu/w8", "webgpu/w16", "webgpu/v2"]);
    assert.equal(page.status, "Done.");
    assert.equal(page.els.sustain.hidden, false);
    assert.equal(page.options().length, 3);
    assert.equal(page.els.device.textContent, "Graphics chip: apple metal-3. WebGPU is offered by this browser.");
    assert.equal(page.els.saved.textContent, SAVED);
    const [sessionRecord] = page.records("sessions");
    assert.equal(sessionRecord.id, `${session}-1`);
    assert.deepEqual(sessionRecord.record, {
      session,
      at: new Date(EPOCH).toISOString(),
      run: 1,
      userAgent: "TestPhone/1.0",
      screen: "390x844 at 3x",
      cores: 8,
      framed: false,
      tfjs: "4.22.0",
      webgpu: true,
      screenKeptOn: true,
    });
    // Each record is announced to the host as it is saved.
    assert.deepEqual(
      page.events.map((event) => [event.type, event.collection, event.id]),
      page.sets.map((entry) => ["speedtest:record", entry.collection, entry.id]),
    );
    // The network gets the pack's weights and the fixed input.
    page.builds.forEach((build, index) => {
      assert.deepEqual(Array.from(build.tensors[`${build.variant}.weight`].values), Array.from(weightValues(index)));
    });
    const { height, width, channels } = INPUT;
    for (const input of page.inputs) {
      assert.deepEqual(input.shape, [1, height, width, channels]);
      assert.deepEqual(input.values, Array.from(page.PackMath.fixedInput(height, width, channels)));
    }
  },

  // ---- Attempts: where the page died

  async "an attempt record is saved, and its write settled, before each network is built"() {
    const page = await makePage({ store: () => 700 }).press("run");
    const session = page.state.session;
    assert.deepEqual(
      page.log.filter((entry) => entry.what === "set" || entry.what === "build").map((entry) => `${entry.what} ${entry.detail}`),
      [
        "set sessions/1",
        ...["w8", "w16", "v2"].flatMap((name) => [
          `set attempts/1-webgpu-${name}`,
          `build webgpu/${name}`,
          `set runs/1-webgpu-${name}`,
        ]),
      ],
    );
    const attempts = page.records("attempts");
    attempts.forEach((entry, index) => {
      const variant = NETWORKS[index].name;
      assert.equal(entry.id, `${session}-1-webgpu-${variant}`);
      assert.deepEqual(entry.record, { session, at: entry.record.at, run: 1, backend: "webgpu", variant });
      const builtAt = page.logged("build")[index].at;
      assert.ok(entry.settledAt <= builtAt, `${variant} built at ${builtAt}, before its attempt was saved at ${entry.settledAt}`);
    });
  },

  async "a page that dies during a network leaves its attempt and no result"() {
    const page = makePage({ passes: ({ variant, n }) => ({ hangs: variant === "w16" && n === 0 }) });
    page.click("run");
    await page.drive(() => page.builds.length === 2 && page.builds[1].passes === 1);
    // The browser ends the page here: nothing more runs.
    assert.deepEqual(page.records("attempts").map((entry) => entry.id.split("-").pop()), ["w8", "w16"]);
    assert.ok(page.records("attempts").every((entry) => entry.settledAt !== null));
    assert.deepEqual(page.records("runs").map((entry) => entry.id.split("-").pop()), ["w8"]);
  },

  // ---- 2. WebGPU that does not start

  async "WebGPU not available, throwing or hanging: one All sizes row says why, then the networks run on WebGL"() {
    const ways = [
      ["unavailable", "WebGPU is not available in this browser"],
      ["throws", "WebGPU did not start: no webgpu adapter"],
      ["hangs", "WebGPU did not start: starting WebGPU: nothing after 30 s"],
    ];
    for (const [how, reason] of ways) {
      const page = await makePage({ backends: { webgpu: how } }).press("run");
      const session = page.state.session;
      const rows = page.rows();
      assert.deepEqual(rows[0], { network: "All sizes", detail: "WebGPU", cells: [reason], classes: ["bad"], spans: [3] }, how);
      assert.deepEqual(rows.slice(1).map((row) => [row.network, row.detail, row.cells[2]]), [
        ["1/8 width", "WebGL · 1.6 GMACs", "matches PyTorch"],
        ["1/4 width", "WebGL · 6.4 GMACs", "matches PyTorch"],
        ["V2", "WebGL · 101.4 GMACs", "matches PyTorch"],
      ]);
      const runs = page.records("runs");
      assert.deepEqual(runs.map((entry) => entry.id), [
        `${session}-1-webgpu-start`,
        `${session}-1-webgl-w8`,
        `${session}-1-webgl-w16`,
        `${session}-1-webgl-v2`,
      ]);
      assert.deepEqual(runs[0].record, { session, at: runs[0].record.at, run: 1, backend: "webgpu", error: reason });
      assert.deepEqual(pick(runs[1].record, ["gpu", "float32"]), { gpu: "Mali-G78", float32: true });
      assert.deepEqual(page.builds.map((build) => build.backend), ["webgl", "webgl", "webgl"]);
      // The failed start is cleared away before WebGL starts: a start left
      // pending makes TensorFlow.js refuse every call.
      assert.deepEqual(startsAndResets(page).slice(0, 3), ["setBackend webgpu", "reset webgpu", "setBackend webgl"], how);
      assert.equal(page.status, "Done.");
      assert.ok(page.els.device.textContent.startsWith("Graphics chip: Mali-G78."), page.els.device.textContent);
    }
  },

  async "a later network whose backend fails to start again shows that start's error"() {
    const ways = [
      ["unavailable", "WebGPU is not available in this browser"],
      ["hangs", `WebGPU did not start: starting WebGPU: nothing after ${START_TIMEOUT_MS / 1000} s`],
    ];
    for (const [how, reason] of ways) {
      const page = await makePage({ backends: { webgpu: (call) => (call === 1 ? how : "ok") } }).press("run");
      assert.deepEqual(page.rows().map((row) => row.cells[0]), ["10.0", reason, "not run: 1/4 width failed"], how);
      assert.equal(page.records("runs")[1].record.error, reason);
      assert.deepEqual(page.builds.map((build) => build.variant), ["w8"]);
      assert.equal(page.status, "Done.");
    }
  },

  // TensorFlow.js names a backend before it has started it, so a name alone
  // (here left from before the page ran) is not a backend to run on.
  async "a backend named but not started is started, not taken for running"() {
    const page = await makePage({ engineAtLoad: { backendName: "webgpu" } }).press("run");
    assert.deepEqual(page.logged("setBackend").map((entry) => entry.detail), ["webgpu", "webgpu", "webgpu"]);
    assert.deepEqual(page.rows().map((row) => row.cells[2]), ["matches PyTorch", "matches PyTorch", "matches PyTorch"]);
  },

  // ---- 3. How many passes are timed

  async "the first pass is left out of the timings, which stop at TIMING.maxRuns when passes are fast"() {
    const page = await makePage({ passes: ({ n }) => ({ ms: n === 0 ? 900 : 10 }) }).press("run");
    for (const [index, entry] of page.records("runs").entries()) {
      assert.deepEqual(pick(entry.record, ["firstMs", "runs", "max"]), { firstMs: 900, runs: TIMING.maxRuns, max: 10 });
      assert.equal(page.builds[index].passes, TIMING.maxRuns + 1);
    }
  },

  async "slow passes stop at exactly TIMING.minRuns"() {
    const page = await makePage({ passes: () => ({ ms: 7000 }) }).press("run");
    const [first] = page.records("runs");
    assert.equal(first.record.runs, TIMING.minRuns);
    assert.equal(page.builds[0].passes, TIMING.minRuns + 1);
  },

  async "medium passes stop once TIMING.budgetMs has passed"() {
    const ms = { w8: 500, w16: 700, v2: 10 };
    const page = await makePage({ passes: ({ variant }) => ({ ms: ms[variant] }) }).press("run");
    const runs = page.records("runs").map((entry) => entry.record.runs);
    // A pass starts while less than the budget has gone: at 0, 500, ...
    // 5500 ms (not at 6000); at 0, 700, ... 5600 ms.
    assert.deepEqual(runs, [12, 9, TIMING.maxRuns]);
  },

  // ---- 4. Disposal and releasing the backend

  async "every output is disposed, also when a pass hangs past RUN_TIMEOUT_MS"() {
    const page = await makePage({ passes: ({ variant, n }) => ({ hangs: variant === "w16" && n === 2 }) }).press("run");
    const rows = page.rows();
    assert.deepEqual(rows[1].cells, [`one pass: nothing after ${RUN_TIMEOUT_MS / 1000} s`]);
    assert.deepEqual(rows[2].cells, ["not run: 1/4 width failed"]);
    assert.ok(page.clock.now >= RUN_TIMEOUT_MS);
    assert.ok(page.outputs.length > 40);
    assert.deepEqual(
      page.outputs.map((output, index) => [index, output.disposed]).filter(([, disposed]) => !disposed),
      [],
      "outputs not disposed",
    );
  },

  async "the backend is released after every network, also after one that failed"() {
    const failing = await makePage({ passes: ({ variant, n }) => ({ throws: variant === "w16" && n === 1 ? "device lost" : null }) })
      .press("run");
    assert.deepEqual(failing.rows().map((row) => row.cells[0]), ["10.0", "device lost", "not run: 1/4 width failed"]);
    assert.equal(failing.devices.length, 2);
    assertReleasedAfterEveryBuild(failing);
    const unbuilt = await makePage({ buildFails: (backend, variant) => backend === "webgpu" && variant === "w8" }).press("run");
    assert.deepEqual(unbuilt.rows().map((row) => row.cells[0]), [
      "shader compilation failed",
      "not run: 1/8 width failed",
      "not run: 1/8 width failed",
      "10.0",
      "10.0",
      "10.0",
    ]);
    assert.equal(unbuilt.logged("reset").length, 4);
    assertReleasedAfterEveryBuild(unbuilt);
  },

  // ---- 5. When the wider networks are not run

  async "a network slower than SKIP_WIDER_MS stops the wider ones, which are not built"() {
    const page = await makePage({ passes: ({ variant }) => ({ ms: variant === "w8" ? SKIP_WIDER_MS + 1 : 10 }) }).press("run");
    const rows = page.rows();
    assert.deepEqual(rows[0].cells.slice(0, 2), ["1001", "1.0"]);
    for (const row of rows.slice(1)) {
      assert.deepEqual(pick(row, ["cells", "classes", "spans"]), {
        cells: ["not run: 1/8 width already took 1001 ms"],
        classes: ["muted"],
        spans: [3],
      });
    }
    assert.deepEqual(page.records("runs").slice(1).map((entry) => entry.record.skipped), [
      "not run: 1/8 width already took 1001 ms",
      "not run: 1/8 width already took 1001 ms",
    ]);
    assert.deepEqual(page.builds.map((build) => build.variant), ["w8"]);
    // At exactly the limit the next one still runs.
    const atLimit = await makePage({ passes: ({ variant }) => ({ ms: variant === "w8" ? SKIP_WIDER_MS : 10 }) }).press("run");
    assert.deepEqual(atLimit.builds.map((build) => build.variant), ["w8", "w16", "v2"]);
  },

  async "a network that throws stops the wider ones on that backend"() {
    const page = await makePage({
      passes: ({ backend, variant }) => ({ throws: backend === "webgpu" && variant === "w8" ? "out of memory" : null }),
    }).press("run");
    const rows = page.rows();
    assert.deepEqual(pick(rows[0], ["cells", "classes"]), { cells: ["out of memory"], classes: ["bad"] });
    assert.deepEqual(rows.slice(1, 3).map((row) => row.cells), [["not run: 1/8 width failed"], ["not run: 1/8 width failed"]]);
    assert.deepEqual(page.builds.map((build) => `${build.backend}/${build.variant}`), ["webgpu/w8", "webgl/w8", "webgl/w16", "webgl/v2"]);
    assert.equal(page.records("runs")[0].record.error, "out of memory");
  },

  async "a wrong output, or NaN, stops the wider ones, is not marked good and is not offered for the long run"() {
    for (const wrong of [{ error: CLOSE * 1.02 }, { nan: true }]) {
      const page = await makePage({ passes: ({ backend, variant }) => (backend === "webgpu" && variant === "w8" ? wrong : {}) })
        .press("run");
      const rows = page.rows();
      const shown = wrong.nan ? "NaN" : (CLOSE * 1.02).toFixed(2);
      assert.deepEqual(pick(rows[0], ["cells", "classes"]), {
        cells: ["10.0", "100.0", `wrong: off by up to ${shown}`],
        classes: ["number", "number", "bad"],
      });
      assert.deepEqual(rows.slice(1, 3).map((row) => row.cells), [
        ["not run: 1/8 width gave the wrong output"],
        ["not run: 1/8 width gave the wrong output"],
      ]);
      // WebGPU gave no right output, so WebGL runs, and only it is offered.
      assert.deepEqual(page.options().map(([, text]) => text.split(" on ")[1]), ["WebGL (10.0 ms)", "WebGL (10.0 ms)", "WebGL (10.0 ms)"]);
      const record = page.records("runs")[0].record;
      if (wrong.nan) {
        // NaN is not JSON: it is saved as null.
        assert.equal(record.maxError, null);
        assert.equal(record.meanError, null);
      } else {
        assert.ok(Math.abs(record.maxError - CLOSE * 1.02) < 1e-6, `maxError ${record.maxError}`);
      }
    }
  },

  // ---- 6. The output cell

  async "the output cell says matches, close or wrong at either side of MATCHES and CLOSE"() {
    const errors = { w8: MATCHES * 0.99, w16: MATCHES * 1.01, v2: 0.0499 };
    const page = await makePage({ passes: ({ variant }) => ({ error: errors[variant] }) }).press("run");
    // The fake heatmaps are off by what they say, as PackMath measures it.
    const { height, width } = INPUT;
    page.manifest.variants.forEach((variant) => {
      const max = page.PackMath.referenceError(
        heatmaps(variant, { error: errors[variant.name] }), height, width, 3, STRIDE, variant.reference,
      ).max;
      assert.ok(Math.abs(max - errors[variant.name]) < 1e-7, `${variant.name}: ${max}`);
    });
    assert.deepEqual(page.rows().map((row) => [row.cells[2], row.classes[2], row.classes[1]]), [
      ["matches PyTorch", "good", "number good"],
      ["close: off by up to 0.002", "warn", "number good"],
      ["close: off by up to 0.050", "warn", "number good"],
    ]);
    const wrong = await makePage({ passes: ({ variant }) => ({ error: variant === "w8" ? 0.0501 : 0 }) }).press("run");
    assert.deepEqual([wrong.rows()[0].cells[2], wrong.rows()[0].classes[2]], ["wrong: off by up to 0.05", "bad"]);
  },

  // A chip that ran out of memory part of the way can skip work: fast and wrong.
  async "a last timed pass that is wrong, or NaN, makes the row wrong though the first was right"() {
    for (const wrong of [{ error: 0.1 }, { nan: true }]) {
      const page = await makePage({
        passes: ({ backend, variant, n }) => (backend === "webgpu" && variant === "w8" && n === TIMING.maxRuns ? wrong : {}),
      }).press("run");
      assert.equal(page.builds[0].passes, TIMING.maxRuns + 1);
      assert.equal(page.rows()[0].cells[2], wrong.nan ? "wrong: off by up to NaN" : "wrong: off by up to 0.10");
      const record = page.records("runs")[0].record;
      if (wrong.nan) assert.equal(record.maxError, null);
      else assert.ok(Math.abs(record.maxError - 0.1) < 1e-6, `maxError ${record.maxError}`);
      assert.deepEqual(page.rows()[1].cells, ["not run: 1/8 width gave the wrong output"]);
    }
  },

  // ---- 7. Hidden passes

  async "passes during which the page was hidden are left out of the timings and counted"() {
    const page = await makePage({
      passes: ({ variant, n }) =>
        variant !== "w8" ? {} : n === 2 ? { ms: 999, hiddenAtStart: true } : n === 4 ? { ms: 998, hideDuring: true } : {},
    }).press("run");
    const [first] = page.records("runs");
    assert.deepEqual(pick(first.record, ["hiddenPasses", "runs", "max"]), { hiddenPasses: 2, runs: TIMING.maxRuns, max: 10 });
    assert.equal(page.builds[0].passes, 1 + TIMING.maxRuns + 2);
    assert.equal(page.state.hides, 1);
  },

  // Each hidden pass here is the page going to the back and returning during it.
  async "more than MAX_HIDDEN_PASSES hidden passes fail an attempt, and on both attempts the network, asking to keep the page in front"() {
    const hiddenUpTo = (last, builds) => ({ variant, n, build }) =>
      ({ ms: 20, hideDuring: variant === "w8" && builds.includes(build) && n >= 1 && n <= last });
    const enough = await makePage({ passes: hiddenUpTo(MAX_HIDDEN_PASSES, [0]) }).press("run");
    assert.equal(enough.records("runs")[0].record.hiddenPasses, MAX_HIDDEN_PASSES);
    assert.equal(enough.rows()[0].cells[0], "20.0");
    assert.equal(enough.builds.length, 3);
    // One attempt with too many: the page was hidden during it, so it runs again.
    const once = await makePage({ passes: hiddenUpTo(MAX_HIDDEN_PASSES + 1, [0]) }).press("run");
    assert.ok(once.statuses.some((status) => status.text === PAUSED));
    assert.deepEqual(once.builds.map((build) => build.variant), ["w8", "w8", "w16", "v2"]);
    assert.deepEqual(pick(once.records("runs")[0].record, ["error", "hiddenPasses"]), { error: undefined, hiddenPasses: 0 });
    const twice = await makePage({ passes: hiddenUpTo(MAX_HIDDEN_PASSES + 1, [0, 1]) }).press("run");
    assert.deepEqual(twice.rows()[0].cells, [HIDDEN_MESSAGE]);
    assert.deepEqual(pick(twice.records("runs")[0].record, ["error", "interruption"]), {
      error: HIDDEN_MESSAGE,
      interruption: "hidden",
    });
    assert.equal(twice.rows()[1].cells[0], "20.0", "the wider networks still run");
  },

  // A failure while the page was out of sight says nothing about the device.
  async "a network that fails while the page is hidden pauses, and is run again once the page is back"() {
    const page = makePage({ passes: ({ build, n }) => (build === 0 && n === 2 ? { hides: true, hangs: true } : {}) });
    const pauses = await pressThroughPauses(page, "run");
    assert.equal(pauses.length, 1);
    assert.ok(pauses[0] >= RUN_TIMEOUT_MS);
    const statuses = page.statuses.map((status) => status.text);
    const paused = statuses.indexOf(PAUSED);
    assert.equal(statuses[paused + 1], "WebGPU: timing 1/8 width, 1.6 GMACs again");
    assert.deepEqual(page.builds.map((build) => build.variant), ["w8", "w8", "w16", "v2"]);
    assert.ok(page.logged("build")[1].at >= pauses[0], "run again only once the page is back");
    const [w8] = page.records("runs");
    assert.deepEqual(pick(w8.record, ["error", "interruption", "runs", "median"]), {
      error: undefined, interruption: undefined, runs: TIMING.maxRuns, median: 10,
    });
    assert.deepEqual(page.rows().map((row) => row.cells[2]), ["matches PyTorch", "matches PyTorch", "matches PyTorch"]);
    assert.equal(page.records("attempts").length, 3);
    assertReleasedAfterEveryBuild(page);
  },

  async "a network that fails while hidden on both tries is given up as interrupted; the wider ones run, WebGL does not"() {
    const page = makePage({
      passes: ({ variant, n }) =>
        variant === "w8" && n === 1 ? { hides: true, throws: "context lost" } : variant === "w16" ? { throws: "out of memory" } : {},
    });
    const pauses = await pressThroughPauses(page, "run");
    assert.equal(pauses.length, 1);
    assert.deepEqual(page.rows().map((row) => row.cells[0]), [HIDDEN_MESSAGE, "out of memory", "not run: 1/4 width failed"]);
    assert.deepEqual(pick(page.records("runs")[0].record, ["error", "interruption"]), {
      error: HIDDEN_MESSAGE,
      interruption: "hidden",
    });
    assert.equal(page.records("runs")[1].record.interruption, undefined);
    // No row is usable, but the one interruption says nothing against WebGPU.
    assert.deepEqual(page.builds.map((build) => `${build.backend}/${build.variant}`), ["webgpu/w8", "webgpu/w8", "webgpu/w16"]);
    assert.ok(!page.logged("setBackend").some((entry) => entry.detail === "webgl"));
    assert.equal(page.status, "Done.");
  },

  // ---- 8. Saving

  async "records are written one at a time, each after the last has settled"() {
    const page = await makePage({ store: () => 700 }).press("run");
    assert.equal(page.sets.length, 7); // the session, and an attempt and a result per network
    assert.equal(page.maxInFlight, 1);
    for (let i = 1; i < page.sets.length; i++) {
      assert.ok(page.sets[i].startedAt >= page.sets[i - 1].settledAt, `set ${i} started before set ${i - 1} settled`);
    }
    assert.equal(page.status, "Done.");
  },

  async "a write the store refuses once is tried again after SAVE_RETRY_MS and counts as saved"() {
    const refusedOnce = ({ collection, id, tries }) => (collection === "runs" && id.endsWith("w8") && tries === 0 ? "rejects" : "ok");
    const page = await makePage({ store: refusedOnce }).press("run");
    const w8 = page.sets.filter((entry) => entry.collection === "runs" && entry.id.endsWith("w8"));
    assert.equal(w8.length, 2);
    assert.equal(w8[1].startedAt - w8[0].startedAt, SAVE_RETRY_MS);
    assert.deepEqual(w8[1].record, w8[0].record);
    assert.equal(page.state.saved, 7);
    assert.equal(page.els.saved.textContent, SAVED);
    assertNoOverlapPerDocument(page);
  },

  async "a write refused twice says the results could not be saved, and later records are still tried"() {
    const refused = ({ collection, id }) => (collection === "runs" && id.endsWith("w8") ? "rejects" : "ok");
    const page = await makePage({ store: refused }).press("run");
    assert.deepEqual(page.logged("set").map((entry) => entry.detail), [
      "sessions/1",
      "attempts/1-webgpu-w8",
      "runs/1-webgpu-w8",
      "runs/1-webgpu-w8",
      "attempts/1-webgpu-w16",
      "runs/1-webgpu-w16",
      "attempts/1-webgpu-v2",
      "runs/1-webgpu-v2",
    ]);
    assert.equal(page.rows().length, 3);
    assert.equal(page.status, "Done.");
    assert.equal(page.els.saved.textContent, NOT_SAVED);
    assert.equal(page.state.saved, 6);
  },

  async "without a store the page still runs and says the results could not be saved"() {
    for (const claude of ["absent", "use throws", "use null", "use rejects"]) {
      const page = await makePage({ claude }).press("run");
      assert.equal(page.status, "Done.", claude);
      assert.equal(page.rows().length, 3, claude);
      assert.equal(page.sets.length, 0, claude);
      assert.equal(page.els.sustain.hidden, false, claude);
      assert.equal(page.els.saved.textContent, NOT_SAVED, claude);
    }
  },

  // A write that timed out may still land, so it is not tried again.
  async "a write the store never answers fails after SAVE_TIMEOUT_MS, is not retried, and the records behind it are written"() {
    const hung = ({ collection, id }) => (collection === "runs" && id.endsWith("w16") ? "never" : "ok");
    const page = await makePage({ store: hung }).press("run");
    const rowsAt = page.logged("row").map((entry) => entry.at);
    const buildsAt = page.logged("build").map((entry) => entry.at);
    const doneAt = page.statuses.find((status) => status.text === "Done.").at;
    assert.equal(rowsAt.length, 3);
    // From each row to what follows it: the next network's build, or Done.
    // Only the row whose write hangs waits, and for the timeout exactly.
    const waits = [buildsAt[1] - rowsAt[0], buildsAt[2] - rowsAt[1], doneAt - rowsAt[2]];
    assert.deepEqual(waits, [0, SAVE_TIMEOUT_MS, 0]);
    assert.deepEqual(page.logged("set").map((entry) => entry.detail).slice(-3), [
      "runs/1-webgpu-w16",
      "attempts/1-webgpu-v2",
      "runs/1-webgpu-v2",
    ]);
    assert.deepEqual(page.sets.filter((entry) => entry.settledAt === null).map((entry) => entry.id.endsWith("w16")), [true]);
    assert.equal(page.state.saved, 6);
    assert.equal(page.els.saved.textContent, NOT_SAVED);
    assertNoOverlapPerDocument(page);
  },

  // The timeout stops the page waiting, not the store's write, which may still
  // land later. Were the session record written under one id on every Run, a
  // late first write could land after the second Run's and overwrite it.
  async "after a session write times out, a second Run writes its session record under its own id"() {
    const page = await makePage({
      store: ({ collection, id }) => (collection === "sessions" && id.endsWith("-1") ? "never" : "ok"),
    }).press("run");
    await page.press("run");
    const sessions = page.records("sessions");
    const session = page.state.session;
    assert.deepEqual(sessions.map((entry) => entry.id), [`${session}-1`, `${session}-2`]);
    assert.deepEqual(sessions.map((entry) => entry.record.run), [1, 2]);
    assert.equal(sessions[0].settledAt, null);
    assertNoOverlapPerDocument(page);
  },

  // ---- 9. Running again

  async "a second Run saves under run 2 and does not write the first run's records again"() {
    const page = await makePage().press("run");
    await page.press("run");
    const session = page.state.session;
    const ids = page.records("runs").map((entry) => entry.id);
    assert.deepEqual(ids, [1, 2].flatMap((run) => ["w8", "w16", "v2"].map((name) => `${session}-${run}-webgpu-${name}`)));
    assert.deepEqual(page.records("runs").slice(3).map((entry) => entry.record.run), [2, 2, 2]);
    assert.equal(page.rows().length, 3, "the table shows the second run only");
  },

  async "pressing Run while a run is in progress does nothing"() {
    const page = makePage();
    const first = page.click("run");
    await page.drive(() => page.builds.length === 2);
    assert.deepEqual([page.els.run.disabled, page.els["sustain-run"].disabled], [true, true]);
    const second = page.click("run");
    await page.drive(second);
    await page.drive(first);
    assert.equal(page.state.run, 1);
    assert.equal(page.builds.length, 3);
    assert.equal(page.records("sessions").length, 1);
    assert.equal(page.records("runs").length, 3);
    assert.deepEqual([page.els.run.disabled, page.els["sustain-run"].disabled], [false, false]);
  },

  async "a failed run says Stopped, saves a failure record and enables the buttons again"() {
    const page = await makePage({ manifestStatus: 404 }).press("run");
    assert.equal(page.status, "Stopped: manifest.json: HTTP 404");
    const failures = page.records("failures");
    assert.equal(failures.length, 1);
    assert.ok(failures[0].id.startsWith(`${page.state.session}-`), failures[0].id);
    assert.equal(failures[0].record.error, "manifest.json: HTTP 404");
    assert.deepEqual([page.els.run.disabled, page.els["sustain-run"].disabled], [false, false]);
    assert.equal(page.els.sustain.hidden, true);
  },

  // ---- 10. Downloading the weights

  // A bad download says nothing against the backend: the wider networks still
  // run, and WebGL is not tried for it.
  async "weights of the wrong length fail that network as a download, naming both byte counts"() {
    const long = await makePage({
      file: (name, buffer) => (name === "w16-1.bin" ? new Uint8Array(buffer.byteLength + 4).buffer : buffer),
    }).press("run");
    assert.deepEqual(long.rows()[1].cells, ["the weights for 1/4 width are 44 bytes, not 40"]);
    assert.equal(long.records("runs")[1].record.interruption, "download");
    assert.equal(long.rows()[2].cells[2], "matches PyTorch");
    const short = await makePage({ file: (name, buffer) => (name === "w8-1.bin" ? buffer.slice(4) : buffer) }).press("run");
    assert.deepEqual(short.rows()[0].cells, ["the weights for 1/8 width are 20 bytes, not 24"]);
  },

  async "weights that cannot be downloaded, after one more try, fail that network only, and WebGL is not tried"() {
    const page = await makePage({ fetches: (url) => (url === "w8-0.bin" ? 503 : "ok") }).press("run");
    assert.equal(page.fetches["w8-0.bin"], 2);
    assert.deepEqual(page.rows().map((row) => row.cells[0]), ["w8-0.bin: HTTP 503", "10.0", "10.0"]);
    assert.deepEqual(pick(page.records("runs")[0].record, ["error", "interruption"]), {
      error: "w8-0.bin: HTTP 503",
      interruption: "download",
    });
    assert.deepEqual(page.builds.map((build) => `${build.backend}/${build.variant}`), ["webgpu/w16", "webgpu/v2"]);
    assert.ok(!page.logged("setBackend").some((entry) => entry.detail === "webgl"));
    assertReleasedAfterEveryBuild(page);
  },

  async "a file that fails once is fetched again and the network runs"() {
    for (const first of [503, "never"]) {
      const page = await makePage({ fetches: (url, attempt) => (url === "w16-1.bin" && attempt === 0 ? first : "ok") }).press("run");
      assert.equal(page.fetches["w16-1.bin"], 2, first);
      assert.deepEqual(page.rows().map((row) => row.cells[2]), ["matches PyTorch", "matches PyTorch", "matches PyTorch"], first);
      if (first === "never") assert.ok(page.clock.now >= DOWNLOAD_TIMEOUT_MS);
    }
  },

  async "a file that never answers fails after two timeouts"() {
    const page = await makePage({ fetches: (url) => (url === "w8-1.bin" ? "never" : "ok") }).press("run");
    assert.equal(page.fetches["w8-1.bin"], 2);
    const message = `w8-1.bin: nothing after ${DOWNLOAD_TIMEOUT_MS / 1000} s`;
    assert.deepEqual(page.rows()[0].cells, [message]);
    assert.equal(page.records("runs")[0].record.interruption, "download");
    const fetchesAt = page.logged("fetch").filter((entry) => entry.detail === "w8-1.bin").map((entry) => entry.at);
    assert.equal(fetchesAt[1] - fetchesAt[0], DOWNLOAD_TIMEOUT_MS);
    assert.equal(page.builds.length, 2);
  },

  async "the manifest is fetched again once, then the run stops"() {
    const again = await makePage({ fetches: (url, attempt) => (url === "manifest.json" && attempt === 0 ? 500 : "ok") }).press("run");
    assert.equal(again.fetches["manifest.json"], 2);
    assert.equal(again.status, "Done.");
    const never = await makePage({ manifestStatus: 404 }).press("run");
    assert.equal(never.fetches["manifest.json"], 2);
    assert.equal(never.status, "Stopped: manifest.json: HTTP 404");
  },

  // The weights are loaded before withModel, whose finally releases the
  // backend, so a run in which no network gets that far has to release the
  // backend it started some other way.
  async "when every network's weights fail, the backend started for them is still released"() {
    const page = await makePage({ fetches: (url) => (url.endsWith(".bin") ? 503 : "ok") }).press("run");
    assert.equal(page.status, "Done.");
    assert.equal(page.builds.length, 0);
    assert.deepEqual(page.logged("setBackend").map((entry) => entry.detail), ["webgpu"]);
    assert.equal(page.logged("reset").length, 1);
    assert.deepEqual(page.devices.map((device) => device.destroyed), [true]);
  },

  async "each weight file is fetched once across two runs"() {
    const page = await makePage().press("run");
    await page.press("run");
    const expected = { "manifest.json": 1 };
    for (const network of NETWORKS) {
      expected[`${network.name}-0.bin`] = 1;
      expected[`${network.name}-1.bin`] = 1;
    }
    assert.deepEqual(page.fetches, expected);
    assert.equal(page.builds.length, 6);
  },

  // ---- 11. The three-minute run

  async "the long run starts on the largest network within 33.3 ms, else on the fastest"() {
    const within = await makePage({ passes: ({ variant }) => ({ ms: { w8: 10, w16: 30, v2: 40 }[variant] }) }).press("run");
    assert.deepEqual(within.options(), [
      ["0", "1/8 width, 1.6 GMACs on WebGPU (10.0 ms)"],
      ["1", "1/4 width, 6.4 GMACs on WebGPU (30.0 ms)"],
      ["2", "V2, 101.4 GMACs on WebGPU (40.0 ms)"],
    ]);
    assert.equal(within.els["sustain-target"].value, "1");
    const over = await makePage({ passes: ({ variant }) => ({ ms: { w8: 60, w16: 70, v2: 50 }[variant] }) }).press("run");
    assert.equal(over.els["sustain-target"].value, "2");
  },

  async "the long run times passes in buckets by elapsed time and saves them"() {
    const page = await makePage({
      passes: ({ build, n }) => (build < 3 ? {} : { ms: n === 0 ? 50 : n <= 4 ? 250 : n <= 6 ? 500 : 1000 }),
    }).press("run");
    page.SUSTAIN.seconds = 3;
    page.SUSTAIN.bucketSeconds = 1;
    assert.equal(page.els["sustain-target"].value, "2");
    await page.press("sustain-run");
    assert.equal(page.builds[3].variant, "v2");
    // After the first pass: 4 passes from 0 s, 2 from 1 s, 1 from 2 s, then 3 s is reached.
    assert.deepEqual(page.sustainRows(), [
      ["0–1 s", "250", "4"],
      ["1–2 s", "500", "2"],
      ["2–3 s", "1000", "1"],
    ]);
    const [entry] = page.records("sustained");
    assert.equal(entry.id, `${page.state.session}-1-webgpu-v2-1`);
    assert.deepEqual(entry.record, {
      session: page.state.session,
      at: entry.record.at,
      run: 1,
      backend: "webgpu",
      variant: "v2",
      stopped: false,
      screenKeptOn: true,
      hiddenPasses: 0,
      gpuErrors: [],
      gpuErrorCount: 0,
      error: null,
      buckets: [
        { fromSecond: 0, runs: 4, median: 250, p95: 250, min: 250, max: 250 },
        { fromSecond: 1, runs: 2, median: 500, p95: 500, min: 500, max: 500 },
        { fromSecond: 2, runs: 1, median: 1000, p95: 1000, min: 1000, max: 1000 },
      ],
    });
    assert.equal(page.status, "Done: 250 ms per frame at the start, 1000 ms at the end.");
    assert.equal(page.els["sustain-stop"].hidden, true);
    assertReleasedAfterEveryBuild(page);
    assert.ok(page.outputs.every((output) => output.disposed));
  },

  async "Stop ends the long run early and its record says so"() {
    const page = await makePage({ passes: ({ build }) => ({ ms: build < 3 ? 10 : 100 }) }).press("run");
    page.SUSTAIN.seconds = 3;
    page.SUSTAIN.bucketSeconds = 1;
    const done = page.click("sustain-run");
    await page.drive(() => page.builds.length === 4 && page.builds[3].passes === 5);
    assert.equal(page.els["sustain-stop"].hidden, false);
    page.click("sustain-stop");
    await page.drive(done);
    const [entry] = page.records("sustained");
    assert.equal(entry.record.stopped, true);
    assert.deepEqual(entry.record.buckets.map((bucket) => bucket.runs), [4]);
    assert.equal(page.status, "Done.");
    assert.equal(page.els["sustain-stop"].hidden, true);
  },

  async "hidden passes in the long run are dropped and counted, and a second long run does not overwrite the first"() {
    const page = await makePage({
      passes: ({ build, n }) =>
        build < 3 ? {} : { ms: 100, hiddenAtStart: n === 2, hideDuring: n === 3 },
    }).press("run");
    page.SUSTAIN.seconds = 1;
    page.SUSTAIN.bucketSeconds = 1;
    await page.press("sustain-run");
    const [first] = page.records("sustained");
    assert.equal(first.record.hiddenPasses, 2);
    assert.deepEqual(first.record.buckets.map((bucket) => bucket.runs), [8]);
    assert.equal(
      page.status,
      "Done. 2 passes were left out because the page was hidden: the device cooled meanwhile.",
    );
    await page.press("sustain-run");
    assert.deepEqual(page.records("sustained").map((entry) => entry.id), [
      `${page.state.session}-1-webgpu-v2-1`,
      `${page.state.session}-1-webgpu-v2-2`,
    ]);
  },

  async "a failure during the long run saves its record with the error and says Stopped"() {
    const page = await makePage({
      passes: ({ build, n }) => (build < 3 ? {} : { ms: 100, throws: n === 4 ? "device lost" : null }),
    }).press("run");
    page.SUSTAIN.seconds = 3;
    page.SUSTAIN.bucketSeconds = 1;
    await page.press("sustain-run");
    const [entry] = page.records("sustained");
    assert.equal(entry.record.error, "device lost");
    assert.deepEqual(entry.record.buckets.map((bucket) => bucket.runs), [3]);
    assert.equal(page.status, "Stopped: device lost");
    assert.equal(page.records("failures")[0].record.error, "device lost");
    assert.deepEqual([page.els.run.disabled, page.els["sustain-run"].disabled], [false, false]);
    assert.equal(page.els["sustain-stop"].hidden, true);
    assertReleasedAfterEveryBuild(page);
  },

  // ---- 12. Keeping the screen on

  async "a refused or missing wake lock: the device line says the screen may lock and the session record says so"() {
    for (const wakeLock of ["refused", "absent"]) {
      const page = await makePage({ wakeLock }).press("run");
      assert.ok(
        page.els.device.textContent.endsWith(
          "The browser would not keep the screen on: touch it now and then so it does not lock.",
        ),
        page.els.device.textContent,
      );
      assert.equal(page.records("sessions")[0].record.screenKeptOn, false, wakeLock);
      assert.equal(page.status, "Done.", wakeLock);
    }
  },

  async "a granted wake lock is released when each run ends"() {
    const page = makePage();
    const run = page.click("run");
    await page.drive(() => page.builds.length === 1);
    assert.deepEqual(page.locks.map((lock) => lock.released), [false]);
    await page.drive(run);
    assert.deepEqual(page.locks.map((lock) => lock.released), [true]);
    page.SUSTAIN.seconds = 1;
    await page.press("sustain-run");
    assert.deepEqual(page.locks.map((lock) => lock.released), [true, true]);
    assert.ok(!page.els.device.textContent.includes("keep the screen on"));
  },

  // Hiding the page drops the lock, so it is asked for again on the way back.
  async "the wake lock is asked for again when the page comes back during a test, not when idle"() {
    const page = makePage();
    const run = page.click("run");
    await page.drive(() => page.builds.length === 1);
    page.setHidden(true);
    page.setHidden(false);
    await page.drive(run);
    assert.equal(page.locks.length, 2);
    assert.equal(page.locks[1].released, true, "the last lock is released at the end");
    page.setHidden(true);
    page.setHidden(false);
    await page.drive(() => true);
    assert.equal(page.locks.length, 2);
    assert.equal(page.state.lock, null);
  },

  // ---- 13. No TensorFlow.js

  async "without TensorFlow.js the page stops and says so"() {
    const page = await makePage({ tf: false }).press("run");
    assert.equal(page.status, "Stopped: TensorFlow.js did not load");
    assert.equal(page.records("failures")[0].record.error, "TensorFlow.js did not load");
    assert.deepEqual([page.els.run.disabled, page.els["sustain-run"].disabled], [false, false]);
  },

  // ---- 14. Errors the graphics chip reports on its own

  async "graphics errors during a network: the first ones kept with the count, the row unusable, the wider ones not run"() {
    const page = await makePage({ passes: ({ variant, n }) => (variant === "w16" && n === 1 ? { gpuErrors: 25 } : {}) }).press("run");
    const records = page.records("runs").map((entry) => entry.record);
    assert.deepEqual(pick(records[1], ["gpuErrors", "gpuErrorCount"]), {
      gpuErrors: Array.from({ length: MAX_GPU_ERRORS_KEPT }, (_, i) => `error ${i + 1}`),
      gpuErrorCount: 25,
    });
    assert.deepEqual([records[0].gpuErrorCount, records[2].gpuErrorCount], [undefined, undefined]);
    assert.deepEqual(pick(page.rows()[1], ["cells", "classes"]), {
      cells: ["10.0", "100.0", "graphics errors (25): error 1"],
      classes: ["number", "number", "bad"],
    });
    assert.deepEqual(page.rows()[2].cells, ["not run: 1/4 width had graphics errors"]);
    assert.deepEqual(page.options().map(([, text]) => text.split(",")[0]), ["1/8 width"]);
    assert.ok(!page.logged("setBackend").some((entry) => entry.detail === "webgl"));
  },

  async "a lost device is noted, unless it was destroyed, and an error with no message is noted as unknown"() {
    const lost = await makePage({ passes: ({ variant, n }) => (variant === "w16" && n === 1 ? { deviceLost: "unknown" } : {}) })
      .press("run");
    assert.deepEqual(pick(lost.records("runs")[1].record, ["gpuErrors", "gpuErrorCount"]), {
      gpuErrors: ["device lost: the device was lost (unknown)"],
      gpuErrorCount: 1,
    });
    const destroyed = await makePage({
      passes: ({ variant, n }) => (variant !== "w16" ? {} : n === 1 ? { deviceLost: "destroyed" } : n === 2 ? { gpuError: null } : {}),
    }).press("run");
    assert.deepEqual(pick(destroyed.records("runs")[1].record, ["gpuErrors", "gpuErrorCount"]), {
      gpuErrors: ["unknown error"],
      gpuErrorCount: 1,
    });
  },

  // ---- Every case

  "every document id any case saved under is one the store takes"() {
    assert.ok(savedIds.length > 100, `${savedIds.length} ids`);
    assert.deepEqual(savedIds.filter((id) => !DOC_ID.test(id)), []);
  },
};

(async () => {
  const passed = [];
  const failed = [];
  for (const [name, run] of Object.entries(tests)) {
    try {
      await run();
      passed.push(name);
    } catch (error) {
      failed.push({ name, message: String(error && error.stack ? error.stack : error) });
    }
  }
  if (unhandled.length) failed.push({ name: "no promise rejection goes unhandled", message: unhandled.join("\n\n") });
  console.log(JSON.stringify({ passed, failed }));
})();
