// Tests of the speed-test page's pure functions (speedtest/static/pack_math.js)
// and of its network (model.js), whose numbers are checked against PyTorch's
// off the device, with a stand-in for TensorFlow.js that computes. Run by
// tests/test_speedtest.py:
//   node tests/js/speedtest_test.js speedtest/static <fixture.json> <pack dir>
// The fixture holds values computed by Python; the pack is a small one written
// by speedtest.pack. Prints {"passed": [names], "failed": [{name, message}]}.
"use strict";
const fs = require("fs");
const path = require("path");
const assert = require("assert/strict");

const [STATIC, FIXTURE, PACK] = process.argv.slice(2);
const PackMath = require(path.resolve(STATIC, "pack_math.js"));
const TrackNetJs = require(path.resolve(STATIC, "model.js"));
const fixture = JSON.parse(fs.readFileSync(FIXTURE, "utf8"));
const manifest = JSON.parse(fs.readFileSync(path.join(PACK, "manifest.json"), "utf8"));

function readChunk(file) {
  const bytes = fs.readFileSync(path.join(PACK, file));
  return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
}

function loadTensors(variant) {
  return PackMath.splitTensors(PackMath.joinChunks(variant.files.map(readChunk)), variant.tensors);
}

const size = (shape) => shape.reduce((product, side) => product * side, 1);

function stridesOf(shape) {
  const strides = new Array(shape.length).fill(1);
  for (let axis = shape.length - 2; axis >= 0; axis--) strides[axis] = strides[axis + 1] * shape[axis + 1];
  return strides;
}

// For every flat index of `shape`, the flat index in `target` of the element
// it maps to, where `source(coords, axis)` gives the coordinate along `axis`.
function indexMap(shape, target, source) {
  const map = new Int32Array(size(shape));
  const strides = stridesOf(target);
  const coords = new Array(shape.length).fill(0);
  for (let i = 0; i < map.length; i++) {
    let at = 0;
    for (let axis = 0; axis < shape.length; axis++) at += source(coords, axis) * strides[axis];
    map[i] = at;
    for (let axis = shape.length - 1; axis >= 0; axis--) {
      if (++coords[axis] < shape[axis]) break;
      coords[axis] = 0;
    }
  }
  return map;
}

// A stand-in for TensorFlow.js that computes, in float64, with the library's
// semantics for exactly the calls model.js makes, images being (batch, row,
// column, channel). It refuses what the real library would refuse (a missing
// or disposed tensor, a kernel that does not fit its input, sizes that do not
// line up), records which tensors each call read, and counts live tensors and
// float values as the library's memory() would: a reshape shares its input's
// values, and tidy() frees what its function made, except what it returns.
function numericTf() {
  const owners = new Map(); // values -> live tensors on them
  const scopes = [];
  const used = new Set();
  const live = new Set();
  const count = { values: 0, peak: 0 };

  function make(values, shape) {
    assert.equal(values.length, size(shape), `${values.length} values for shape [${shape}]`);
    const made = { shape: [...shape], values, disposed: false };
    const sharing = owners.get(values) || 0;
    owners.set(values, sharing + 1);
    if (!sharing) {
      count.values += values.length;
      count.peak = Math.max(count.peak, count.values);
    }
    live.add(made);
    if (scopes.length) scopes[scopes.length - 1].push(made);
    return made;
  }
  function disposeOne(tensor) {
    if (tensor.disposed) return;
    tensor.disposed = true;
    live.delete(tensor);
    const sharing = owners.get(tensor.values) - 1;
    owners.set(tensor.values, sharing);
    if (!sharing) {
      owners.delete(tensor.values);
      count.values -= tensor.values.length;
    }
  }
  const isTensor = (value) => Boolean(value && value.values instanceof Float64Array && Array.isArray(value.shape));
  function tensorsIn(container, found = []) {
    if (isTensor(container)) found.push(container);
    else if (container && typeof container === "object") {
      for (const part of Object.values(container)) tensorsIn(part, found);
    }
    return found;
  }
  function needs(value, what) {
    assert.ok(isTensor(value), `${what} is not a tensor`);
    assert.ok(!value.disposed, `${what} was disposed`);
    used.add(value);
    return value;
  }
  function elementwise(x, f) {
    const out = new Float64Array(needs(x, "input").values.length);
    for (let i = 0; i < out.length; i++) out[i] = f(x.values[i]);
    return make(out, x.shape);
  }
  // A rank-1 tensor of one value per channel of `x`.
  function perChannel(value, x, what) {
    needs(value, what);
    assert.deepEqual(value.shape, [x.shape[3]], `${what} shape`);
    return value.values;
  }

  return {
    used,
    live,
    count,
    tensor: (values, shape) => make(Float64Array.from(values), shape),
    conv2d(x, kernel, strides, pad) {
      needs(x, "conv2d input");
      needs(kernel, "conv2d kernel");
      assert.deepEqual([strides, pad], [1, "same"]);
      const [batch, height, width, inputs] = x.shape;
      const [rows, columns, kernelInputs, outputs] = kernel.shape;
      assert.equal(kernelInputs, inputs, "kernel input channels");
      // "same" at stride 1: the padding before is half the total, rounded down.
      const top = (rows - 1) >> 1;
      const left = (columns - 1) >> 1;
      const out = new Float64Array(batch * height * width * outputs);
      const xv = x.values;
      const kv = kernel.values;
      for (let b = 0; b < batch; b++) {
        for (let y = 0; y < height; y++) {
          for (let xx = 0; xx < width; xx++) {
            const o = ((b * height + y) * width + xx) * outputs;
            for (let ky = 0; ky < rows; ky++) {
              const sy = y + ky - top;
              if (sy < 0 || sy >= height) continue;
              for (let kx = 0; kx < columns; kx++) {
                const sx = xx + kx - left;
                if (sx < 0 || sx >= width) continue;
                const i = ((b * height + sy) * width + sx) * inputs;
                const k = (ky * columns + kx) * inputs * outputs;
                for (let ci = 0; ci < inputs; ci++) {
                  const value = xv[i + ci];
                  const kb = k + ci * outputs;
                  for (let co = 0; co < outputs; co++) out[o + co] += value * kv[kb + co];
                }
              }
            }
          }
        }
      }
      return make(out, [batch, height, width, outputs]);
    },
    reshape(x, shape) {
      assert.equal(size(shape), size(needs(x, "reshape input").shape), `reshape to [${shape}]`);
      return make(x.values, shape);
    },
    moments(x, axes, keepDims) {
      needs(x, "moments input");
      const kept = x.shape.map((side, axis) => (axes.includes(axis) ? 1 : side));
      const map = indexMap(x.shape, kept, (coords, axis) => (axes.includes(axis) ? 0 : coords[axis]));
      const n = size(x.shape) / size(kept);
      const mean = new Float64Array(size(kept));
      const variance = new Float64Array(size(kept));
      for (let i = 0; i < map.length; i++) mean[map[i]] += x.values[i] / n;
      for (let i = 0; i < map.length; i++) variance[map[i]] += (x.values[i] - mean[map[i]]) ** 2 / n;
      const shape = keepDims ? kept : x.shape.filter((_, axis) => !axes.includes(axis));
      return { mean: make(mean, shape), variance: make(variance, shape) };
    },
    tile(x, reps) {
      needs(x, "tile input");
      const shape = x.shape.map((side, axis) => side * reps[axis]);
      const map = indexMap(shape, x.shape, (coords, axis) => coords[axis] % x.shape[axis]);
      return make(Float64Array.from(map, (i) => x.values[i]), shape);
    },
    // As in TensorFlow.js, an absent offset or scale means none: a page that
    // passed a missing weight would compute on, not fail.
    batchNorm(x, mean, variance, offset, scale, epsilon) {
      needs(x, "norm input");
      const m = perChannel(mean, x, "norm mean");
      const v = perChannel(variance, x, "norm variance");
      const shift = offset == null ? null : perChannel(offset, x, "norm bias");
      const gain = scale == null ? null : perChannel(scale, x, "norm weight");
      const channels = x.shape[3];
      const out = new Float64Array(x.values.length);
      for (let i = 0; i < out.length; i++) {
        const c = i % channels;
        out[i] = ((x.values[i] - m[c]) / Math.sqrt(v[c] + epsilon)) * (gain ? gain[c] : 1) + (shift ? shift[c] : 0);
      }
      return make(out, x.shape);
    },
    relu: (x) => elementwise(x, (value) => Math.max(0, value)),
    sigmoid: (x) => elementwise(x, (value) => 1 / (1 + Math.exp(-value))),
    maxPool(x, filter, stride, pad) {
      needs(x, "pool input");
      assert.equal(pad, "valid");
      const [batch, height, width, channels] = x.shape;
      const rows = Math.floor((height - filter) / stride) + 1;
      const columns = Math.floor((width - filter) / stride) + 1;
      const out = new Float64Array(batch * rows * columns * channels).fill(-Infinity);
      for (let b = 0; b < batch; b++) {
        for (let y = 0; y < rows; y++) {
          for (let xx = 0; xx < columns; xx++) {
            for (let dy = 0; dy < filter; dy++) {
              for (let dx = 0; dx < filter; dx++) {
                const i = ((b * height + y * stride + dy) * width + xx * stride + dx) * channels;
                const o = ((b * rows + y) * columns + xx) * channels;
                for (let c = 0; c < channels; c++) out[o + c] = Math.max(out[o + c], x.values[i + c]);
              }
            }
          }
        }
      }
      return make(out, [batch, rows, columns, channels]);
    },
    image: {
      // As TensorFlow.js computes it: the source coordinate is
      // (i + 0.5) * in / out - 0.5 with half-pixel centres, i * (in - 1) /
      // (out - 1) with aligned corners, else i * in / out; the two rows (and
      // columns) either side of it are clamped to the image.
      resizeBilinear(x, [rows, columns], alignCorners = false, halfPixelCenters = false) {
        needs(x, "resize input");
        assert.ok(!(alignCorners && halfPixelCenters), "aligned corners with half-pixel centres");
        const [batch, height, width, channels] = x.shape;
        const ratio = (from, to) => (alignCorners && to > 1 ? (from - 1) / (to - 1) : from / to);
        const sample = (i, from, to) => {
          const at = halfPixelCenters ? ratio(from, to) * (i + 0.5) - 0.5 : ratio(from, to) * i;
          const low = Math.max(0, Math.floor(at));
          return { low, high: Math.min(from - 1, Math.ceil(at)), frac: at - low };
        };
        const out = new Float64Array(batch * rows * columns * channels);
        const v = x.values;
        for (let b = 0; b < batch; b++) {
          for (let y = 0; y < rows; y++) {
            const sy = sample(y, height, rows);
            for (let xx = 0; xx < columns; xx++) {
              const sx = sample(xx, width, columns);
              const at = (row, column) => ((b * height + row) * width + column) * channels;
              const o = ((b * rows + y) * columns + xx) * channels;
              for (let c = 0; c < channels; c++) {
                const top = v[at(sy.low, sx.low) + c] + (v[at(sy.low, sx.high) + c] - v[at(sy.low, sx.low) + c]) * sx.frac;
                const bottom =
                  v[at(sy.high, sx.low) + c] + (v[at(sy.high, sx.high) + c] - v[at(sy.high, sx.low) + c]) * sx.frac;
                out[o + c] = top + (bottom - top) * sy.frac;
              }
            }
          }
        }
        return make(out, [batch, rows, columns, channels]);
      },
    },
    concat(parts, axis) {
      assert.equal(axis, 3);
      parts.forEach((part, index) => {
        needs(part, `concat part ${index}`);
        assert.deepEqual(part.shape.slice(0, 3), parts[0].shape.slice(0, 3), "concat sizes");
      });
      const channels = parts.reduce((sum, part) => sum + part.shape[3], 0);
      const out = new Float64Array(size(parts[0].shape.slice(0, 3)) * channels);
      let first = 0;
      for (const part of parts) {
        const own = part.shape[3];
        for (let pixel = 0; pixel < out.length / channels; pixel++) {
          out.set(part.values.subarray(pixel * own, (pixel + 1) * own), pixel * channels + first);
        }
        first += own;
      }
      return make(out, [...parts[0].shape.slice(0, 3), channels]);
    },
    add(x, bias) {
      needs(x, "add input");
      const b = perChannel(bias, x, "head bias");
      const out = new Float64Array(x.values.length);
      for (let i = 0; i < out.length; i++) out[i] = x.values[i] + b[i % b.length];
      return make(out, x.shape);
    },
    tidy(run) {
      const scope = [];
      scopes.push(scope);
      let result;
      try {
        result = run();
      } finally {
        scopes.pop();
        const kept = new Set(tensorsIn(result));
        for (const tensor of scope) if (!kept.has(tensor)) disposeOne(tensor);
        // What it returns is the enclosing tidy's to free.
        if (scopes.length) for (const tensor of kept) if (scope.includes(tensor)) scopes[scopes.length - 1].push(tensor);
      }
      return result;
    },
    dispose(container) {
      for (const tensor of tensorsIn(container)) disposeOne(tensor);
    },
  };
}

// One pass of `variant` on the fixed input, with what the stand-in saw.
// Memoised: a pass of the wider network takes about a second.
const passes = {};
function pass(variant) {
  if (!passes[variant.name]) {
    const { height, width, channels } = manifest.input;
    const tf = numericTf();
    const model = TrackNetJs.build(tf, loadTensors(variant));
    const weights = [...tf.live];
    const input = tf.tensor(PackMath.fixedInput(height, width, channels), [1, height, width, channels]);
    const before = tf.count.values;
    tf.count.peak = before;
    const output = model.forward(input);
    const peak = tf.count.peak - before;
    const result = { shape: output.shape, values: Float64Array.from(output.values) };
    tf.dispose(output);
    tf.dispose(input);
    passes[variant.name] = { result, weights, peak, used: tf.used, live: [...tf.live] };
  }
  return passes[variant.name];
}

const tests = {
  "fixedInput gives Python's values, in (row, column, channel) order"() {
    const { height, width, channels, values } = fixture.input;
    const input = PackMath.fixedInput(height, width, channels);
    assert.equal(input.length, values.length);
    for (let i = 0; i < values.length; i++) assert.equal(input[i], Math.fround(values[i]), `value ${i}`);
  },

  "the pack's weight files join and split into every tensor of the manifest"() {
    for (const variant of manifest.variants) {
      const tensors = loadTensors(variant);
      assert.deepEqual(Object.keys(tensors), variant.tensors.map((tensor) => tensor.name));
      let values = 0;
      for (const { shape, values: data } of Object.values(tensors)) {
        assert.equal(data.length, size(shape));
        values += data.length;
      }
      assert.equal(values * 4, variant.bytes);
    }
  },

  "a tensor's values are the ones Python stored, kernels in (row, column, in, out) order"() {
    const tensors = loadTensors(manifest.variants[0]);
    for (const { name, index, value } of fixture.samples) {
      assert.equal(tensors[name].values[index], Math.fround(value), `${name}[${index}]`);
    }
  },

  async "a weight file named .txt is read as base64 text, any other as its bytes, with or without the browser's own decoder"() {
    const bytes = Uint8Array.from({ length: 1000 }, (_, index) => (index * 37 + 11) % 256);
    const text = `${Buffer.from(bytes).toString("base64")}\n`;
    const response = { text: async () => text, arrayBuffer: async () => bytes.buffer };
    const native = Uint8Array.fromBase64;
    try {
      for (const decoder of [native, undefined]) {
        Uint8Array.fromBase64 = decoder;
        const decoded = await PackMath.readChunk("w16-0.txt", response);
        assert.ok(decoded instanceof ArrayBuffer);
        assert.deepEqual(new Uint8Array(decoded), bytes, decoder ? "native" : "atob");
      }
    } finally {
      Uint8Array.fromBase64 = native;
    }
    assert.equal(await PackMath.readChunk("w16-0.bin", response), bytes.buffer);
    await assert.rejects(PackMath.readChunk("w16-0.txt", { text: async () => "not base64 !" }));
  },

  "splitTensors refuses weights that end early"() {
    const variant = manifest.variants[0];
    const short = PackMath.joinChunks(variant.files.map(readChunk)).slice(0, variant.bytes - 4);
    assert.throws(() => PackMath.splitTensors(short, variant.tensors), /end before tensor head\.bias/);
  },

  "referenceError is zero for PyTorch's own output and finds a wrong value"() {
    const { height, width } = manifest.input;
    const stride = manifest.reference_stride;
    const reference = manifest.variants[0].reference;
    const output = Float32Array.from(fixture.output);
    const exact = PackMath.referenceError(output, height, width, 3, stride, reference);
    assert.ok(exact.max < 1e-6, `max ${exact.max}`);
    // The first sampled pixel is (stride / 2, stride / 2); its second heatmap.
    const at = ((stride >> 1) * width + (stride >> 1)) * 3 + 1;
    output[at] += 0.25;
    const off = PackMath.referenceError(output, height, width, 3, stride, reference);
    assert.ok(Math.abs(off.max - 0.25) < 1e-6, `max ${off.max}`);
    assert.ok(Math.abs(off.mean - 0.25 / reference.length) < 1e-6, `mean ${off.mean}`);
    // A value one pixel off the sampling grid is not looked at.
    output[at] -= 0.25;
    output[at + 3] += 0.25;
    assert.ok(PackMath.referenceError(output, height, width, 3, stride, reference).max < 1e-6);
  },

  "referenceError reports one NaN among good values as NaN, not as a match"() {
    const { height, width } = manifest.input;
    const stride = manifest.reference_stride;
    const output = Float32Array.from(fixture.output);
    output[((stride >> 1) * width + (stride >> 1)) * 3] = NaN; // the first value compared
    const error = PackMath.referenceError(output, height, width, 3, stride, manifest.variants[0].reference);
    assert.ok(Number.isNaN(error.max), `max ${error.max}`);
    assert.ok(Number.isNaN(error.mean), `mean ${error.mean}`);
  },

  "referenceError refuses a reference of the wrong length"() {
    const { height, width } = manifest.input;
    const reference = manifest.variants[0].reference.slice(3);
    assert.throws(
      () => PackMath.referenceError(Float32Array.from(fixture.output), height, width, 3, manifest.reference_stride, reference),
      /reference has/,
    );
  },

  "summarize gives the median, the 95th percentile and the range"() {
    const times = [];
    for (let i = 20; i >= 1; i--) times.push(i); // 20, 19, ... 1
    assert.deepEqual(PackMath.summarize(times), { runs: 20, median: 10, p95: 19, min: 1, max: 20 });
    assert.deepEqual(PackMath.summarize([7]), { runs: 1, median: 7, p95: 7, min: 7, max: 7 });
    assert.deepEqual(PackMath.summarize([30, 10, 20]), { runs: 3, median: 20, p95: 30, min: 10, max: 30 });
    // Sorted as numbers, not as text.
    assert.equal(PackMath.summarize([100, 9, 20]).median, 20);
  },

  "the network gives PyTorch's heatmaps at every pixel, to within 1e-4"() {
    const { height, width } = manifest.input;
    const { result } = pass(manifest.variants[0]);
    assert.deepEqual(result.shape, [1, height, width, 3]);
    assert.equal(result.values.length, fixture.output.length);
    let worst = { error: 0, at: -1 };
    for (let i = 0; i < fixture.output.length; i++) {
      const error = Math.abs(result.values[i] - fixture.output[i]);
      if (!(error <= worst.error)) worst = { error, at: i };
    }
    assert.ok(worst.error < 1e-4, `off by ${worst.error} at value ${worst.at}`);
  },

  "every width uses each of the pack's weights and matches PyTorch's reference"() {
    const { height, width } = manifest.input;
    for (const variant of manifest.variants) {
      const { result, weights, used } = pass(variant);
      assert.equal(weights.length, variant.tensors.length, variant.name);
      assert.deepEqual(result.shape, [1, height, width, 3], variant.name);
      const unused = variant.tensors.filter((_, index) => !used.has(weights[index])).map(({ name }) => name);
      assert.deepEqual(unused, [], `${variant.name}: unused weights`);
      const error = PackMath.referenceError(
        result.values, height, width, 3, manifest.reference_stride, variant.reference,
      );
      assert.ok(error.max < 1e-4, `${variant.name}: off by up to ${error.max}`);
    }
  },

  "a pass leaves only the weights alive and holds one block's intermediates at a time"() {
    const { height, width } = manifest.input;
    const variant = manifest.variants[0];
    const { weights, live, peak } = pass(variant);
    const left = live.filter((tensor) => !weights.includes(tensor)).map((tensor) => `[${tensor.shape}]`);
    assert.equal(left.length, 0, `tensors left besides the weights: ${left.join(", ")}`);
    assert.equal(live.length, weights.length, "weights disposed by the pass");
    // Counted in c x P values (c the base width, P the pixels of a frame), the
    // most a pass holds besides its input is reached in up3's first block. The
    // forward tidy holds every block output made so far: the skips and pools
    // of down1-3 (1 + 1/4 + 1/2 + 1/8 + 1/4 + 1/16), the bottleneck's three
    // (3/8), up1's and up2's (1/4 + 1/2), 3.3125 in all. up3's block holds
    // the joined input (3), the convolution, its normalised copy and that
    // copy's ReLU (1 each), 6 in all, plus each group's statistics, a few c
    // values. One tidy round the whole pass would keep every intermediate to
    // the end: down1 alone makes 6, and up3 11 more (about 27 c x P in all).
    const c = variant.base_channels;
    const bound = (3.3125 + 6) * c * height * width + 8 * c;
    assert.ok(peak <= bound, `${peak} float values live at once, more than ${bound}`);
  },

  // The page's own refusal, not the stand-in's: TensorFlow.js would compute
  // on without a norm's scale or shift.
  "the network refuses a pack with a convolution, a norm scale or a norm shift missing"() {
    const { height, width, channels } = manifest.input;
    for (const name of ["up2.conv1.conv.weight", "down2.conv2.norm.weight", "up2.conv1.norm.bias"]) {
      const tensors = loadTensors(manifest.variants[0]);
      delete tensors[name];
      const tf = numericTf();
      const model = TrackNetJs.build(tf, tensors);
      const input = tf.tensor(PackMath.fixedInput(height, width, channels), [1, height, width, channels]);
      assert.throws(() => model.forward(input), new RegExp(`^Error: the weights have no ${name.replaceAll(".", "\\.")}$`), name);
    }
  },
};

(async () => {
  const results = { passed: [], failed: [] };
  for (const [name, run] of Object.entries(tests)) {
    try {
      await run();
      results.passed.push(name);
    } catch (error) {
      results.failed.push({ name, message: String(error && error.stack ? error.stack : error) });
    }
  }
  console.log(JSON.stringify(results));
})();
