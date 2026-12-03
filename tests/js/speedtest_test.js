// Tests of the speed-test page's pure functions (speedtest/static/pack_math.js)
// and of the shape of its network (model.js), run by tests/test_speedtest.py:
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

// A stand-in for TensorFlow.js that tracks shapes only, and which weights were
// used. It refuses what the real library would refuse: a missing weight, a
// kernel that does not fit its input, sizes that do not divide.
function shapeOnlyTf(used) {
  const size = (shape) => shape.reduce((product, side) => product * side, 1);
  const tensor = (shape) => ({ shape });
  const needs = (value, what) => {
    assert.ok(value && Array.isArray(value.shape), `${what} is not a tensor`);
    return value;
  };
  return {
    tensor(values, shape) {
      assert.equal(values.length, size(shape));
      const made = tensor(shape);
      used.set(made, false);
      return made;
    },
    conv2d(x, kernel, stride, pad) {
      needs(x, "conv2d input");
      needs(kernel, "conv2d kernel");
      used.set(kernel, true);
      assert.deepEqual([stride, pad], [1, "same"]);
      assert.equal(kernel.shape[2], x.shape[3], "kernel input channels");
      return tensor([x.shape[0], x.shape[1], x.shape[2], kernel.shape[3]]);
    },
    reshape(x, shape) {
      assert.equal(size(shape), size(needs(x, "reshape input").shape));
      return tensor(shape);
    },
    moments(x, axes, keepDims) {
      assert.equal(keepDims, true);
      const shape = x.shape.map((side, axis) => (axes.includes(axis) ? 1 : side));
      return { mean: tensor(shape), variance: tensor(shape) };
    },
    tile(x, reps) {
      return tensor(x.shape.map((side, axis) => side * reps[axis]));
    },
    batchNorm(x, mean, variance, offset, scale) {
      for (const part of [mean, variance, needs(offset, "norm bias"), needs(scale, "norm weight")]) {
        assert.deepEqual(part.shape, [x.shape[3]]);
      }
      used.set(offset, true);
      used.set(scale, true);
      return tensor(x.shape);
    },
    relu: (x) => tensor(x.shape),
    sigmoid: (x) => tensor(x.shape),
    maxPool(x, filter, stride, pad) {
      assert.deepEqual([filter, stride, pad], [2, 2, "valid"]);
      assert.equal(x.shape[1] % 2 + x.shape[2] % 2, 0, "odd size before a pool");
      return tensor([x.shape[0], x.shape[1] / 2, x.shape[2] / 2, x.shape[3]]);
    },
    image: {
      resizeBilinear(x, [height, width], alignCorners, halfPixelCenters) {
        assert.deepEqual([alignCorners, halfPixelCenters], [false, true]);
        assert.deepEqual([height, width], [x.shape[1] * 2, x.shape[2] * 2]);
        return tensor([x.shape[0], height, width, x.shape[3]]);
      },
    },
    concat(parts, axis) {
      assert.equal(axis, 3);
      const channels = parts.reduce((sum, part) => sum + part.shape[3], 0);
      return tensor([...parts[0].shape.slice(0, 3), channels]);
    },
    add(x, bias) {
      used.set(needs(bias, "head bias"), true);
      assert.deepEqual(bias.shape, [x.shape[3]]);
      return tensor(x.shape);
    },
    tidy: (run) => run(),
    dispose() {},
  };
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
        assert.equal(data.length, shape.reduce((product, side) => product * side, 1));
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

  "the network asks for exactly the pack's weights and returns three heatmaps"() {
    const { height, width, channels } = manifest.input;
    for (const variant of manifest.variants) {
      const used = new Map();
      const tf = shapeOnlyTf(used);
      const model = TrackNetJs.build(tf, loadTensors(variant));
      assert.equal(used.size, variant.tensors.length);
      const output = model.forward({ shape: [1, height, width, channels] });
      assert.deepEqual(output.shape, [1, height, width, 3]);
      assert.deepEqual([...used.values()].filter((wasUsed) => !wasUsed), [], "unused weights");
    }
  },

  "the network refuses a pack with a weight missing"() {
    const { height, width, channels } = manifest.input;
    const tensors = loadTensors(manifest.variants[0]);
    delete tensors["up2.conv1.norm.bias"];
    const model = TrackNetJs.build(shapeOnlyTf(new Map()), tensors);
    assert.throws(() => model.forward({ shape: [1, height, width, channels] }), /norm bias is not a tensor/);
  },
};

const results = { passed: [], failed: [] };
for (const [name, run] of Object.entries(tests)) {
  try {
    run();
    results.passed.push(name);
  } catch (error) {
    results.failed.push({ name, message: String(error && error.stack ? error.stack : error) });
  }
}
console.log(JSON.stringify(results));
