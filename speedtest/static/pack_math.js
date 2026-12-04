// Pure functions of the speed-test page, loadable by Node for tests.
const PackMath = (function () {
  "use strict";

  // The fixed input in (row, column, channel) order, the order TensorFlow.js
  // takes. `fixed_input` in speedtest/pack.py computes the same values: keep
  // the two in step.
  function fixedInput(height, width, channels) {
    const values = new Float32Array(height * width * channels);
    let i = 0;
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        for (let c = 0; c < channels; c++) {
          values[i++] = ((x * 7 + y * 13 + c * 29) % 256) / 255;
        }
      }
    }
    return values;
  }

  // The bytes that base64 `text` stands for, as an ArrayBuffer.
  function decodeBase64(text) {
    if (Uint8Array.fromBase64) return Uint8Array.fromBase64(text).buffer; // newer browsers
    const binary = atob(text);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
    return bytes.buffer;
  }

  // One weight file's bytes from its fetch `response`: the body itself, or
  // for a file named .txt the bytes its base64 text stands for (pack.py's
  // --base64, for a host that serves no binary files).
  async function readChunk(name, response) {
    if (!name.endsWith(".txt")) return response.arrayBuffer();
    return decodeBase64((await response.text()).trim());
  }

  // The weight files of one variant, joined into one buffer.
  function joinChunks(chunks) {
    const total = chunks.reduce((sum, chunk) => sum + chunk.byteLength, 0);
    const joined = new Uint8Array(total);
    let offset = 0;
    for (const chunk of chunks) {
      joined.set(new Uint8Array(chunk), offset);
      offset += chunk.byteLength;
    }
    return joined.buffer;
  }

  // {name: {shape, values}} for the manifest's `tensors`, the values being
  // views into `buffer`. The files are little-endian float32, which is what a
  // Float32Array reads on every device a browser runs on.
  function splitTensors(buffer, tensors) {
    const all = new Float32Array(buffer);
    const byName = {};
    for (const { name, shape, offset } of tensors) {
      const size = shape.reduce((product, side) => product * side, 1);
      if (offset + size > all.length) {
        throw new Error(`the weights end before tensor ${name}`);
      }
      byName[name] = { shape, values: all.subarray(offset, offset + size) };
    }
    return byName;
  }

  // How far `output`, heatmaps in (row, column, heatmap) order, is from the
  // reference: the values PyTorch gave at every `stride`-th pixel, starting
  // half a stride in (`reference_output` in speedtest/pack.py).
  function referenceError(output, height, width, heatmaps, stride, reference) {
    let max = 0;
    let sum = 0;
    let i = 0;
    for (let y = stride >> 1; y < height; y += stride) {
      for (let x = stride >> 1; x < width; x += stride) {
        for (let k = 0; k < heatmaps; k++) {
          const error = Math.abs(output[(y * width + x) * heatmaps + k] - reference[i++]);
          // A NaN stays: it must not pass as a small error.
          if (error > max || Number.isNaN(error)) max = error;
          sum += error;
        }
      }
    }
    if (i !== reference.length) {
      throw new Error(`the reference has ${reference.length} values, not ${i}`);
    }
    return { max, mean: sum / i };
  }

  // The value a share `q` of the way through the sorted times (nearest rank).
  function quantile(sorted, q) {
    return sorted[Math.min(sorted.length - 1, Math.max(0, Math.ceil(q * sorted.length) - 1))];
  }

  function summarize(times) {
    const sorted = Float64Array.from(times).sort();
    return {
      runs: sorted.length,
      median: quantile(sorted, 0.5),
      p95: quantile(sorted, 0.95),
      min: sorted[0],
      max: sorted[sorted.length - 1],
    };
  }

  return {
    fixedInput,
    decodeBase64,
    readChunk,
    joinChunks,
    splitTensors,
    referenceError,
    quantile,
    summarize,
  };
})();

if (typeof module !== "undefined") module.exports = PackMath;
