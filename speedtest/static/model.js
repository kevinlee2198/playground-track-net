// The V2 U-Net of models/backbone.py in TensorFlow.js, layer for layer. Images
// are (batch, row, column, channel) here, where PyTorch has (batch, channel,
// row, column), and the batch is always one. `tf` is passed in, so the code
// does not depend on how the page loads it.
const TrackNetJs = (function () {
  "use strict";

  const GROUPS = 8; // GroupNorm(num_groups=8)
  const EPSILON = 1e-5; // PyTorch's GroupNorm default

  // `tensors` is {name: {shape, values}} under PyTorch's parameter names
  // (PackMath.splitTensors). Returns {forward, dispose}.
  function build(tf, tensors) {
    const weights = {};
    for (const [name, { shape, values }] of Object.entries(tensors)) {
      weights[name] = tf.tensor(values, shape);
    }

    // TensorFlow.js takes a missing scale or shift to mean "none" and computes
    // on, so a name the pack lacks has to be refused here.
    function weight(name) {
      if (!(name in weights)) throw new Error(`the weights have no ${name}`);
      return weights[name];
    }

    // GroupNorm of a batch of one: each group's mean and variance over its
    // channels and every pixel (the biased variance, as PyTorch), repeated
    // for each channel of the group, then one normalising pass.
    function groupNorm(x, scale, shift) {
      const [, height, width, channels] = x.shape;
      const perGroup = channels / GROUPS;
      const [mean, variance] = tf.tidy(() => {
        const grouped = tf.reshape(x, [height, width, GROUPS, perGroup]);
        const stats = tf.moments(grouped, [0, 1, 3], true);
        const perChannel = (stat) => tf.reshape(tf.tile(stat, [1, 1, 1, perGroup]), [channels]);
        return [perChannel(stats.mean), perChannel(stats.variance)];
      });
      return tf.batchNorm(x, mean, variance, shift, scale, EPSILON);
    }

    // Every block below runs in its own tf.tidy, which frees what the block
    // made on the way as soon as it returns. With forward's tidy the only one,
    // the pass would hold every intermediate until the end: about 1.2 GB for
    // V2 at 512x288, which a phone does not give a page.
    function convBlock(x, name) {
      return tf.tidy(() => {
        const y = tf.conv2d(x, weight(`${name}.conv.weight`), 1, "same");
        return tf.relu(groupNorm(y, weight(`${name}.norm.weight`), weight(`${name}.norm.bias`)));
      });
    }

    function down(x, name) {
      return tf.tidy(() => {
        const skip = convBlock(convBlock(x, `${name}.conv1`), `${name}.conv2`);
        return [tf.maxPool(skip, 2, 2, "valid"), skip];
      });
    }

    // Upsample(scale_factor=2, mode="bilinear", align_corners=False), which
    // for the even sizes used here is a resize to the skip's size.
    function up(x, skip, name) {
      return tf.tidy(() => {
        const size = [skip.shape[1], skip.shape[2]];
        const joined = tf.tidy(() => tf.concat([tf.image.resizeBilinear(x, size, false, true), skip], 3));
        const first = convBlock(joined, `${name}.conv1`);
        tf.dispose(joined); // the widest tensor of the pass
        return convBlock(first, `${name}.conv2`);
      });
    }

    // Heatmaps in [0, 1] for `frames`, a (1, row, column, 9) tensor.
    function forward(frames) {
      return tf.tidy(() => {
        const [d1, skip1] = down(frames, "down1");
        const [d2, skip2] = down(d1, "down2");
        const [d3, skip3] = down(d2, "down3");
        let x = d3;
        for (const conv of ["conv1", "conv2", "conv3"]) x = convBlock(x, `bottleneck.${conv}`);
        x = up(x, skip3, "up1");
        x = up(x, skip2, "up2");
        x = up(x, skip1, "up3");
        const logits = tf.add(tf.conv2d(x, weight("head.weight"), 1, "same"), weight("head.bias"));
        return tf.sigmoid(logits);
      });
    }

    function dispose() {
      tf.dispose(Object.values(weights));
    }

    return { forward, dispose };
  }

  return { build };
})();

if (typeof module !== "undefined") module.exports = TrackNetJs;
