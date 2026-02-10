/**
 * Tensor construction helpers.
 *
 * Wraps the ort.Tensor constructor to provide:
 *   - Validation of dims vs data length
 *   - Convenience helpers for common typed-array → tensor conversions
 *   - A feed-dict builder that pairs named tensors with session input names
 */

'use strict';

const ort = require('onnxruntime-node');

/**
 * Mapping from ort type strings to the corresponding TypedArray constructor.
 */
const TYPE_TO_ARRAY = {
  float32: Float32Array,
  float64: Float64Array,
  int32: Int32Array,
  int8: Int8Array,
  uint8: Uint8Array,
  int16: Int16Array,
  uint16: Uint16Array,
  bool: Uint8Array,
  bigint64: BigInt64Array,
  biguint64: BigUint64Array,
};

/**
 * Build an ort.Tensor from raw data.
 *
 * @param {string} type - Tensor element type, e.g. 'float32', 'int32'.
 * @param {TypedArray|number[]|string[]} data - The backing data.
 * @param {number[]} dims - Tensor dimensions, e.g. [3, 4].
 * @returns {ort.Tensor}
 */
function buildTensor(type, data, dims) {
  if (!type) {
    throw new Error('Tensor type is required (e.g. "float32").');
  }

  // Convert plain arrays to the appropriate TypedArray (strings stay as-is).
  let typedData = data;
  if (type !== 'string' && Array.isArray(data)) {
    const Ctor = TYPE_TO_ARRAY[type];
    if (!Ctor) {
      throw new Error(`Unsupported tensor type: "${type}".`);
    }
    typedData = Ctor.from(data);
  }

  // Validate size consistency.
  const expectedSize = dims.reduce((a, b) => a * b, 1);
  const actualSize = typedData.length;
  if (actualSize !== expectedSize) {
    throw new Error(
      `Data length (${actualSize}) does not match dims product (${expectedSize}).`
    );
  }

  return new ort.Tensor(type, typedData, dims);
}

/**
 * Build a feed dictionary from parallel arrays of names and tensors.
 *
 * @param {string[]} names - Input names matching the model graph.
 * @param {ort.Tensor[]} tensors - Tensor objects in the same order.
 * @returns {Record<string, ort.Tensor>}
 */
function buildFeedDict(names, tensors) {
  if (names.length !== tensors.length) {
    throw new Error(
      `names.length (${names.length}) must equal tensors.length (${tensors.length}).`
    );
  }
  const feeds = {};
  for (let i = 0; i < names.length; i++) {
    feeds[names[i]] = tensors[i];
  }
  return feeds;
}

module.exports = { buildTensor, buildFeedDict, TYPE_TO_ARRAY };
