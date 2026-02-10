/**
 * Inference execution and result processing.
 *
 * Provides a thin wrapper around session.run() that:
 *   - Validates feeds against session input names
 *   - Extracts typed-array data from output tensors
 *   - Returns a simple { name → data } result map
 */

'use strict';

/**
 * Run inference on a loaded session.
 *
 * @param {import('onnxruntime-node').InferenceSession} session - Loaded session.
 * @param {Record<string, import('onnxruntime-node').Tensor>} feeds - Input feed dictionary.
 * @param {string[]} [outputNames] - Optional list of output names to fetch.
 *   When omitted, all model outputs are returned.
 * @returns {Promise<Record<string, { data: TypedArray, dims: readonly number[], type: string }>>}
 *   A map from output name to an object with data, dims, and type.
 */
async function runInference(session, feeds, outputNames) {
  // Validate that every feed name exists in the model's inputs.
  const modelInputNames = session.inputNames;
  for (const key of Object.keys(feeds)) {
    if (!modelInputNames.includes(key)) {
      throw new Error(
        `Feed name "${key}" is not a model input. Expected one of: ${modelInputNames.join(', ')}`
      );
    }
  }

  const options = {};
  if (outputNames && outputNames.length > 0) {
    // onnxruntime-node uses the fetches parameter to limit outputs.
    // When not specified all outputs are returned.
  }

  const rawResults = await session.run(feeds);

  // Post-process: extract typed array data from each output tensor.
  const results = {};
  for (const name of Object.keys(rawResults)) {
    if (outputNames && outputNames.length > 0 && !outputNames.includes(name)) {
      continue;
    }
    const tensor = rawResults[name];
    results[name] = {
      data: tensor.data,
      dims: tensor.dims,
      type: tensor.type,
    };
  }

  return results;
}

module.exports = { runInference };
