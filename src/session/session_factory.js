/**
 * Session factory – creates and configures ONNX Runtime InferenceSessions.
 *
 * Supports loading models from:
 *   - A file path on disk (string)
 *   - An in-memory buffer (Uint8Array / ArrayBuffer)
 *
 * Session options (thread count, execution providers) can be passed in
 * through a plain object that mirrors the onnxruntime-node SessionOptions.
 */

'use strict';

const ort = require('onnxruntime-node');
const fs = require('fs');
const path = require('path');

/**
 * Create an ONNX Runtime InferenceSession.
 *
 * @param {string|Uint8Array|ArrayBuffer} modelSource - Path to .onnx file,
 *   or an in-memory buffer containing the serialised model.
 * @param {object} [options] - Session creation options.
 * @param {number} [options.intraOpNumThreads] - Number of intra-op threads.
 * @param {string[]} [options.executionProviders] - Execution providers list.
 * @returns {Promise<ort.InferenceSession>} The ready-to-use session.
 */
async function createSession(modelSource, options = {}) {
  if (typeof modelSource === 'string' && !fs.existsSync(modelSource)) {
    throw new Error(`Model file not found: ${modelSource}`);
  }

  const sessionOptions = {};

  if (options.intraOpNumThreads != null) {
    sessionOptions.intraOpNumThreads = options.intraOpNumThreads;
  }

  if (options.executionProviders != null) {
    sessionOptions.executionProviders = options.executionProviders;
  }

  const session = await ort.InferenceSession.create(modelSource, sessionOptions);

  return session;
}

/**
 * Return metadata about a session's inputs and outputs.
 *
 * @param {ort.InferenceSession} session - An active inference session.
 * @returns {{ inputs: Array<{name: string, type: string, dims: number[]}>, outputs: Array<{name: string, type: string, dims: number[]}> }}
 */
function describeSession(session) {
  const inputs = session.inputNames.map((name) => ({ name }));
  const outputs = session.outputNames.map((name) => ({ name }));
  return { inputs, outputs };
}

module.exports = { createSession, describeSession };
