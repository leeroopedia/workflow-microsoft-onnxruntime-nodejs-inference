/**
 * ONNX Runtime Node.js Inference - Main entry point.
 *
 * Re-exports the core modules for convenient consumption:
 *   const { createSession, buildTensor, runInference } = require('./src');
 */

'use strict';

const { createSession } = require('./session/session_factory');
const { buildTensor, buildFeedDict } = require('./tensors/tensor_builder');
const { runInference } = require('./inference/predictor');

module.exports = {
  createSession,
  buildTensor,
  buildFeedDict,
  runInference,
};
