/**
 * Tests for the ONNX Runtime Node.js inference workflow.
 *
 * Uses the built-in Node.js test runner (Node 18+).
 *
 * Run:
 *   npm test
 */

'use strict';

const { describe, it, before } = require('node:test');
const assert = require('node:assert/strict');
const path = require('path');
const fs = require('fs');

const { createSession, describeSession } = require('../src/session/session_factory');
const { buildTensor, buildFeedDict } = require('../src/tensors/tensor_builder');
const { runInference } = require('../src/inference/predictor');

const MODEL_DIR = path.join(__dirname, '..', 'models');
const MODEL_PATH = path.join(MODEL_DIR, 'test_matmul.onnx');

// Ensure the test model exists before tests run.
before(async () => {
  if (!fs.existsSync(MODEL_PATH)) {
    // Generate the test model.
    const { execSync } = require('child_process');
    execSync(`node ${path.join(__dirname, '..', 'scripts', 'generate_test_model.js')}`, {
      stdio: 'inherit',
    });
  }
});

describe('tensor_builder', () => {
  it('should build a float32 tensor with correct dims', () => {
    const t = buildTensor('float32', [1, 2, 3, 4, 5, 6], [2, 3]);
    assert.equal(t.type, 'float32');
    assert.deepEqual(Array.from(t.dims), [2, 3]);
    assert.equal(t.data.length, 6);
  });

  it('should reject mismatched dims and data length', () => {
    assert.throws(() => buildTensor('float32', [1, 2, 3], [2, 3]), /does not match/);
  });

  it('should build a feed dictionary', () => {
    const t1 = buildTensor('float32', [1, 2], [2]);
    const t2 = buildTensor('float32', [3, 4], [2]);
    const feeds = buildFeedDict(['x', 'y'], [t1, t2]);
    assert.ok('x' in feeds);
    assert.ok('y' in feeds);
  });

  it('should reject feed dict with mismatched lengths', () => {
    const t1 = buildTensor('float32', [1], [1]);
    assert.throws(() => buildFeedDict(['x', 'y'], [t1]), /must equal/);
  });
});

describe('session_factory', () => {
  it('should reject a non-existent model path', async () => {
    await assert.rejects(() => createSession('/no/such/model.onnx'), /not found/);
  });

  it('should create a session from a valid model', async () => {
    const session = await createSession(MODEL_PATH);
    assert.ok(session);
    assert.deepEqual(session.inputNames.sort(), ['a', 'b']);
    assert.deepEqual(session.outputNames, ['c']);
  });

  it('should describe session inputs and outputs', async () => {
    const session = await createSession(MODEL_PATH);
    const desc = describeSession(session);
    assert.equal(desc.inputs.length, 2);
    assert.equal(desc.outputs.length, 1);
  });
});

describe('predictor (end-to-end)', () => {
  it('should run MatMul inference and return correct results', async () => {
    const session = await createSession(MODEL_PATH);

    // a = [[1,0,0,0],[0,1,0,0],[0,0,1,0]]  (3×4 identity-ish)
    // b = [[1,2,3],[4,5,6],[7,8,9],[10,11,12]] (4×3)
    // Expected c = a @ b = [[1,2,3],[4,5,6],[7,8,9]]
    const tensorA = buildTensor('float32', [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0], [3, 4]);
    const tensorB = buildTensor('float32', [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], [4, 3]);

    const feeds = buildFeedDict(['a', 'b'], [tensorA, tensorB]);
    const results = await runInference(session, feeds);

    assert.ok('c' in results);
    const data = Array.from(results.c.data);

    // First row of a selects first row of b.
    assert.deepEqual(data.slice(0, 3), [1, 2, 3]);
    // Second row of a selects second row of b.
    assert.deepEqual(data.slice(3, 6), [4, 5, 6]);
    // Third row of a selects third row of b.
    assert.deepEqual(data.slice(6, 9), [7, 8, 9]);
  });

  it('should reject invalid feed names', async () => {
    const session = await createSession(MODEL_PATH);
    const t = buildTensor('float32', [1], [1]);
    await assert.rejects(
      () => runInference(session, { bad_name: t }),
      /not a model input/
    );
  });
});
