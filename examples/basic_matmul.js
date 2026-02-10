#!/usr/bin/env node

/**
 * Example: Basic MatMul inference.
 *
 * Demonstrates the full 5-step workflow:
 *   1. Install dependencies  (npm install)
 *   2. Create session        (InferenceSession.create)
 *   3. Construct tensors      (new ort.Tensor)
 *   4. Execute inference      (session.run)
 *   5. Process outputs        (results.c.data)
 *
 * Prerequisites:
 *   npm install
 *   node scripts/generate_test_model.js   # creates models/test_matmul.onnx
 */

'use strict';

const ort = require('onnxruntime-node');
const path = require('path');

async function main() {
  // --- Step 2: Create Inference Session ---
  const modelPath = path.join(__dirname, '..', 'models', 'test_matmul.onnx');
  const session = await ort.InferenceSession.create(modelPath, {
    intraOpNumThreads: 1,
  });
  console.log('Session created.');
  console.log('  Inputs :', session.inputNames);
  console.log('  Outputs:', session.outputNames);

  // --- Step 3: Construct Input Tensors ---
  // Model expects: a(float32, 3×4) and b(float32, 4×3)
  const dataA = Float32Array.from([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
  const dataB = Float32Array.from([10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]);

  const tensorA = new ort.Tensor('float32', dataA, [3, 4]);
  const tensorB = new ort.Tensor('float32', dataB, [4, 3]);

  // --- Step 4: Execute Inference ---
  const feeds = { a: tensorA, b: tensorB };
  const results = await session.run(feeds);

  // --- Step 5: Process Output Tensors ---
  const output = results.c;
  console.log('\nResult tensor "c":');
  console.log('  Type:', output.type);
  console.log('  Dims:', output.dims);
  console.log('  Data:', Array.from(output.data));
}

main().catch((err) => {
  console.error('Inference failed:', err.message);
  process.exit(1);
});
