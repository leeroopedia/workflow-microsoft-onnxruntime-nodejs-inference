#!/usr/bin/env node

/**
 * Example: Image classification with a pre-trained ONNX model.
 *
 * This example shows how the same 5-step workflow applies to a real-world
 * image-classification scenario. Because downloading a full model is outside
 * the scope of this repo, the example uses random data as a stand-in.
 *
 * To use a real model (e.g. MobileNetV2):
 *   1. Download the ONNX model from the ONNX Model Zoo.
 *   2. Update MODEL_PATH below.
 *   3. Replace the random input with actual image data (CHW float32).
 *
 * Usage:
 *   node examples/image_classification.js [model_path]
 */

'use strict';

const ort = require('onnxruntime-node');
const path = require('path');
const fs = require('fs');

// --- Configuration ---
const MODEL_PATH = process.argv[2] || null;
const IMAGE_DIMS = [1, 3, 224, 224]; // batch=1, channels=3, height=224, width=224

async function main() {
  if (!MODEL_PATH) {
    console.log('No model path provided. Running with a synthetic demonstration.\n');
    console.log('To run with a real model:');
    console.log('  node examples/image_classification.js ./mobilenetv2.onnx\n');
    demonstrateSynthetic();
    return;
  }

  if (!fs.existsSync(MODEL_PATH)) {
    console.error(`Model file not found: ${MODEL_PATH}`);
    process.exit(1);
  }

  // Step 2: Create Inference Session
  console.log(`Loading model: ${MODEL_PATH}`);
  const session = await ort.InferenceSession.create(MODEL_PATH);

  console.log('Model inputs:');
  for (const name of session.inputNames) {
    console.log(`  - ${name}`);
  }
  console.log('Model outputs:');
  for (const name of session.outputNames) {
    console.log(`  - ${name}`);
  }

  // Step 3: Construct Input Tensors
  // In a real application this would be preprocessed image data.
  const inputName = session.inputNames[0];
  const totalElements = IMAGE_DIMS.reduce((a, b) => a * b, 1);
  const imageData = new Float32Array(totalElements);
  for (let i = 0; i < totalElements; i++) {
    imageData[i] = Math.random();
  }
  const inputTensor = new ort.Tensor('float32', imageData, IMAGE_DIMS);

  // Step 4: Execute Inference
  console.log('\nRunning inference...');
  const feeds = { [inputName]: inputTensor };
  const results = await session.run(feeds);

  // Step 5: Process Output Tensors
  const outputName = session.outputNames[0];
  const output = results[outputName];
  console.log(`\nOutput "${outputName}":`);
  console.log(`  Type: ${output.type}`);
  console.log(`  Dims: [${output.dims}]`);

  // Find top-5 predictions.
  const scores = Array.from(output.data);
  const indexed = scores.map((score, idx) => ({ score, idx }));
  indexed.sort((a, b) => b.score - a.score);

  console.log('\nTop-5 predictions:');
  for (let i = 0; i < Math.min(5, indexed.length); i++) {
    console.log(`  Class ${indexed[i].idx}: ${indexed[i].score.toFixed(4)}`);
  }
}

function demonstrateSynthetic() {
  console.log('--- Synthetic demonstration of the image classification workflow ---\n');

  const totalElements = IMAGE_DIMS.reduce((a, b) => a * b, 1);
  console.log(`Step 1: Dependencies installed (onnxruntime-node).`);
  console.log(`Step 2: Would create InferenceSession from model file.`);
  console.log(`Step 3: Constructed random input tensor: float32 [${IMAGE_DIMS}] (${totalElements} elements).`);
  console.log(`Step 4: Would call session.run(feeds) to get predictions.`);
  console.log(`Step 5: Would extract class scores from output tensor.\n`);

  console.log('Provide an ONNX model path to run real inference.');
}

main().catch((err) => {
  console.error('Error:', err.message);
  process.exit(1);
});
