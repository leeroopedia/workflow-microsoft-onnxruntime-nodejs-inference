#!/usr/bin/env node

/**
 * Generate a minimal ONNX test model (MatMul: a[3x4] × b[4x3] → c[3x3]).
 *
 * This uses the ONNX protobuf format directly via a hand-crafted binary buffer
 * so there is no dependency on Python or onnx tooling.
 *
 * Usage:
 *   node scripts/generate_test_model.js [output_path]
 *
 * Default output: models/test_matmul.onnx
 */

'use strict';

const fs = require('fs');
const path = require('path');

// ---------- tiny protobuf encoder (ONNX subset) ----------

function encodeVarint(value) {
  const bytes = [];
  let v = value >>> 0;
  while (v > 0x7f) {
    bytes.push((v & 0x7f) | 0x80);
    v >>>= 7;
  }
  bytes.push(v & 0x7f);
  return Buffer.from(bytes);
}

function encodeField(fieldNumber, wireType, payload) {
  const tag = encodeVarint((fieldNumber << 3) | wireType);
  if (wireType === 0) {
    // varint
    return Buffer.concat([tag, encodeVarint(payload)]);
  }
  if (wireType === 2) {
    // length-delimited
    const buf = typeof payload === 'string' ? Buffer.from(payload, 'utf-8') : payload;
    return Buffer.concat([tag, encodeVarint(buf.length), buf]);
  }
  throw new Error(`Unsupported wireType ${wireType}`);
}

function makeTensorTypeProto(elemType, shape) {
  // TensorTypeProto: field 1 = elem_type (varint), field 2 = shape (TensorShapeProto)
  const dims = shape.map((d) => {
    // TensorShapeProto.Dimension: field 1 = dim_value (int64, varint)
    return encodeField(1, 0, d);
  });
  const shapeProto = Buffer.concat(dims);
  return Buffer.concat([
    encodeField(1, 0, elemType),
    encodeField(2, 2, shapeProto),
  ]);
}

function makeTypeProto(elemType, shape) {
  // TypeProto: field 1 = tensor_type (TensorTypeProto)
  return encodeField(1, 2, makeTensorTypeProto(elemType, shape));
}

function makeValueInfoProto(name, elemType, shape) {
  // ValueInfoProto: field 1 = name, field 2 = type
  return Buffer.concat([
    encodeField(1, 2, name),
    encodeField(2, 2, makeTypeProto(elemType, shape)),
  ]);
}

function makeNodeProto(inputs, outputs, opType) {
  // NodeProto: field 1 = input (repeated string), field 2 = output (repeated string),
  //            field 4 = op_type (string)
  const parts = [];
  for (const inp of inputs) parts.push(encodeField(1, 2, inp));
  for (const out of outputs) parts.push(encodeField(2, 2, out));
  parts.push(encodeField(4, 2, opType));
  return Buffer.concat(parts);
}

function makeGraphProto(name, nodes, inputs, outputs) {
  // GraphProto: field 1 = node (repeated), field 11 = input (repeated),
  //             field 12 = output (repeated), field 5 = name
  const parts = [];
  for (const n of nodes) parts.push(encodeField(1, 2, n));
  parts.push(encodeField(5, 2, name));
  for (const i of inputs) parts.push(encodeField(11, 2, i));
  for (const o of outputs) parts.push(encodeField(12, 2, o));
  return Buffer.concat(parts);
}

function makeModelProto(graph) {
  // ModelProto: field 1 = ir_version (int64), field 2 = opset_import,
  //             field 7 = graph
  const opsetImport = encodeField(2, 0, 13); // OperatorSetIdProto field 2 = version
  return Buffer.concat([
    encodeField(1, 0, 7), // ir_version = 7
    encodeField(2, 2, opsetImport),
    encodeField(7, 2, graph),
  ]);
}

function generateMatMulModel() {
  const FLOAT = 1; // TensorProto.FLOAT

  const inputA = makeValueInfoProto('a', FLOAT, [3, 4]);
  const inputB = makeValueInfoProto('b', FLOAT, [4, 3]);
  const outputC = makeValueInfoProto('c', FLOAT, [3, 3]);

  const matmulNode = makeNodeProto(['a', 'b'], ['c'], 'MatMul');

  const graph = makeGraphProto('matmul_graph', [matmulNode], [inputA, inputB], [outputC]);
  return makeModelProto(graph);
}

// ---------- main ----------

const outputPath = process.argv[2] || path.join(__dirname, '..', 'models', 'test_matmul.onnx');
const outputDir = path.dirname(outputPath);

if (!fs.existsSync(outputDir)) {
  fs.mkdirSync(outputDir, { recursive: true });
}

const modelBuffer = generateMatMulModel();
fs.writeFileSync(outputPath, modelBuffer);
console.log(`Test model written to ${outputPath} (${modelBuffer.length} bytes)`);
