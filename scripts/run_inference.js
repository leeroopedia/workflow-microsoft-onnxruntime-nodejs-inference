#!/usr/bin/env node

/**
 * Run ONNX model inference from the command line.
 *
 * Usage:
 *   node scripts/run_inference.js                          # uses config/default.json
 *   node scripts/run_inference.js --model ./my_model.onnx  # custom model
 *   node scripts/run_inference.js --config ./my_config.json
 *   node scripts/run_inference.js --help
 */

'use strict';

const fs = require('fs');
const path = require('path');
const { createSession } = require('../src/session/session_factory');
const { buildTensor, buildFeedDict } = require('../src/tensors/tensor_builder');
const { runInference } = require('../src/inference/predictor');

function parseArgs(argv) {
  const args = { config: null, model: null, threads: null };
  for (let i = 2; i < argv.length; i++) {
    switch (argv[i]) {
      case '--help':
      case '-h':
        console.log(`
ONNX Runtime Node.js Inference Runner

Usage:
  node scripts/run_inference.js [options]

Options:
  --config <path>   Path to a JSON config file (default: config/default.json)
  --model <path>    Path to an ONNX model file (overrides config)
  --threads <n>     Number of intra-op threads (overrides config)
  -h, --help        Show this help message
`);
        process.exit(0);
        break;
      case '--config':
        args.config = argv[++i];
        break;
      case '--model':
        args.model = argv[++i];
        break;
      case '--threads':
        args.threads = parseInt(argv[++i], 10);
        break;
      default:
        console.error(`Unknown option: ${argv[i]}`);
        process.exit(1);
    }
  }
  return args;
}

async function main() {
  const args = parseArgs(process.argv);

  // Load config.
  const configPath = args.config || path.join(__dirname, '..', 'config', 'default.json');
  if (!fs.existsSync(configPath)) {
    console.error(`Config file not found: ${configPath}`);
    process.exit(1);
  }
  const config = JSON.parse(fs.readFileSync(configPath, 'utf-8'));

  // Determine model path (CLI flag overrides config).
  const modelPath = args.model || path.resolve(path.dirname(configPath), '..', config.modelPath);

  // Build session options.
  const sessionOptions = { ...config.sessionOptions };
  if (args.threads != null) {
    sessionOptions.intraOpNumThreads = args.threads;
  }

  console.log(`Loading model: ${modelPath}`);
  console.log(`Session options: ${JSON.stringify(sessionOptions)}`);

  // Step 1 – Create inference session.
  const session = await createSession(modelPath, sessionOptions);
  console.log(`Session created. Inputs: [${session.inputNames}], Outputs: [${session.outputNames}]`);

  // Step 2 – Build input tensors from config.
  const tensors = config.inputs.map((inp) => buildTensor(inp.type, inp.data, inp.dims));
  const names = config.inputs.map((inp) => inp.name);
  const feeds = buildFeedDict(names, tensors);
  console.log(`Prepared ${names.length} input tensor(s): ${names.join(', ')}`);

  // Step 3 – Run inference.
  console.log('Running inference...');
  const results = await runInference(session, feeds);

  // Step 4 – Display results.
  console.log('\n=== Inference Results ===');
  for (const [name, output] of Object.entries(results)) {
    console.log(`  Output "${name}":`);
    console.log(`    type : ${output.type}`);
    console.log(`    dims : [${output.dims}]`);
    console.log(`    data : [${Array.from(output.data).slice(0, 20).join(', ')}${output.data.length > 20 ? ', ...' : ''}]`);
  }

  console.log('\nInference completed successfully.');
}

main().catch((err) => {
  console.error('Inference failed:', err.message);
  process.exit(1);
});
