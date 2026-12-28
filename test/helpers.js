// Licensed under the MIT License
// https://github.com/craigahobbs/picoocr/blob/main/LICENSE

// The tests' shared helpers

import {mkdtempSync, readFileSync, rmSync, writeFileSync} from 'node:fs';
import {Buffer} from 'node:buffer';
import {execFile} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {join} from 'node:path';
import process from 'node:process';
import {tmpdir} from 'node:os';


// A deterministic pseudo-random number generator (0 to 1)
export function random(seed) {
    let state = seed;
    return () => {
        state = (state * 1103515245 + 12345) % 2147483648;
        return state / 2147483648;
    };
}


// Integers packed as picoocr_train/quant.py packs them - unsigned (q + limit), bits bits each, little-endian bit by bit
export function packIntegers(integers, bits) {
    const limit = (1 << (bits - 1)) - 1;
    const bytes = new Uint8Array(Math.ceil((integers.length * bits) / 8));
    let bit = 0;
    for (const integer of integers) {
        const unsigned = integer + limit;
        for (let bitIndex = 0; bitIndex < bits; bitIndex++, bit++) {
            bytes[bit >> 3] |= ((unsigned >> bitIndex) & 1) << (bit & 7);
        }
    }
    return bytes;
}


// A model module of tensors {name: {shape}} - each weight random integers of bits bits with a scale per output channel,
// packed, and each bias float32 - as picoocr_train.export writes it; and its integers and scales {name: {integers,
// scales}} (the test's - the loader ignores them)
export function makeModule(layers, tensors, alphabet = ['a', 'b'], seed = 1, bits = 5) {
    const next = random(seed);
    const limit = (1 << (bits - 1)) - 1;
    const parts = [];
    const entries = [];
    const values = {};
    let offset = 0;
    const append = (bytes) => {
        const padding = (4 - (offset % 4)) % 4;
        parts.push(new Uint8Array(padding), bytes);
        offset += padding;
        const start = offset;
        offset += bytes.length;
        return start;
    };
    for (const [name, {shape}] of Object.entries(tensors)) {
        const size = shape.reduce((product, dim) => product * dim, 1);
        const integers = Array.from({'length': size}, () => Math.floor(next() * (2 * limit + 1)) - limit);
        const scales = Float32Array.from({'length': shape[0]}, () => 0.01 + next() * 0.02);
        const bias = Float32Array.from({'length': shape[0]}, () => next() - 0.5);
        const weightOffset = append(packIntegers(integers, bits));
        const scaleOffset = append(new Uint8Array(scales.buffer));
        entries.push({'name': `${name}.weight`, shape, 'dtype': 'packed', bits, 'offset': weightOffset, scaleOffset});
        entries.push({'name': `${name}.bias`, 'shape': [shape[0]], 'dtype': 'float32', 'offset': append(new Uint8Array(bias.buffer))});
        values[name] = {integers, scales};
    }
    const bytes = Buffer.concat(parts);
    const manifest = {'version': 1, alphabet, 'height': 4, 'margin': 0, 'stride': 2, layers, 'tensors': entries};
    return {manifest, 'weights': bytes.toString('base64').replace(/.{1,60}/g, '$&\n'), values};
}


// The text line fixture (test/fixtures/line.json) as an RGBA image, flipped
export const fixture = JSON.parse(readFileSync(new URL('fixtures/line.json', import.meta.url), 'utf-8'));

export function fixtureImage(horizontal = false, vertical = false) {
    const {width, height} = fixture;
    const gray = Buffer.from(fixture.gray, 'base64');
    const data = new Uint8ClampedArray(width * height * 4);
    for (let row = 0; row < height; row++) {
        for (let column = 0; column < width; column++) {
            const value = gray[(vertical ? height - 1 - row : row) * width + (horizontal ? width - 1 - column : column)];
            data.fill(value, (row * width + column) * 4, (row * width + column) * 4 + 3);
            data[(row * width + column) * 4 + 3] = 255;
        }
    }
    return {width, height, data};
}


// A model module that reads every line as "x" - each step's class scores 0 (the blank) and 1
export function constantModule() {
    const weights = Buffer.concat([packIntegers(new Array(2 * 32).fill(0), 8), Buffer.from(Float32Array.of(1, 1, 0, 1).buffer)]);
    const tensors = [
        {'name': 'out.weight', 'shape': [2, 32, 1], 'dtype': 'packed', 'bits': 8, 'offset': 0, 'scaleOffset': 64},
        {'name': 'out.bias', 'shape': [2], 'dtype': 'float32', 'offset': 72}
    ];
    const layers = [{'op': 'flatten'}, {'op': 'conv1d', 'name': 'out'}];
    return {'manifest': {'version': 1, 'alphabet': ['x'], 'height': 32, layers, tensors}, 'weights': weights.toString('base64')};
}


// Write a model module to a file, as picoocr_train.export does
export function writeModule(path, {manifest, weights}) {
    writeFileSync(path, `export const manifest = ${JSON.stringify(manifest)};\nexport const weights = ${JSON.stringify(weights)};\n`);
}


// A temporary directory, removed after the test
export function tempDir(context) {
    const dir = mkdtempSync(join(tmpdir(), 'picoocr-'));
    context.after(() => rmSync(dir, {'recursive': true}));
    return dir;
}


// What a test's code writes with console.log - the lines, as they're written
export function logged(context) {
    const lines = [];
    context.mock.method(console, 'log', (line) => {
        lines.push(line);
    });
    return lines;
}


// Run a tool's command line (tools/<tool> - a process of its own) - its exit status and output
export function runTool(tool, args) {
    const path = fileURLToPath(new URL(`../tools/${tool}`, import.meta.url));
    return new Promise((resolve) => {
        execFile(process.execPath, [path, ...args], (error, stdout, stderr) => {
            resolve({'status': error === null ? 0 : error.code, stdout, stderr});
        });
    });
}
