// Licensed under the MIT License
// https://github.com/craigahobbs/picoocr/blob/main/LICENSE

import {constantModule, fixture, fixtureImage, logged, runTool, tempDir, writeModule} from '../helpers.js';
import {strict as assert} from 'node:assert';
import {createHash} from 'node:crypto';
import {main} from '../../tools/bench.js';
import {manifest} from '../../lib/models/recognizer.js';
import process from 'node:process';
import test from 'node:test';
import {writeFileSync} from 'node:fs';


// Write a page - the text line fixture, at the top left of a white page of a width - its path
function writePage(dir, width = fixture.width) {
    const image = fixtureImage();
    const data = new Uint8ClampedArray(4 * width * image.height).fill(255);
    for (let row = 0; row < image.height; row++) {
        data.set(image.data.subarray(4 * row * image.width, 4 * (row + 1) * image.width), 4 * row * width);
    }
    writeFileSync(`${dir}/page0.json`, JSON.stringify({width, 'height': image.height, 'text': fixture.text}));
    writeFileSync(`${dir}/page0.rgba`, data);
    return `${dir}/page0`;
}


// A clock that ticks at each reading - by the runs' ticks, each run of so many readings
function runClock(context, readings, ticks) {
    let time = 0;
    let count = 0;
    context.mock.method(performance, 'now', () => {
        time += ticks[Math.floor(count / readings)];
        count += 1;
        return time;
    });
}


// A text's hash, as the benchmark writes it
const textLine = (text) => `text sha256 ${createHash('sha256').update(text).digest('hex').slice(0, 16)}`;

// The stages of a page and a line, and the package's network's layers (its max pooling layers together)
const PAGE_STAGES = ['gray', 'skew', 'rotate', 'layout'];
const LAYERS = manifest.layers.map(({name, op}) => name ?? op);


test('bench', async (context) => {
    const path = writePage(tempDir(context));
    const output = logged(context);
    context.after(() => {
        process.execArgv = execArgv;
    });
    const {execArgv} = process;
    process.execArgv = ['--jitless', '--cpu-prof'];

    // Three runs, each stage 30 ms, 10 ms, then 20 ms - the best is reported
    const stages = [...PAGE_STAGES, 'lineInput', ...LAYERS, 'decode'];
    runClock(context, 2 * stages.length, [30, 10, 20]);
    await main([path]);
    const total = 10 * stages.length;
    assert.deepEqual(output, [
        ...[...new Set(stages)].map((stage) => {
            const ms = 10 * stages.filter((other) => other === stage).length;
            return `${stage.padEnd(10)} ${String(ms).padStart(8)} ms  ${(100 * ms / total).toFixed(1).padStart(5)}%`;
        }),
        `total      ${String(total).padStart(8)} ms   (--jitless --cpu-prof)`,
        textLine(fixture.text)
    ]);
});


test('bench, the options', async (context) => {
    const dir = tempDir(context);
    const output = logged(context);

    // A wide page (its skew measured at half its size), read by another model, once
    const path = writePage(dir, 1300);
    writeModule(`${dir}/constant.js`, constantModule());
    runClock(context, 2 * 8, [1]);
    await main([path, '--model', `${dir}/constant.js`, '--runs', '1']);
    assert.deepEqual(output.slice(0, -2), [
        ...PAGE_STAGES, 'lineInput', 'flatten', 'out', 'decode'
    ].map((stage) => `${stage.padEnd(10)}        1 ms   12.5%`));
    assert.match(output.at(-2), /^total {13}8 ms /u);
    assert.equal(output.at(-1), textLine('x'));
});


test('bench, no lines', async (context) => {
    const path = writePage(tempDir(context));
    const output = logged(context);
    await main([path, '--lines', '0', '--runs', '1']);
    assert.deepEqual(output.slice(0, -2).map((line) => line.split(' ')[0]), PAGE_STAGES);
    assert.equal(output.at(-1), textLine(''));
});


test('bench, the command line', async (context) => {
    const {status, stdout, stderr} = await runTool('bench.js', [writePage(tempDir(context)), '--runs', '1']);
    assert.deepEqual([status, stderr], [0, '']);
    const lines = stdout.split('\n');
    assert.match(lines.at(-3), /^total +\d+ ms {3}\(jit\)$/u);
    assert.equal(lines.at(-2), textLine(fixture.text));
});
