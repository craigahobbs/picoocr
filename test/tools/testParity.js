// Licensed under the MIT License
// https://github.com/craigahobbs/picoocr/blob/main/LICENSE

import {constantModule, logged, runTool, tempDir, writeModule} from '../helpers.js';
import {strict as assert} from 'node:assert';
import {main} from '../../tools/parity.js';
import process from 'node:process';
import test from 'node:test';
import {writeFileSync} from 'node:fs';


// Write the model and the parity data - a blank page's line input (32 by 32, and margins of 48: all paper), and a line of
// three steps read as "x" - changed by change(parity) - the arguments
function writeFiles(dir, change = null) {
    const parity = {
        'page': {'width': 40, 'height': 40, 'data': new Array(40 * 40).fill(200)},
        'boxes': [{'box': [10, 10, 20, 20], 'line': new Array(128 * 32).fill(0)}],
        'lines': [{'width': 3, 'data': new Array(3 * 32).fill(0.5), 'scores': [0, 0, 0, 1, 1, 1], 'text': 'x'}]
    };
    change?.(parity);
    writeModule(`${dir}/recognizer.js`, constantModule());
    writeFileSync(`${dir}/parity.json`, JSON.stringify(parity));
    return [`${dir}/recognizer.js`, `${dir}/parity.json`];
}


// Run the check - its output and exit status
async function check(context, change) {
    const output = logged(context);
    try {
        await main(writeFiles(tempDir(context), change));
        return [output, process.exitCode];
    } finally {
        process.exitCode = undefined;
    }
}


test('parity, the same', async (context) => {
    assert.deepEqual(await check(context), [
        ['lineInput [10,10,20,20]: max difference 0', 'forward "x": max score difference 0.00e+0', 'parity OK'], 0
    ]);
});


test('parity, scores as close as they need be', async (context) => {
    const [output, status] = await check(context, ({lines}) => {
        lines[0].scores[4] = 1 - 2 ** -10;
    });
    assert.deepEqual(output.slice(1), ['forward "x": max score difference 9.77e-4', 'parity OK']);
    assert.equal(status, 0);
});


test('parity, a line input that differs', async (context) => {
    const [output, status] = await check(context, ({boxes}) => {
        boxes[0].line[100] = 0.25;
    });
    assert.deepEqual(output, [
        'lineInput [10,10,20,20]: max difference 0.25', 'forward "x": max score difference 0.00e+0', 'parity FAILED'
    ]);
    assert.equal(status, 1);
});


test('parity, scores that differ', async (context) => {
    const [output, status] = await check(context, ({lines}) => {
        lines[0].scores[4] = 1.125;
    });
    assert.deepEqual(output.slice(1), ['forward "x": max score difference 1.25e-1', 'parity FAILED']);
    assert.equal(status, 1);
});


test('parity, another count of scores, and another text', async (context) => {
    const [output, status] = await check(context, ({lines}) => {
        lines[0].scores.pop();
    });
    assert.deepEqual(output.slice(1), ['forward "x": max score difference Infinity', 'parity FAILED']);
    assert.equal(status, 1);
    const [textOutput, textStatus] = await check(context, ({lines}) => {
        lines[0].text = 'y';
    });
    assert.deepEqual(textOutput.slice(1), ['forward "x": max score difference 0.00e+0', 'parity FAILED']);
    assert.equal(textStatus, 1);
});


test('parity, the command line', async (context) => {
    const stdout = 'lineInput [10,10,20,20]: max difference 0\nforward "x": max score difference 0.00e+0\n';
    const dir = tempDir(context);
    assert.deepEqual(await runTool('parity.js', writeFiles(dir)), {'status': 0, 'stdout': `${stdout}parity OK\n`, 'stderr': ''});
    const args = writeFiles(dir, ({lines}) => {
        lines[0].text = 'y';
    });
    assert.deepEqual(await runTool('parity.js', args), {'status': 1, 'stdout': `${stdout}parity FAILED\n`, 'stderr': ''});
});
