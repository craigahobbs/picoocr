// Licensed under the MIT License
// https://github.com/craigahobbs/picoocr/blob/main/LICENSE

import {constantModule, fixture, fixtureImage, logged, runTool, tempDir, writeModule} from '../helpers.js';
import {strict as assert} from 'node:assert';
import {main} from '../../tools/pagecheck.js';
import test from 'node:test';
import {writeFileSync} from 'node:fs';


// Write a page - an image, its text, and how it was made (picoocr_train.pages)
function writePage(path, {width, height, data}, text, angle) {
    writeFileSync(`${path}.json`, JSON.stringify({width, height, text, 'font': 'Serif', 'size': 40, 'columns': 1, angle}));
    writeFileSync(`${path}.rgba`, data);
}


// Write the pages - the text line fixture, its text right (its words apart), and the line sloping down 2 pixels in 100
// (1.15 degrees), "cat" for "dog" in its text
function writePages(dir) {
    const level = fixtureImage();
    writePage(`${dir}/page0`, level, fixture.text.replace(' brown ', '\n\nbrown  '), 0);
    const {width} = level;
    const height = level.height + 20;
    const data = new Uint8ClampedArray(4 * width * height).fill(255);
    for (let row = 0; row < level.height; row++) {
        for (let column = 0; column < width; column++) {
            const pixel = level.data.subarray(4 * (row * width + column), 4 * (row * width + column + 1));
            data.set(pixel, 4 * ((row + Math.round(0.02 * column)) * width + column));
        }
    }
    writePage(`${dir}/page1`, {width, height, data}, fixture.text.replace('dog', 'cat'), -1.15);
    writeFileSync(`${dir}/page0.png`, '');
}


// The output with its seconds as "N"
const timeless = (output) => output.join('\n').replace(/\d+\.\d s/gu, 'N s').split('\n');

// The pages' lines - the second's slope measured to a twentieth of a degree, and three of the second's 44 characters differ
const PAGE0 = 'page0.json: CER 0.0000, 1 lines, N s (Serif 40px, 1 column(s), angle 0.00 measured 0.00)';
const PAGE1 = 'page1.json: CER 0.0682, 1 lines, N s (Serif 40px, 1 column(s), angle -1.15 measured -1.10)';


test('pagecheck', async (context) => {
    const dir = tempDir(context);
    writePages(dir);
    const output = logged(context);
    await main([dir]);
    assert.deepEqual(timeless(output), [PAGE0, PAGE1, 'total CER 0.0341, N s']);

    // The pages' texts
    output.length = 0;
    await main([dir, '--show']);
    assert.deepEqual(timeless(output), [PAGE0, fixture.text, PAGE1, fixture.text, 'total CER 0.0341, N s']);
});


test('pagecheck, another model, and a reference', async (context) => {
    const dir = tempDir(context);
    writePages(dir);
    const output = logged(context);

    // A model that reads each line as "x" - the "x" of "fox" is all it reads right
    writeModule(`${dir}/constant.js`, constantModule());
    await main([dir, '--model', `${dir}/constant.js`]);
    assert.deepEqual(timeless(output), [
        PAGE0.replace('0.0000', '0.9773'), PAGE1.replace('0.0682', '0.9773'), 'total CER 0.9773, N s'
    ]);

    // As the package's model's reference
    output.length = 0;
    await main([dir, '--reference', `${dir}/constant.js`]);
    const differing = ['    reference CER 0.9773, 1 line(s) read differently', `        ${JSON.stringify(fixture.text)}`];
    assert.deepEqual(timeless(output), [
        PAGE0, ...differing, PAGE1, ...differing, 'total CER 0.0341, N s', 'reference CER 0.9773, 2 of 2 lines read differently'
    ]);

    // A reference that reads the same
    output.length = 0;
    await main([dir, '--model', `${dir}/constant.js`, '--reference', `${dir}/constant.js`]);
    assert.equal(output[1], '    reference CER 0.9773, 0 line(s) read differently');
    assert.equal(output.at(-1), 'reference CER 0.9773, 0 of 2 lines read differently');
});


test('pagecheck, the command line', async (context) => {
    const dir = tempDir(context);
    writePages(dir);
    const {status, stdout, stderr} = await runTool('pagecheck.js', [dir]);
    assert.deepEqual([status, stderr], [0, '']);
    assert.deepEqual(timeless([stdout]), [PAGE0, PAGE1, 'total CER 0.0341, N s', '']);
});
