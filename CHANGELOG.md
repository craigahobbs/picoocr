# Changelog

## 1.0.2 (2026-12-28)

- [d63ad97](https://github.com/craigahobbs/picoocr/commit/d63ad97) - remove c8 - make cover uses Node's built-in test coverage \(javascript-build\); test a title and a wider caption across the columns

- [36116d1](https://github.com/craigahobbs/picoocr/commit/36116d1) - the training's numpy 2.5.5 and torch 2.15.0; the project follows Responsible Maintenance - the README's badge and CLAUDE.md's section; CLAUDE.md reads the build skill for dependencies, optimizing, simplifying, and releases too

- [963c65e](https://github.com/craigahobbs/picoocr/commit/963c65e) - simple-esm-lint 1.0

## 1.0.1 (2026-12-15)

- [903cdd8](https://github.com/craigahobbs/picoocr/commit/903cdd8) - PicoOCR 1.0.1 - the package is linted with simple-lint; the eslint dev dependencies are removed

- [5abfa81](https://github.com/craigahobbs/picoocr/commit/5abfa81) - lint with simple-lint - the makefile stub no longer downloads eslint.config.js, and the eslint dev dependencies are replaced with simple-esm-lint

- [374b16b](https://github.com/craigahobbs/picoocr/commit/374b16b) - PicoOCR - make commit skips the training's gate on Windows without a FriBiDi DLL on the PATH \(an MSYS terminal\), with a notice

- [605f032](https://github.com/craigahobbs/picoocr/commit/605f032) - PicoOCR - the training's tests pass on Windows \(its path separators\); the README and CLAUDE.md document FriBiDi on Windows

- [2b0591b](https://github.com/craigahobbs/picoocr/commit/2b0591b) - The README links PicoRead, to try PicoOCR

- [98e0b4d](https://github.com/craigahobbs/picoocr/commit/98e0b4d) - PicoOCR - the README and CLAUDE.md document FriBiDi on macOS \(Pillow's Raqm layout loads it at runtime\)

- [8a9d4ff](https://github.com/craigahobbs/picoocr/commit/8a9d4ff) - PicoOCR 1.0.0 - the README and DESIGN.md document the orientation detection \(the orient option and the result's orientation\)

- [bf2aa5b](https://github.com/craigahobbs/picoocr/commit/bf2aa5b) - PicoOCR - text recognition in pure JavaScript
