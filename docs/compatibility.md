# Version compatibility

The Python exporter (`ml-runner-exporter` on PyPI) and the Rust crate
(`ml_runner` on crates.io) are versioned separately, but they share the JSON
model format, so a model has to be exported and run with matching versions.
Use the pairs below: each row lists versions released together.

| ml-runner-exporter (PyPI) | ml_runner (crates.io) | Released   | Format changes                                                                                       |
| :-----------------------: | :-------------------: | :--------: | :--------------------------------------------------------------------------------------------------- |
|           1.2.0           |         1.4.0         | 2026-11-30 | Weights, biases and constants written as base64 `f32` strings; activations fused into dense/conv/add |
|       1.1.0, 1.1.1        |         1.3.0         | 2026-10-20 | New layers: AvgPool, Mul, Reshape                                                                    |
|           1.0.0           |      1.1.0, 1.2.0     | 2026-10-11 | First published versions                                                                             |

## Known breaks

- **Crate 1.4.0 and later reject models exported before exporter 1.2.0.**
  Those models store weights as JSON number lists. Re-export them with the
  current exporter.
- **Crates older than 1.4.0 can't read models from exporter 1.2.0 or later**,
  because they don't understand base64 weights.

## Coming in the next release

- The exporter will accept convolutions with asymmetric padding and write
  them with a per-side `pads` field. Crate 1.4.0 ignores fields it doesn't
  know, so it would run such a model with the wrong padding and **return
  wrong outputs without an error**. Models with symmetric padding are not
  affected. Run models that use asymmetric padding with the crate released
  alongside that exporter.
