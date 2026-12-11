# Version compatibility

The Python exporter (`ml-runner-exporter` on PyPI) and the Rust crate
(`ml_runner` on crates.io) are versioned separately, but they share the JSON
model format, so a model has to be exported and run with matching versions.
Use the pairs below: each row lists versions released together.

| ml-runner-exporter (PyPI) | ml_runner (crates.io) | Released   | Format version | Format changes                                                                                       |
| :-----------------------: | :-------------------: | :--------: | :------------: | :--------------------------------------------------------------------------------------------------- |
|           1.2.0           |         1.4.0         | 2026-11-30 | 1 (no field)   | Weights, biases and constants written as base64 `f32` strings; activations fused into dense/conv/add |
|       1.1.0, 1.1.1        |         1.3.0         | 2026-10-20 |       —        | New layers: AvgPool, Mul, Reshape                                                                    |
|           1.0.0           |      1.1.0, 1.2.0     | 2026-10-11 |       —        | First published versions                                                                             |

## Format version

From exporter 1.3.0 on, every model carries a top-level `format_version`
number, and the crate exposes the newest one it reads as
`ml_runner::FORMAT_VERSION`. `Model::from_json` (and `validate_shapes`)
reject a model whose version is newer with `Error::UnsupportedFormat`, so a
model that needs features the crate doesn't have fails loudly instead of
running with those fields ignored. A model without the field counts as
version 1 and still loads. The version goes up whenever the exporter starts
writing something an older crate would misread or ignore.

| Version | First exporter | First crate | What it added                                 |
| :-----: | :------------: | :---------: | :-------------------------------------------- |
|    1    |     1.2.0      |    1.4.0    | Base64 `f32` arrays (written without the field) |
|    2    |     1.3.0      |    2.0.0    | `format_version` itself; conv2d `pads`         |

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
  alongside that exporter. Crate 1.4.0 predates the format version check, so
  it can't detect this; crates from 2.0.0 on will reject models from any
  newer exporter that changes the format.
- **The crate's next release is 2.0.0 and changes its error type.**
  `Model::from_json`, `validate_shapes`, `forward` and `forward_profiled`
  return `ml_runner::Error` instead of `String` (or `serde_json::Error` for
  `from_json`). Code that only prints the error, or uses `?` into
  `Box<dyn Error>`, keeps working. Code that stored it in a `String` needs
  `.to_string()`. Passing an input of the wrong shape to `forward` now
  returns `Error::InputShape` instead of panicking. The JSON format does not
  change because of this.
