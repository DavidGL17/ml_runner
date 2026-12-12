# Version compatibility

The Python exporter (`ml-runner-exporter` on PyPI) and the Rust crate (`ml_runner` on crates.io) are versioned separately, but they share the JSON model format, so a model has to be exported and run with matching versions. Use the pairs below: each row lists versions released together.

| ml-runner-exporter (PyPI) | ml_runner (crates.io) |  Released  | Format version | Format changes                                                                                       |
| :-----------------------: | :-------------------: | :--------: | :------------: | :--------------------------------------------------------------------------------------------------- |
|           1.3.0           |         2.0.0         | 2026-12-11 |       2        | `format_version` field; per-side conv `pads` for asymmetric padding                                  |
|           1.2.0           |         1.4.0         | 2026-11-30 |  1 (no field)  | Weights, biases and constants written as base64 `f32` strings; activations fused into dense/conv/add |
|       1.1.0, 1.1.1        |         1.3.0         | 2026-10-20 |       —        | New layers: AvgPool, Mul, Reshape                                                                    |
|           1.0.0           |     1.1.0, 1.2.0      | 2026-10-11 |       —        | First published versions                                                                             |

## Format version

From exporter 1.3.0 on, every model carries a top-level `format_version` number, and the crate exposes the newest one it reads as `ml_runner::FORMAT_VERSION`. `Model::from_json` (and `validate_shapes`) reject a model whose version is newer with `Error::UnsupportedFormat`, so a model that needs features the crate doesn't have fails loudly instead of running with those fields ignored. A model without the field counts as version 1 and still loads. The version goes up whenever the exporter starts writing something an older crate would misread or ignore.

| Version | First exporter | First crate  | What it added                                                                                                                                                                 |
| :-----: | :------------: | :----------: | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
|    1    |     1.2.0      |    1.4.0     | Base64 `f32` arrays (written without the field)                                                                                                                               |
|    2    |     1.3.0      |    2.0.0     | `format_version` itself; conv2d `pads`                                                                                                                                        |
|    3    |  next release  | next release | conv2d `group` (grouped / depthwise convs); `batch_norm` layer; packed GRU/LSTM weights; recurrent `direction` (reverse, bidirectional); initial-state inputs on RNN and LSTM |

## Known breaks

- **Crate 1.4.0 and later reject models exported before exporter 1.2.0.** Those models store weights as JSON number lists. Re-export them with the current exporter.
- **Crates older than 1.4.0 can't read models from exporter 1.2.0 or later**, because they don't understand base64 weights.
- **Crate 1.4.0 silently ignores conv `pads` from exporter 1.3.0.** Exporter 1.3.0 writes asymmetric convolution padding as a per-side `pads` field. Crate 1.4.0 doesn't know it, so it runs such a model with the wrong padding and **returns wrong outputs without an error** (models with symmetric padding are not affected). Crate 1.4.0 predates the format version check, so it can't detect this: run exporter 1.3.0 models with crate 2.0.0 or later. From 2.0.0 on, the crate rejects models from a newer exporter that changes the format.
- **Format 3 models need the next crate release.** The next exporter writes every model in format 3, which adds grouped and depthwise convs, the `batch_norm` layer, GRU and LSTM weights packed into one matrix per layer, and bidirectional and reverse recurrent layers. Crate 2.0.0 rejects these models with `Error::UnsupportedFormat`. The next crate still loads format 1 and 2 models, including their per-gate GRU and LSTM weights.
- **Crate 2.0.0 changes the error type.** `Model::from_json`, `validate_shapes`, `forward` and `forward_profiled` return `ml_runner::Error` instead of `String` (or `serde_json::Error` for `from_json`). Code that only prints the error, or uses `?` into `Box<dyn Error>`, keeps working; code that stored it in a `String` needs `.to_string()`. Passing an input of the wrong shape to `forward` returns `Error::InputShape` instead of panicking. Models from exporter 1.2.0 still load in 2.0.0.
