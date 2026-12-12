# Benchmarks

Measured on 2026-11-29, just before the **ml_runner 1.4.0** release, against PyTorch 2.13 on the same machine. The raw data is in [`benchmark_results/1.4_results.json`](../benchmark_results/1.4_results.json); older versions are next to it.

## Summary

- **Raspberry Pi 4 and Pi 3:** ml_runner is faster than PyTorch on all ten models. On small and recurrent models the gap is 10x to 65x (PyTorch's per-call overhead dominates); on the big convolution models it is 1.3x to 2.2x with `blas`.
- **x86 desktop:** faster on small, recurrent and dense models (up to 22x on RNNoiseLike) and on SqueezeNetLite. PyTorch is ahead on the two larger CNNs: ResNet18Cifar 14.1 ms vs 12.3 ms (1.1x), AlexNetLite 1.75 ms vs 1.22 ms (1.4x).

Which feature to pick (bold cells in the tables are the fastest per model):

| Device     | Conv and recurrent models                           | Dense-only models (GatedMLP, LeNet300100)                                          |
| :--------- | :-------------------------------------------------- | :--------------------------------------------------------------------------------- |
| x86 (AVX2) | `simd,parallel`; `blas` is as good on ResNet18Cifar | `blas`, else `simd`                                                                |
| Pi 4       | `blas`                                              | `blas` for small layers (LeNet300100), `simd` or default for large ones (GatedMLP) |
| Pi 3       | `blas`                                              | default                                                                            |

Without OpenBLAS on the board, `simd` is the best choice on every device.

The tables below were measured for 2.0. Since then (#36, unreleased), large convs on aarch64 use the crate's own NEON GEMM with weights packed at load, and on the Pis the big conv models are faster with `simd,parallel` than with `blas`: ResNet18Cifar 70 ms vs 94 ms on a Pi 4, 163 ms vs 197 ms on a Pi 3.

![benchmark summary](../img/benchmark_summary.png)

## Results

Median time of one forward pass (batch of 1). "Best ml_runner vs PyTorch" compares the fastest ml_runner feature with PyTorch.

### local (x86, i5-10400)

| Model              | PyTorch | default |        simd |       blas | simd,parallel | Best ml_runner vs PyTorch |
| :----------------- | ------: | ------: | ----------: | ---------: | ------------: | ------------------------: |
| LeNet300100        |   72 µs |   35 µs |       20 µs |   **9 µs** |         23 µs |               8.2x faster |
| LeNet5             |  740 µs |   64 µs |       54 µs |     114 µs |     **53 µs** |              14.0x faster |
| ResNet18Cifar      | 12.3 ms | 23.5 ms |     21.2 ms |    14.5 ms |   **14.1 ms** |               1.1x slower |
| LSTMClassifier     |  645 µs |  474 µs |      362 µs |     468 µs |    **348 µs** |               1.9x faster |
| AlexNetLite        | 1.22 ms | 1.93 ms | **1.75 ms** |    1.87 ms |       1.76 ms |               1.4x slower |
| SqueezeNetLite     | 1.11 ms | 1.01 ms |      788 µs |    1.61 ms |    **778 µs** |               1.4x faster |
| GRUClassifier      | 1.20 ms |  338 µs |  **252 µs** |     345 µs |        253 µs |               4.8x faster |
| ElmanRNNClassifier | 1.08 ms |  257 µs |      184 µs |     252 µs |    **174 µs** |               6.2x faster |
| RNNoiseLike        |  395 µs |   22 µs |   **18 µs** |      29 µs |         19 µs |              22.0x faster |
| GatedMLP           |  838 µs | 1.34 ms |     1.12 ms | **712 µs** |        881 µs |               1.2x faster |

### pi4 (Raspberry Pi 4)

| Model              | PyTorch | default |    simd |        blas | simd,parallel | Best ml_runner vs PyTorch |
| :----------------- | ------: | ------: | ------: | ----------: | ------------: | ------------------------: |
| LeNet300100        | 2.72 ms |  188 µs |  193 µs |  **139 µs** |        190 µs |              19.6x faster |
| LeNet5             | 3.49 ms |  272 µs |  235 µs |      233 µs |    **231 µs** |              15.1x faster |
| ResNet18Cifar      |  118 ms |  164 ms |  166 ms | **93.1 ms** |        113 ms |               1.3x faster |
| LSTMClassifier     | 6.13 ms | 2.77 ms | 2.46 ms | **1.77 ms** |       2.61 ms |               3.5x faster |
| AlexNetLite        | 13.0 ms | 13.5 ms | 12.7 ms | **7.04 ms** |       12.0 ms |               1.8x faster |
| SqueezeNetLite     | 7.87 ms | 5.00 ms | 4.05 ms | **3.50 ms** |       4.16 ms |               2.2x faster |
| GRUClassifier      | 26.0 ms | 2.04 ms | 1.71 ms | **1.25 ms** |       1.77 ms |              20.8x faster |
| ElmanRNNClassifier | 28.6 ms | 1.46 ms | 1.21 ms |  **764 µs** |       1.18 ms |              37.5x faster |
| RNNoiseLike        | 5.19 ms |   99 µs |   82 µs |       86 µs |     **80 µs** |              65.0x faster |
| GatedMLP           | 24.3 ms | 5.22 ms | 5.22 ms |     7.19 ms |   **5.20 ms** |               4.7x faster |

### pi3 (Raspberry Pi 3 B+)

| Model              | PyTorch |     default |       simd |        blas | simd,parallel | Best ml_runner vs PyTorch |
| :----------------- | ------: | ----------: | ---------: | ----------: | ------------: | ------------------------: |
| LeNet300100        | 5.03 ms |  **512 µs** |     895 µs |      629 µs |        847 µs |               9.8x faster |
| LeNet5             | 7.05 ms |      709 µs |     683 µs |  **631 µs** |        691 µs |              11.2x faster |
| ResNet18Cifar      |  238 ms |      382 ms |     379 ms |  **189 ms** |        217 ms |               1.3x faster |
| LSTMClassifier     | 16.4 ms |     6.31 ms |    5.83 ms | **4.28 ms** |       5.81 ms |               3.8x faster |
| AlexNetLite        | 23.3 ms |     29.5 ms |    28.2 ms | **16.2 ms** |       24.6 ms |               1.4x faster |
| SqueezeNetLite     | 15.8 ms |     11.9 ms |    9.76 ms | **9.08 ms** |       9.86 ms |               1.7x faster |
| GRUClassifier      | 55.9 ms |     4.66 ms |    4.22 ms | **3.16 ms** |       4.28 ms |              17.7x faster |
| ElmanRNNClassifier | 76.1 ms |     3.39 ms |    2.80 ms | **2.03 ms** |       2.99 ms |              37.4x faster |
| RNNoiseLike        | 10.7 ms |      249 µs | **199 µs** |      229 µs |        203 µs |              53.8x faster |
| GatedMLP           | 41.9 ms | **9.27 ms** |    9.32 ms |     13.0 ms |       9.33 ms |               4.5x faster |

The NEON dense kernel was retuned after this run, and that version is in 1.4.0, so the released crate is faster than these numbers on some dense models on the Pis: LeNet300100 with `simd` on the Pi 3 takes about 540 µs rather than 895 µs. The tables will be refreshed with the next release.

![benchmark results](../img/benchmark_result_times.png)

![rust speedup](../img/benchmark_rust_speedup.png)

## Machines

| Device  | Hardware                | CPU                                                                  |  RAM  | OS                                          | PyTorch threads |
| :-----: | :---------------------- | :------------------------------------------------------------------- | :---: | :------------------------------------------ | :-------------: |
| `local` | Desktop PC              | Intel Core i5-10400 (x86_64, 6 cores / 12 threads, 2.9 GHz, AVX2)    | 16 GB | Ubuntu 22.04 under WSL2 (Windows)           |        6        |
|  `pi4`  | Raspberry Pi 4 Model B  | Broadcom BCM2711, 4x Cortex-A72 (aarch64, 1.8 GHz, NEON)             | 4 GB  | Raspberry Pi OS 64-bit (Debian 12 bookworm) |        4        |
|  `pi3`  | Raspberry Pi 3 Model B+ | Broadcom BCM2837B0, 4x Cortex-A53 (aarch64, in-order, 1.4 GHz, NEON) | 1 GB  | Raspberry Pi OS 64-bit (Debian 11 bullseye) |        4        |

## Methodology

- **What is timed:** one forward pass, from inputs in memory to outputs in memory. Model loading and input generation are outside the timed region. Inputs are uniform random in [-1, 1], with a fixed seed.
- **Runs:** 100 iterations per model and backend; the first 10 are warm-up and discarded. The tables report the median of the remaining 90.
- **PyTorch:** the same `nn.Module` in `eval()` mode under `torch.no_grad()`, with its default intra-op thread count (6 on the desktop, 4 on the Pis).
- **ml_runner:** the crate's benchmark binary (`src/main.rs`), built with `cargo run -r` (fat LTO, one codegen unit) and `-C target-cpu=native` on each machine. `parallel` uses up to 4 threads; `blas` uses the system OpenBLAS with its default thread count.

## Reproducing

```sh
poetry install
poetry run python benchmark.py                                   # every model, locally and on the configured SSH devices
poetry run python benchmark.py --config my_config.json           # another config file
poetry run python benchmark.py --print-result results.json       # print a saved run as markdown
```

Settings (iterations, seed, Rust features, SSH devices) are in [`benchmark_config.json`](../benchmark_config.json). For each model the script exports it to ONNX and to the ml_runner JSON format, times PyTorch, then runs the Rust binary for each feature set, locally and on each device (the project is rsync'd there first).

## Models

All of them except RNNoiseLike are small classifiers with 10 output classes, picked to exercise different operator mixes at very different compute budgets.

|       Model        |     Family      |         Input          | Parameters | Operators exercised                                             |
| :----------------: | :-------------: | :--------------------: | :--------: | :-------------------------------------------------------------- |
|    LeNet300100     | Fully connected | 784 (flattened 28x28)  |   ~267 K   | Linear, ReLU                                                    |
|       LeNet5       |    Small CNN    |        1x32x32         |   ~62 K    | Conv2d (5x5), MaxPool2d, Linear, ReLU                           |
|   ResNet18Cifar    |  Residual CNN   |        3x32x32         |  ~15.4 M   | Conv2d (3x3, 1x1, 4x4), BatchNorm2d, residual add, ReLU, Linear |
|   LSTMClassifier   |    Recurrent    | 20 steps x 64 features |   ~233 K   | 2-layer LSTM, Linear, multiple onnx layers                      |
|    AlexNetLite     |  Mid-size CNN   |        3x64x64         |  ~1.03 M   | Conv2d (7x7, 5x5, 3x3), MaxPool2d, Linear, ReLU                 |
|   SqueezeNetLite   |   Compact CNN   |        3x64x64         |   ~123 K   | Conv2d (3x3, 1x1), MaxPool2d, Concat, AvgPool2d, ReLU           |
|   GRUClassifier    |    Recurrent    | 20 steps x 64 features |   ~175 K   | 2-layer GRU, Linear, Softmax                                    |
| ElmanRNNClassifier |    Recurrent    | 50 steps x 32 features |   ~55 K    | 2-layer RNN (tanh), Linear                                      |
|    RNNoiseLike     | Audio denoising | 1 frame x 42 features  |   ~88 K    | GRU, Concat, Reshape, Linear, Tanh, Sigmoid                     |
|      GatedMLP      | Fully connected |          512           |  ~5.26 M   | Linear, Sigmoid, elementwise Mul                                |

### Model descriptions

<details>
<summary><b>LeNet300100</b></summary>

The classic fully connected baseline from LeCun et al. (1998): three Linear layers over a flattened 28x28 image (784 -> 300 -> 100 -> 10) with ReLU in between. It is the dense-only reference the original LeNet-5 paper compared its convolutional design against. It is the cheapest model here and mostly measures raw matrix-vector/matrix-multiply speed and per-call overhead.

</details>

<details>
<summary><b>LeNet5</b></summary>

The convolutional counterpart from the same paper: two Conv2d (5x5) + ReLU + MaxPool2d (2x2) stages over a 32x32 single-channel input (32x32 -> 28x28 -> 14x14 -> 10x10 -> 5x5, with 6 then 16 channels), followed by three Linear layers (400 -> 120 -> 84 -> 10). It is a small, convolution-dominated workload with tiny channel counts.

</details>

<details>
<summary><b>ResNet18Cifar</b></summary>

ResNet-18 (He et al., 2015) keeping the original structure of 8 BasicBlocks (2 per stage, 4 stages, channels 64/128/256/512). Each block has two 3x3 conv + BatchNorm layers and a residual add, with a 1x1 conv + BatchNorm shortcut when the stride or channel count changes. Two adaptations are made for benchmarking:
- The ImageNet 7x7 stem + max-pool is replaced by a plain 3x3 conv stem, so it stays practical on 32x32 CIFAR-style inputs.
- The final global average pool is replaced by a kernel-matched 4x4 Conv2d (4x4 feature map -> 1x1), so the whole model only uses Conv2d, BatchNorm2d, ReLU, elementwise add and Linear, which are the operators the Rust runner supports.

It is by far the heaviest model here and stresses convolution throughput, memory traffic and batch-norm handling.

</details>

<details>
<summary><b>LSTMClassifier</b></summary>

A 2-layer LSTM (Hochreiter & Schmidhuber, 1997) with hidden size 128, run over a synthetic sequence of 20 steps with 64 continuous features per step (no embedding lookup), followed by a Linear head (128 -> 10) on the final time step's output. The input layout is `(seq_len, batch, input_size)`, the default of `nn.LSTM`. It tests recurrent execution: many small, sequentially dependent matrix multiplications plus gate activations.

</details>

<details>
<summary><b>AlexNetLite</b></summary>

An AlexNet-style (Krizhevsky et al., 2012) network: 5 Conv2d + ReLU layers (7x7 stride 2, 5x5, then three 3x3), with MaxPool2d (3x3, stride 2) after the 1st, 2nd and 5th, feeding 3 Linear layers (864 -> 512 -> 256 -> 10). It is scaled down to a 64x64 input (instead of 224x224) with narrower channels so that repeated forward passes stay quick, especially on a Raspberry Pi. Local Response Normalization from the original is dropped, as in most modern reimplementations, since minimal inference engines rarely support it. It sits between LeNet5 and ResNet18Cifar in compute and uses larger kernels and strided convolutions.

</details>

<details>
<summary><b>SqueezeNetLite</b></summary>

A SqueezeNet 1.1-style network (Iandola et al., 2016): a strided 3x3 conv stem and MaxPool2d, then four Fire modules (a 1x1 "squeeze" conv feeding parallel 1x1 and 3x3 "expand" convs whose outputs are concatenated along channels), with a MaxPool2d after the second. There is no Linear layer: a 1x1 conv maps to 10 classes and a 7x7 AvgPool2d does the global average pool. It runs on a 64x64 input with the original 1.1 channel widths for those Fire modules. It covers channel-wise Concat and AvgPool on top of many cheap 1x1 convolutions.

</details>

<details>
<summary><b>GRUClassifier</b></summary>

The GRU (Cho et al., 2014) counterpart of LSTMClassifier: a 2-layer GRU with hidden size 128 over 20 steps of 64 features, with a Linear head and a Softmax on the last time step. It has three gates per step instead of four, so it should be a bit cheaper than the LSTM.

</details>

<details>
<summary><b>ElmanRNNClassifier</b></summary>

A 2-layer Elman RNN (Elman, 1990; `nn.RNN` with tanh) with hidden size 128 over 50 steps of 32 features, followed by a Linear head on the last time step. Each step is a single gate, so the sequence is longer to keep the workload meaningful. It is the most sequential and least compute-bound of the recurrent models.

</details>

<details>
<summary><b>RNNoiseLike</b></summary>

The topology of RNNoise (Valin, 2018), a real-time speech denoiser. A tanh Dense layer over 42 audio features feeds three stacked GRUs (VAD 24, noise 48, denoise 96), where each later GRU reads the concatenation of earlier outputs and the input, and a sigmoid Dense layer outputs 22 band gains. As in deployment it processes one 10 ms frame per call, so this measures per-frame latency (the GRU state starts from zero each call). Differences from the original: `nn.GRU`'s tanh replaces its ReLU GRU activation, and only the gains are returned, not the VAD output.

</details>

<details>
<summary><b>GatedMLP</b></summary>

Three Gated Linear Unit blocks (Dauphin et al., 2017) of width 1024 over a 512-feature input, followed by a Linear head. Each block computes `Linear_a(x) * sigmoid(Linear_b(x))`. It is a dense, matrix-vector-heavy workload like LeNet300100 but much larger, and it covers Sigmoid and elementwise Mul between two activations.

</details>

> Parameter counts are for the learnable weights and biases (BatchNorm running statistics excluded) and are rounded.
