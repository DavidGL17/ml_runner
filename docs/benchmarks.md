# Benchmarks

Measured on 2026-12-13 for **ml_runner 2.1.0**, against PyTorch 2.13 on the same machine and, on the x86 desktop, against [tract](https://github.com/sonos/tract) 0.23.11 and [ONNX Runtime](https://onnxruntime.ai) 1.30.0. The Pi results are from master at 5067fd0; the desktop results were rerun with tract and ONNX Runtime on master at 217ce66 (same crate code). The raw data is in [`benchmark_results/2.1_results.json`](../benchmark_results/2.1_results.json); older versions are next to it.

## Summary

- **Raspberry Pi 4 and Pi 3:** ml_runner is faster than PyTorch on all ten models. On small and recurrent models the gap is 10x to 65x (PyTorch's per-call overhead dominates); on the big convolution models it is 1.4x to 2.1x, with `simd,parallel` on ResNet18Cifar and `blas` on the others.
- **x86 desktop:** faster than PyTorch on small, recurrent and dense models (up to 17.7x on RNNoiseLike) and on SqueezeNetLite. PyTorch is ahead on the two larger CNNs: ResNet18Cifar 14.2 ms vs 12.2 ms (1.2x), AlexNetLite 1.67 ms vs 985 µs (1.7x).
- **Against tract and ONNX Runtime (x86 only):** these comparisons are much closer than the PyTorch one, because all three are timed from Rust with no Python overhead. ml_runner is fastest on the small recurrent and dense models (RNNoiseLike 18 µs vs 26 µs for tract, ElmanRNNClassifier 159 µs vs 260 µs, LeNet300100 8.8 µs vs 14 µs for ONNX Runtime), and on par on GRUClassifier and GatedMLP. ONNX Runtime is clearly faster on convolution models, especially with 4 threads: 2.4x on ResNet18Cifar, 5.7x on SqueezeNetLite and 6.7x on AlexNetLite. Single-threaded, ml_runner's `simd` build and tract are within 1.7x of each other on every model, each ahead on about half of them.

Which feature to pick (bold cells in the tables are the fastest per model):

| Device     | Conv and recurrent models                               | Dense-only models (GatedMLP, LeNet300100)                                                  |
| :--------- | :------------------------------------------------------ | :----------------------------------------------------------------------------------------- |
| x86 (AVX2) | `simd,parallel` or `simd`; `blas` on LSTM and GRU       | `blas`, else `simd`                                                                        |
| Pi 4       | `blas`; `simd,parallel` for large convs (ResNet18Cifar) | `blas` for small layers (LeNet300100), `simd` or `simd,parallel` for large ones (GatedMLP) |
| Pi 3       | `blas`; `simd,parallel` for large convs (ResNet18Cifar) | default                                                                                    |

Without OpenBLAS on the board, `simd` is the best choice on every device, and `simd,parallel` for large convolution models.

![benchmark summary](../img/benchmark_summary.png)

## Results

Median time of one forward pass (batch of 1). "Best ml_runner vs PyTorch" compares the fastest ml_runner feature with PyTorch.

### local (x86, i5-10400)

The tract and ONNX Runtime columns were measured in the same run as the ml_runner columns. Bold cells are the fastest ml_runner feature and the fastest other runtime. "Best ml_runner vs best other" compares those two.

| Model              | PyTorch | default |        simd |        blas | simd,parallel |      tract | ORT 1 thread | ORT 4 threads | Best ml_runner vs PyTorch | Best ml_runner vs best other |
| :----------------- | ------: | ------: | ----------: | ----------: | ------------: | ---------: | -----------: | ------------: | ------------------------: | ---------------------------: |
| LeNet300100        |   69 µs |   34 µs |       20 µs |  **8.8 µs** |         22 µs |      25 µs |        24 µs |     **14 µs** |               7.8x faster |                  1.6x faster |
| LeNet5             |  656 µs |   63 µs |       54 µs |      116 µs |     **53 µs** |      51 µs |        30 µs |     **28 µs** |              12.3x faster |                  1.9x slower |
| ResNet18Cifar      | 12.2 ms | 21.1 ms |     21.1 ms | **14.2 ms** |       14.3 ms |    18.4 ms |      12.5 ms |   **5.98 ms** |               1.2x slower |                  2.4x slower |
| LSTMClassifier     |  457 µs |  459 µs |      343 µs |  **255 µs** |        332 µs |     363 µs |       250 µs |    **165 µs** |               1.8x faster |                  1.5x slower |
| AlexNetLite        |  985 µs | 1.84 ms | **1.67 ms** |     1.80 ms |       1.74 ms |    1.27 ms |       738 µs |    **248 µs** |               1.7x slower |                  6.7x slower |
| SqueezeNetLite     | 1.01 ms |  946 µs |      757 µs |     1.55 ms |    **743 µs** |     687 µs |       256 µs |    **131 µs** |               1.4x faster |                  5.7x slower |
| GRUClassifier      | 1.02 ms |  322 µs |      235 µs |  **186 µs** |        247 µs | **193 µs** |       213 µs |        248 µs |               5.5x faster |                  1.0x faster |
| ElmanRNNClassifier |  904 µs |  248 µs |  **159 µs** |      468 µs |        174 µs | **260 µs** |       270 µs |        399 µs |               5.7x faster |                  1.6x faster |
| RNNoiseLike        |  312 µs |   21 µs |       18 µs |       32 µs |     **18 µs** |  **26 µs** |        30 µs |         32 µs |              17.7x faster |                  1.5x faster |
| GatedMLP           |  654 µs | 1.24 ms |      965 µs |  **547 µs** |        947 µs |    1.13 ms |      1.03 ms |    **606 µs** |               1.2x faster |                  1.1x faster |

### pi4 (Raspberry Pi 4)

| Model              | PyTorch | default |    simd |        blas | simd,parallel | Best ml_runner vs PyTorch |
| :----------------- | ------: | ------: | ------: | ----------: | ------------: | ------------------------: |
| LeNet300100        | 2.64 ms |  202 µs |  175 µs |  **146 µs** |        185 µs |              18.1x faster |
| LeNet5             | 3.38 ms |  267 µs |  249 µs |  **235 µs** |        255 µs |              14.4x faster |
| ResNet18Cifar      |  122 ms |  133 ms |  133 ms |     95.0 ms |   **70.4 ms** |               1.7x faster |
| LSTMClassifier     | 6.06 ms | 2.78 ms | 2.42 ms | **1.48 ms** |       2.45 ms |               4.1x faster |
| AlexNetLite        | 12.5 ms | 12.0 ms | 11.5 ms | **7.00 ms** |       7.71 ms |               1.8x faster |
| SqueezeNetLite     | 7.39 ms | 4.77 ms | 4.17 ms | **3.46 ms** |       4.21 ms |               2.1x faster |
| GRUClassifier      | 26.5 ms | 1.99 ms | 1.73 ms |  **948 µs** |       1.74 ms |              28.0x faster |
| ElmanRNNClassifier | 27.3 ms | 1.47 ms | 1.22 ms |  **781 µs** |       1.22 ms |              34.9x faster |
| RNNoiseLike        | 5.00 ms |  102 µs |   87 µs |   **77 µs** |         87 µs |              65.3x faster |
| GatedMLP           | 23.1 ms | 5.18 ms | 5.12 ms |     5.98 ms |   **5.10 ms** |               4.5x faster |

### pi3 (Raspberry Pi 3 B+)

| Model              | PyTorch |     default |    simd |        blas | simd,parallel | Best ml_runner vs PyTorch |
| :----------------- | ------: | ----------: | ------: | ----------: | ------------: | ------------------------: |
| LeNet300100        | 4.85 ms |  **468 µs** |  551 µs |     1.16 ms |        500 µs |              10.4x faster |
| LeNet5             | 6.60 ms |      700 µs |  675 µs |  **639 µs** |        653 µs |              10.3x faster |
| ResNet18Cifar      |  237 ms |      270 ms |  272 ms |      201 ms |    **162 ms** |               1.5x faster |
| LSTMClassifier     | 16.4 ms |     6.32 ms | 5.76 ms | **3.43 ms** |       5.78 ms |               4.8x faster |
| AlexNetLite        | 23.4 ms |     25.1 ms | 24.5 ms | **16.4 ms** |       18.0 ms |               1.4x faster |
| SqueezeNetLite     | 15.9 ms |     11.7 ms | 9.55 ms | **9.10 ms** |       9.55 ms |               1.8x faster |
| GRUClassifier      | 56.4 ms |     4.64 ms | 4.23 ms | **2.52 ms** |       4.19 ms |              22.4x faster |
| ElmanRNNClassifier | 77.2 ms |     3.42 ms | 2.83 ms | **2.07 ms** |       2.80 ms |              37.4x faster |
| RNNoiseLike        | 10.8 ms |      252 µs |  209 µs |  **191 µs** |        206 µs |              56.7x faster |
| GatedMLP           | 42.1 ms | **9.29 ms** | 9.36 ms |     13.0 ms |       9.40 ms |               4.5x faster |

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
- **tract and ONNX Runtime (x86 only):** timed from Rust by [`bench_compare`](../bench_compare), on the `.onnx` file the exporter reads, with the same inputs, warm-up and statistics as the ml_runner binary. Their first output is checked against ml_runner's (the largest difference was 1e-7). tract 0.23.11 runs its optimized plan single-threaded, reusing one state across calls, and is built like ml_runner (fat LTO, `-C target-cpu=native`). ONNX Runtime 1.30.0 is the official build shipped in the `onnxruntime` Python package, loaded through the [`ort`](https://github.com/pykeio/ort) crate, with all graph optimizations on, sequential execution and 1 or 4 intra-op threads.
- **ml_runner:** the crate's benchmark binary (`src/main.rs`), built with `cargo run -r` (fat LTO, one codegen unit) and `-C target-cpu=native` on each machine. `parallel` uses up to 4 threads; `blas` uses the system OpenBLAS with its default thread count.

## Reproducing

```sh
poetry install
poetry run python benchmark.py                                   # every model, locally and on the configured SSH devices
poetry run python benchmark.py --config my_config.json           # another config file
poetry run python benchmark.py --print-result results.json       # print a saved run as markdown
```

Settings (iterations, seed, Rust features, SSH devices, and the other runtimes in `other_runtimes`) are in [`benchmark_config.json`](../benchmark_config.json). For each model the script exports it to ONNX and to the ml_runner JSON format, times PyTorch, then runs the Rust binary for each feature set, locally and on each device (the project is rsync'd there first). Locally, it also times tract and ONNX Runtime with `bench_compare` (built on first use; ONNX Runtime is loaded from the `onnxruntime` Python package).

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
