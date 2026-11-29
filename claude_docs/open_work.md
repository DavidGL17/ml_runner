# Open work

State as of 2026-11-29. Roadmap steps 1–6 are done, step 7 is partly done

## Next performance work, by expected payoff

1. **Conv GEMM on ARM.** On the Pis `blas` is ~1.7x faster than the default
   matrixmultiply path on every conv model (Pi 4 ResNet18Cifar 97 vs 168 ms).
   Options: pre-pack conv weights once at load into the GEMM's panel layout;
   a NEON micro-kernel; Winograd F(2x2, 3x3) for the 3x3 stride-1 convs that
   dominate ResNet18Cifar. Measure on the Pi 4 first; x86 wins have not
   transferred (see the `gemm` crate note in `performance.md`).
2. **Weight quantization (int8).** Would cut GatedMLP's memory traffic 4x,
   which is its bottleneck. Large: touches the exporter, the JSON format and
   every compute layer. Needs a design decision from the owner first.
3. **Exporter-side packed RNN weights** and LSTM initial state from data flow
   (only constant-zero initial states are supported now).
4. **Run independent nodes at the same time** (requested by the owner,
   2026-11-29). Today `parallel` only splits work *inside* one layer
   (`parallel.rs`), and `Model::forward` runs nodes strictly one after another.
   Many graphs have branches that don't depend on each other:
   - GatedMLP: each `values.N` / `gates.N` dense pair reads the same input.
     Its 1024x1024 layers are under the 2^24 threshold, so today they get no
     threading at all.
   - SqueezeNetLite: the expand 1x1 and expand 3x3 convs of each fire module.
   - ResNet18Cifar: the shortcut 1x1 conv next to the main 3x3 path in each
     downsampling block.

   Rough design:
   - At load time, group the nodes into dependency levels: each node goes one
     level above the deepest node it reads from.
   - Run each level's nodes concurrently on the crate pool (`rayon::scope` /
     `join`). Nested intra-layer splitting on the same pool is fine, since
     rayon's work stealing handles it.
   - Gate it behind the `parallel` feature, and only fan out when a level has
     enough total work (the same kind of threshold as `MIN_PARALLEL_WORK`).
     Otherwise small models just pay thread overhead.

   Points to handle:
   - The executor's `env: HashMap<&str, Tensor>` is mutated per node. Each
     level needs to read its inputs shared, collect the outputs, then insert
     them and free dead tensors once the level is done.
   - The `forward_owned` move-in is only safe when no other node in the same
     level reads that tensor. "Last reader" has to mean "last level that
     reads it", and the node must be its only reader within that level.
   - Measure on the Pi 4 and the Pi 3. With 4 cores shared between levels and
     intra-layer chunks, the gains may only show on GatedMLP and
     SqueezeNetLite.

## Smaller items

- Pre-existing clippy warnings in `src/maxpool/simd.rs` (loop index) and
  `src/unsqueeze/layer.rs` (doc list indentation). CI does not run clippy.
- Asymmetric conv padding is still rejected by the exporter.
- `tests/test_utils.rs` only supports fixtures with one input and one output.
