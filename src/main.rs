mod activation;
mod add;
mod avgpool;
mod batchnorm;
mod concat;
mod conv;
mod error;
mod linear;
mod expand;
mod flatten;
mod gather;
mod identity;
mod layers;
mod maxpool;
mod mul;
mod parallel;
mod reshape;
mod model;
mod rnn;
mod shape;
mod squeeze;
mod tensor;
mod transpose;
mod unsqueeze;
mod weights;

use crate::model::Model;
use crate::tensor::{Tensor, TensorShape};
use serde::Serialize;
use std::collections::HashMap;
use std::env;
use std::fs;
use std::time::{Duration, Instant};

/// Minimal xorshift64* PRNG so we don't need to pull in the `rand` crate
/// just to generate benchmark input tensors.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        // xorshift has a fixed point at 0, so make sure we never start there.
        Rng(seed | 1)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    /// Pseudo-random f32 in [-1.0, 1.0), a reasonable generic range for
    /// model inputs.
    fn next_f32(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32; // 24 bits of entropy
        let unit = bits as f32 / (1u32 << 24) as f32; // [0, 1)
        unit * 2.0 - 1.0
    }
}

fn random_tensor(shape: &TensorShape, rng: &mut Rng) -> Tensor {
    let n = shape.total_size();
    let data: Vec<f32> = (0..n).map(|_| rng.next_f32()).collect();
    Tensor::new(data, shape.clone())
}

fn random_inputs(model: &Model, rng: &mut Rng) -> HashMap<String, Tensor> {
    model
        .inputs
        .iter()
        .map(|spec| (spec.name.clone(), random_tensor(&spec.shape, rng)))
        .collect()
}

/// Summary statistics for a batch of timings, all in nanoseconds.
struct Stats {
    runs: usize,
    min: f64,
    max: f64,
    mean: f64,
    median: f64,
    std_dev: f64,
}

fn compute_stats(mut samples_ns: Vec<f64>) -> Stats {
    samples_ns.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let runs = samples_ns.len();
    let min = samples_ns[0];
    let max = samples_ns[runs - 1];
    let mean = samples_ns.iter().sum::<f64>() / runs as f64;
    let median = if runs.is_multiple_of(2) {
        (samples_ns[runs / 2 - 1] + samples_ns[runs / 2]) / 2.0
    } else {
        samples_ns[runs / 2]
    };
    let variance = samples_ns.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / runs as f64;
    let std_dev = variance.sqrt();

    Stats {
        runs,
        min,
        max,
        mean,
        median,
        std_dev,
    }
}

fn fmt_ns(ns: f64) -> String {
    if ns >= 1_000_000.0 {
        format!("{:.3} ms", ns / 1_000_000.0)
    } else if ns >= 1_000.0 {
        format!("{:.3} µs", ns / 1_000.0)
    } else {
        format!("{:.1} ns", ns)
    }
}

fn backend_name() -> &'static str {
    match (cfg!(feature = "simd"), cfg!(feature = "blas"), cfg!(feature = "parallel")) {
        (true, _, false) => "simd (wide)",
        (true, _, true) => "simd (wide) + parallel",
        (false, true, false) => "ndarray (BLAS)",
        (false, true, true) => "ndarray (BLAS) + parallel",
        (false, false, false) => "ndarray (matrixmultiply)",
        (false, false, true) => "ndarray (matrixmultiply) + parallel",
    }
}

/// JSON-serializable report written alongside the Markdown stdout output,
/// so an external driver (e.g. a Python comparison script) can read the
/// results of each feature-flagged build (default / simd / blas) back in.
#[derive(Serialize)]
struct BenchmarkReport<'a> {
    model: &'a str,
    backend: &'a str,
    inputs: Vec<(String, String)>,  // (name, shape) pairs
    outputs: Vec<(String, String)>, // (name, shape) pairs
    runs: usize,
    warmup: usize,
    errors: usize,
    min_ns: f64,
    max_ns: f64,
    mean_ns: f64,
    median_ns: f64,
    std_dev_ns: f64,
    /// Per-node timings, in graph order; only present with `--profile`.
    #[serde(skip_serializing_if = "Option::is_none")]
    nodes: Option<Vec<NodeProfile>>,
}

#[derive(Serialize)]
struct NodeProfile {
    id: String,
    layer: &'static str,
    median_ns: f64,
    mean_ns: f64,
}

/// Prints the per-node table, slowest node first, with each node's share of
/// the summed per-node medians (which leaves out the executor's own
/// overhead between nodes).
fn print_node_profile(nodes: &[NodeProfile]) {
    let total: f64 = nodes.iter().map(|n| n.median_ns).sum();
    let mut order: Vec<usize> = (0..nodes.len()).collect();
    order.sort_by(|&a, &b| nodes[b].median_ns.partial_cmp(&nodes[a].median_ns).unwrap());

    println!();
    println!("## Per-node profile (median per run)");
    println!();
    println!("| # | Node | Layer | Median | Share |");
    println!("|---|------|-------|--------|-------|");
    for i in order {
        let n = &nodes[i];
        println!(
            "| {} | `{}` | {} | {} | {:.1}% |",
            i,
            n.id,
            n.layer,
            fmt_ns(n.median_ns),
            100.0 * n.median_ns / total
        );
    }

    // The same, summed per layer type: shows which kind of layer to optimise.
    let mut by_layer: Vec<(&str, f64, usize)> = Vec::new();
    for n in nodes {
        match by_layer.iter_mut().find(|(l, _, _)| *l == n.layer) {
            Some(entry) => {
                entry.1 += n.median_ns;
                entry.2 += 1;
            }
            None => by_layer.push((n.layer, n.median_ns, 1)),
        }
    }
    by_layer.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    println!();
    println!("| Layer | Nodes | Median (sum) | Share |");
    println!("|-------|-------|--------------|-------|");
    for (layer, ns, count) in by_layer {
        println!("| {} | {} | {} | {:.1}% |", layer, count, fmt_ns(ns), 100.0 * ns / total);
    }
}

fn main() {
    // Usage: cargo run -- [--profile] [path/to/export.json] [iterations] [output.json]
    //   --profile            Also time every node and print a per-node table
    //                        (and add it to the JSON report).
    //   path/to/export.json  Model file to benchmark. Defaults to "export.json".
    //   iterations           Number of timed forward passes. Defaults to 1000.
    //   output.json          Optional path to write a JSON report to, in
    //                        addition to the Markdown report printed to stdout.
    let (flags, positional): (Vec<String>, Vec<String>) =
        env::args().skip(1).partition(|a| a.starts_with("--"));
    let profile = flags.iter().any(|f| f == "--profile");
    if let Some(unknown) = flags.iter().find(|f| *f != "--profile") {
        eprintln!("Unknown flag '{}' (only --profile is supported)", unknown);
        return;
    }
    let mut args = positional.into_iter();
    let path = args.next().unwrap_or_else(|| "export.json".to_string());
    let iterations: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(1000);
    let output_json_path = args.next();

    // Discard a handful of warmup runs (cache warm-up, allocator settling,
    // etc.) before recording timings, but never so many that nothing is left.
    let warmup = std::cmp::min(10, iterations.saturating_sub(1));

    let model_json = match fs::read_to_string(&path) {
        Ok(contents) => contents,
        Err(e) => {
            eprintln!("Error reading model file '{}': {}", path, e);
            return;
        }
    };

    let model = match Model::from_json(&model_json) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Error parsing model JSON: {}", e);
            return;
        }
    };

    if let Err(e) = model.validate_shapes() {
        eprintln!("Error when validating model shapes:\n{}", e);
        return;
    }

    println!("Model loaded successfully from '{}'.", path);
    println!(
        "Running {} iterations ({} warmup, discarded) on backend: {}\n",
        iterations,
        warmup,
        backend_name()
    );

    let mut rng = Rng::new(0x5EED_C0FF_EE15_D00D);
    let mut samples_ns: Vec<f64> = Vec::with_capacity(iterations.saturating_sub(warmup));
    let mut errors = 0usize;
    // node_samples_ns[node][run]: per-node timings, only filled with --profile.
    let mut node_samples_ns: Vec<Vec<f64>> = vec![Vec::new(); model.nodes.len()];

    for i in 0..iterations {
        let input = random_inputs(&model, &mut rng);

        let start = Instant::now();
        let result = if profile {
            model.forward_profiled(input).map(|(_, timings)| Some(timings))
        } else {
            model.forward(input).map(|_| None)
        };
        let elapsed: Duration = start.elapsed();

        match result {
            Ok(timings) => {
                if i >= warmup {
                    samples_ns.push(elapsed.as_nanos() as f64);
                    for (samples, t) in node_samples_ns.iter_mut().zip(timings.unwrap_or_default()) {
                        samples.push(t.as_nanos() as f64);
                    }
                }
            }
            Err(e) => {
                errors += 1;
                eprintln!("Error during forward pass (iteration {}): {}", i, e);
            }
        }
    }

    if samples_ns.is_empty() {
        eprintln!(
            "No successful forward passes to report on (errors: {}).",
            errors
        );
        return;
    }

    let stats = compute_stats(samples_ns);

    // ---- Markdown report (stdout) ----
    println!("## Benchmark Report");
    println!();
    println!("- **Model:** `{}`", path);
    println!("- **Backend:** {}", backend_name());
    println!("- **Inputs:**");
    for spec in &model.inputs {
        println!("  - `{}`: {:?}", spec.name, spec.shape);
    }
    println!("- **Outputs:**");
    for spec in &model.outputs {
        println!("  - `{}`: {:?}", spec.name, spec.shape);
    }
    println!(
        "- **Successful runs:** {} (warmup discarded: {}, errors: {})",
        stats.runs, warmup, errors
    );
    println!();
    println!("| Metric | Value |");
    println!("|--------|-------|");
    println!("| Min    | {} |", fmt_ns(stats.min));
    println!("| Max    | {} |", fmt_ns(stats.max));
    println!("| Mean   | {} |", fmt_ns(stats.mean));
    println!("| Median | {} |", fmt_ns(stats.median));
    println!("| StdDev | {} |", fmt_ns(stats.std_dev));

    let node_profile: Option<Vec<NodeProfile>> = profile.then(|| {
        model
            .nodes
            .iter()
            .zip(node_samples_ns)
            .map(|(node, samples)| {
                let s = compute_stats(samples);
                NodeProfile {
                    id: node.id.clone(),
                    layer: node.op.type_name(),
                    median_ns: s.median,
                    mean_ns: s.mean,
                }
            })
            .collect()
    });

    if let Some(nodes) = &node_profile {
        print_node_profile(nodes);
    }

    // ---- JSON report (optional file, for external tooling) ----
    if let Some(out_path) = output_json_path {
        let report = BenchmarkReport {
            model: &path,
            backend: backend_name(),
            inputs: model
                .inputs
                .iter()
                .map(|spec| (spec.name.clone(), format!("{:?}", spec.shape)))
                .collect(),
            outputs: model
                .outputs
                .iter()
                .map(|spec| (spec.name.clone(), format!("{:?}", spec.shape)))
                .collect(),
            runs: stats.runs,
            warmup,
            errors,
            min_ns: stats.min,
            max_ns: stats.max,
            mean_ns: stats.mean,
            median_ns: stats.median,
            std_dev_ns: stats.std_dev,
            nodes: node_profile,
        };

        match serde_json::to_string_pretty(&report) {
            Ok(json_text) => {
                if let Err(e) = fs::write(&out_path, json_text) {
                    eprintln!("Error writing JSON report to '{}': {}", out_path, e);
                } else {
                    println!("\nJSON report written to '{}'.", out_path);
                }
            }
            Err(e) => eprintln!("Error serializing JSON report: {}", e),
        }
    }
}
