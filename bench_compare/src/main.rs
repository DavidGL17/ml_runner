//! Times one ONNX model with tract or ONNX Runtime, the same way the ml_runner
//! benchmark binary (`src/main.rs`) times a JSON model, and writes the same
//! JSON report so `benchmark.py` can read both alike.
//!
//! Usage:
//!   bench_compare <model.onnx> <tract|ort> <threads> <iterations> <report.json> [--check <model.json>]
//!
//! With `--check`, the model is also run once with ml_runner (the exported
//! JSON) on the same input, and the largest absolute difference between the
//! two first outputs goes in the report as `max_abs_diff`.

use serde::Serialize;
use std::collections::HashMap;
use std::error::Error;
use std::time::Instant;

type Res<T> = Result<T, Box<dyn Error>>;

/// Same xorshift64* generator, seed and range as `src/main.rs`.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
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

    fn next_f32(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        let unit = bits as f32 / (1u32 << 24) as f32;
        unit * 2.0 - 1.0
    }

    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.next_f32()).collect()
    }
}

/// One loaded model: the input's name and shape (batch axis included), and a
/// closure-like runner that takes the flat input and returns the first
/// output, flat.
trait Runner {
    fn input(&self) -> (&str, &[usize]);
    fn output_shape(&self) -> &[usize];
    /// Converts the flat input to the runtime's tensor type (not timed).
    fn prepare(&self, data: Vec<f32>) -> Res<Prepared>;
    /// Runs the model (timed) and returns the first output, flat.
    fn run(&mut self, input: Prepared) -> Res<Vec<f32>>;
}

enum Prepared {
    Tract(tract_onnx::prelude::TValue),
    Ort(ort::value::Tensor<f32>),
}

struct TractRunner {
    state: tract_onnx::prelude::TypedSimpleState,
    input_name: String,
    input_shape: Vec<usize>,
    output_shape: Vec<usize>,
}

impl TractRunner {
    fn load(path: &str) -> Res<Self> {
        use tract_onnx::prelude::*;
        let model = tract_onnx::onnx().model_for_path(path)?;
        let input_name = model.node(model.inputs[0].node).name.clone();
        let optimized = model.into_optimized()?;
        let input_shape = fixed_shape(&optimized.input_fact(0)?.shape)?;
        let output_shape = fixed_shape(&optimized.output_fact(0)?.shape)?;
        // A reused state, as a caller running the model repeatedly would keep.
        let state = optimized.into_runnable()?.spawn()?;
        Ok(TractRunner { state, input_name, input_shape, output_shape })
    }
}

fn fixed_shape(shape: &tract_onnx::prelude::ShapeFact) -> Res<Vec<usize>> {
    shape
        .as_concrete()
        .map(|s| s.to_vec())
        .ok_or_else(|| format!("tract: shape {shape:?} is not fixed").into())
}

impl Runner for TractRunner {
    fn input(&self) -> (&str, &[usize]) {
        (&self.input_name, &self.input_shape)
    }

    fn output_shape(&self) -> &[usize] {
        &self.output_shape
    }

    fn prepare(&self, data: Vec<f32>) -> Res<Prepared> {
        use tract_onnx::prelude::*;
        let tensor = tract_ndarray::ArrayD::from_shape_vec(self.input_shape.clone(), data)?.into_tensor();
        Ok(Prepared::Tract(tensor.into_tvalue()))
    }

    fn run(&mut self, input: Prepared) -> Res<Vec<f32>> {
        use tract_onnx::prelude::*;
        let Prepared::Tract(value) = input else { unreachable!() };
        let outputs = self.state.run(tvec!(value))?;
        Ok(outputs[0].try_as_plain_ram()?.as_slice::<f32>()?.to_vec())
    }
}

struct OrtRunner {
    session: ort::session::Session,
    input_name: String,
    input_shape: Vec<usize>,
    output_shape: Vec<usize>,
}

impl OrtRunner {
    fn load(path: &str, threads: usize) -> Res<Self> {
        use ort::session::{Session, builder::GraphOptimizationLevel};
        let env = ort::init().build()?;
        let session = Session::builder(&env)?
            .with_optimization_level(GraphOptimizationLevel::Level3)?
            .with_intra_threads(threads)?
            .with_inter_threads(1)?
            .with_parallel_execution(false)?
            .commit_from_file(path)?;
        let dims = |t: &ort::value::ValueType| -> Res<Vec<usize>> {
            match t {
                ort::value::ValueType::Tensor { shape, .. } => shape
                    .iter()
                    .map(|&d| usize::try_from(d).map_err(|_| format!("ort: dynamic dimension in {shape:?}").into()))
                    .collect(),
                other => Err(format!("ort: not a tensor: {other:?}").into()),
            }
        };
        let input = &session.inputs()[0];
        let input_name = input.name().to_string();
        let input_shape = dims(input.dtype())?;
        let output_shape = dims(session.outputs()[0].dtype())?;
        Ok(OrtRunner { session, input_name, input_shape, output_shape })
    }
}

impl Runner for OrtRunner {
    fn input(&self) -> (&str, &[usize]) {
        (&self.input_name, &self.input_shape)
    }

    fn output_shape(&self) -> &[usize] {
        &self.output_shape
    }

    fn prepare(&self, data: Vec<f32>) -> Res<Prepared> {
        let shape: Vec<i64> = self.input_shape.iter().map(|&d| d as i64).collect();
        Ok(Prepared::Ort(ort::value::Tensor::from_array((shape, data))?))
    }

    fn run(&mut self, input: Prepared) -> Res<Vec<f32>> {
        let Prepared::Ort(tensor) = input else { unreachable!() };
        let outputs = self.session.run(ort::inputs![self.input_name.as_str() => tensor])?;
        let (_, data) = outputs[0].try_extract_tensor::<f32>()?;
        Ok(data.to_vec())
    }
}

/// Same fields as `BenchmarkReport` in `src/main.rs`, plus `max_abs_diff`.
#[derive(Serialize)]
struct Report {
    model: String,
    backend: String,
    inputs: Vec<(String, String)>,
    outputs: Vec<(String, String)>,
    runs: usize,
    warmup: usize,
    errors: usize,
    min_ns: f64,
    max_ns: f64,
    mean_ns: f64,
    median_ns: f64,
    std_dev_ns: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_abs_diff: Option<f64>,
}

/// Runs the exported JSON model with ml_runner on `input` and returns the
/// largest absolute difference to `reference` (the other runtime's output).
fn check_against_ml_runner(json_path: &str, input_name: &str, input: Vec<f32>, reference: &[f32]) -> Res<f64> {
    let model = ml_runner::Model::from_json(&std::fs::read_to_string(json_path)?)?;
    let spec = model
        .inputs
        .iter()
        .find(|s| s.name == input_name)
        .ok_or_else(|| format!("ml_runner model has no input '{input_name}'"))?;
    if spec.shape.total_size() != input.len() {
        return Err(format!("input size mismatch: ml_runner {} vs ONNX {}", spec.shape.total_size(), input.len()).into());
    }
    let tensor = ml_runner::Tensor::new(input, spec.shape.clone());
    let out_name = model.outputs[0].name.clone();
    let outputs = model.forward(HashMap::from([(input_name.to_string(), tensor)]))?;
    let ours = outputs[&out_name].to_vec();
    if ours.len() != reference.len() {
        return Err(format!("output size mismatch: ml_runner {} vs other {}", ours.len(), reference.len()).into());
    }
    Ok(ours.iter().zip(reference).map(|(a, b)| (a - b).abs() as f64).fold(0.0, f64::max))
}

fn shape_str(shape: &[usize]) -> String {
    format!("{shape:?}")
}

fn run() -> Res<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut positional = args.clone();
    let mut check = None;
    if let Some(i) = positional.iter().position(|a| a == "--check") {
        if i + 1 >= positional.len() {
            return Err("--check needs a model.json path".into());
        }
        check = Some(positional.remove(i + 1));
        positional.remove(i);
    }
    let [path, runtime, threads, iterations, report_path] = positional.as_slice() else {
        return Err("usage: bench_compare <model.onnx> <tract|ort> <threads> <iterations> <report.json> [--check <model.json>]".into());
    };
    let threads: usize = threads.parse().map_err(|_| "threads must be a positive integer")?;
    let iterations: usize = iterations.parse().map_err(|_| "iterations must be a positive integer")?;
    if threads == 0 || iterations == 0 {
        return Err("threads and iterations must be at least 1".into());
    }

    let mut runner: Box<dyn Runner> = match runtime.as_str() {
        "tract" => {
            if threads != 1 {
                return Err("tract is only benchmarked single-threaded".into());
            }
            Box::new(TractRunner::load(path)?)
        }
        "ort" => Box::new(OrtRunner::load(path, threads)?),
        other => return Err(format!("unknown runtime '{other}' (tract or ort)").into()),
    };
    let backend = format!("{runtime} {threads}t");
    let (input_name, input_shape) = {
        let (n, s) = runner.input();
        (n.to_string(), s.to_vec())
    };
    let n_in: usize = input_shape.iter().product();
    let warmup = std::cmp::min(10, iterations.saturating_sub(1));

    let mut rng = Rng::new(0x5EED_C0FF_EE15_D00D);
    let mut samples: Vec<f64> = Vec::with_capacity(iterations);
    let mut errors = 0usize;
    let mut max_abs_diff = None;
    for i in 0..iterations {
        let data = rng.vec(n_in);
        let check_input = (i == 0 && check.is_some()).then(|| data.clone());
        let prepared = runner.prepare(data)?;
        let start = Instant::now();
        let result = runner.run(prepared);
        let elapsed = start.elapsed();
        match result {
            Ok(out) => {
                if i >= warmup {
                    samples.push(elapsed.as_nanos() as f64);
                }
                if let (Some(input), Some(json)) = (check_input, &check) {
                    let diff = check_against_ml_runner(json, &input_name, input, &out)?;
                    if diff > 1e-3 {
                        eprintln!("WARNING: {backend} output differs from ml_runner by {diff:e}");
                    }
                    max_abs_diff = Some(diff);
                }
            }
            Err(e) => {
                errors += 1;
                eprintln!("Error during forward pass (iteration {i}): {e}");
            }
        }
    }
    if samples.is_empty() {
        return Err(format!("no successful runs (errors: {errors})").into());
    }

    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let runs = samples.len();
    let mean = samples.iter().sum::<f64>() / runs as f64;
    let median = if runs % 2 == 0 { (samples[runs / 2 - 1] + samples[runs / 2]) / 2.0 } else { samples[runs / 2] };
    let std_dev = (samples.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / runs as f64).sqrt();

    let report = Report {
        model: path.clone(),
        backend: backend.clone(),
        inputs: vec![(input_name, shape_str(&input_shape))],
        outputs: vec![("0".to_string(), shape_str(runner.output_shape()))],
        runs,
        warmup,
        errors,
        min_ns: samples[0],
        max_ns: samples[runs - 1],
        mean_ns: mean,
        median_ns: median,
        std_dev_ns: std_dev,
        max_abs_diff,
    };
    std::fs::write(report_path, serde_json::to_string_pretty(&report)?)?;
    println!("{path} [{backend}]: median {:.1} µs over {runs} runs", median / 1000.0);
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("bench_compare: {e}");
        std::process::exit(1);
    }
}
