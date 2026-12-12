//! Every fixture in `tests/fixtures/dynamo/`: the `nn.Module` fixtures
//! exported again through `torch.onnx.export(dynamo=True)` (PyTorch's
//! default exporter since 2.9), with the same inputs and reference outputs
//! as their TorchScript-exported counterparts. `export_fixtures.py` writes
//! them and lists the models it can't export this way yet
//! (`DYNAMO_KNOWN_GAPS`).

mod test_utils;
use ml_runner::model::Model;
use std::fs;
use std::path::PathBuf;
use test_utils::FixtureModelInput;

#[test]
fn run_every_dynamo_fixture() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/dynamo");
    let mut names: Vec<String> = fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("Error reading '{}': '{e}'", dir.display()))
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .filter(|name| name.ends_with(".json"))
        .collect();
    names.sort();
    // Guards against the directory going missing or empty unnoticed.
    assert!(names.len() >= 30, "expected the dynamo fixtures in {}, found {}", dir.display(), names.len());

    for name in names {
        let fixture = FixtureModelInput::load_json(&format!("dynamo/{name}"));
        let model = Model::from_json(&fixture.model_json).unwrap_or_else(|e| panic!("{name}: {e}"));
        model.validate_shapes().unwrap_or_else(|e| panic!("{name}: {e}"));
        let result = std::panic::catch_unwind(|| fixture.assert_outputs_match(&model, 1e-4));
        if let Err(cause) = result {
            panic!("dynamo fixture {name} doesn't match: {:?}", cause.downcast_ref::<String>());
        }
    }
}
