"""`graph_passes` on hand-built node lists (dicts in the Rust `Node` format)."""

from ml_runner_exporter.graph_passes import drop_noop_relabels, fuse_activations

FLAT4 = {"Flat": 4}
D2 = {"D2": {"dim1": 2, "dim2": 2}}


def dense(node_id: str, src: str, dst: str, activation: str | None = None) -> dict:
    node = {"id": node_id, "type": "dense", "inputs": [src], "outputs": [dst], "input_size": 4, "output_size": 4}
    if activation is not None:
        node["activation"] = activation
    return node


def act(node_id: str, src: str, dst: str, kind: str = "relu") -> dict:
    return {"id": node_id, "type": "activation", "inputs": [src], "outputs": [dst], "activation_type": kind, "shape": FLAT4}


def relabel(node_id: str, kind: str, src: str, dst: str, in_shape: dict, out_shape: dict) -> dict:
    return {"id": node_id, "type": kind, "inputs": [src], "outputs": [dst], "input_shape": in_shape, "output_shape": out_shape}


def ids(nodes: list[dict]) -> list[str]:
    return [node["id"] for node in nodes]


class TestDropNoopRelabels:
    def test_identity_is_dropped_and_readers_rewired(self) -> None:
        nodes = [
            dense("d1", "x", "a"),
            {"id": "id", "type": "identity", "inputs": ["a"], "outputs": ["b"], "shape": FLAT4},
            dense("d2", "b", "y"),
        ]
        out = drop_noop_relabels(nodes, {"y"})
        assert ids(out) == ["d1", "d2"]
        assert out[1]["inputs"] == ["a"]

    def test_chain_of_relabels_is_rewired_to_the_first_input(self) -> None:
        nodes = [
            dense("d1", "x", "a"),
            relabel("sq", "squeeze", "a", "b", FLAT4, FLAT4),
            relabel("rs", "reshape", "b", "c", FLAT4, FLAT4),
            dense("d2", "c", "y"),
        ]
        out = drop_noop_relabels(nodes, {"y"})
        assert ids(out) == ["d1", "d2"]
        assert out[1]["inputs"] == ["a"]

    def test_shape_changing_relabel_is_kept(self) -> None:
        nodes = [dense("d1", "x", "a"), relabel("rs", "reshape", "a", "b", FLAT4, D2), act("r", "b", "y")]
        assert ids(drop_noop_relabels(nodes, {"y"})) == ["d1", "rs", "r"]

    def test_relabel_producing_a_graph_output_is_kept(self) -> None:
        nodes = [dense("d1", "x", "a"), relabel("us", "unsqueeze", "a", "y", FLAT4, FLAT4)]
        assert ids(drop_noop_relabels(nodes, {"y"})) == ["d1", "us"]

    def test_flatten_of_a_flat_tensor_is_dropped(self) -> None:
        flat = {"id": "fl", "type": "flatten", "inputs": ["a"], "outputs": ["b"], "shape": FLAT4}
        nodes = [dense("d1", "x", "a"), flat, dense("d2", "b", "y")]
        assert ids(drop_noop_relabels(nodes, {"y"})) == ["d1", "d2"]

    def test_flatten_of_a_d3_tensor_is_kept(self) -> None:
        flat = {"id": "fl", "type": "flatten", "inputs": ["a"], "outputs": ["b"], "shape": {"D3": {"dim1": 1, "dim2": 2, "dim3": 2}}}
        nodes = [flat, dense("d2", "b", "y")]
        assert ids(drop_noop_relabels(nodes, {"y"})) == ["fl", "d2"]


class TestFuseActivations:
    def test_relu_after_dense_is_fused(self) -> None:
        out = fuse_activations([dense("d1", "x", "a"), act("r", "a", "y")], {"y"})
        assert ids(out) == ["d1"]
        assert out[0]["activation"] == "relu"
        assert out[0]["outputs"] == ["y"]

    def test_every_fusable_activation_and_target(self) -> None:
        for kind in ("relu", "sigmoid", "tanh"):
            for target in ("dense", "conv2d", "add"):
                producer = {"id": "p", "type": target, "inputs": ["x"], "outputs": ["a"]}
                out = fuse_activations([producer, act("r", "a", "y", kind)], {"y"})
                assert ids(out) == ["p"], (kind, target)
                assert out[0]["activation"] == kind

    def test_softmax_is_not_fused(self) -> None:
        out = fuse_activations([dense("d1", "x", "a"), act("s", "a", "y", "softmax")], {"y"})
        assert ids(out) == ["d1", "s"]
        assert "activation" not in out[0]

    def test_not_fused_when_the_producer_has_other_readers(self) -> None:
        nodes = [dense("d1", "x", "a"), act("r", "a", "y"), dense("d2", "a", "z")]
        assert ids(fuse_activations(nodes, {"y", "z"})) == ["d1", "r", "d2"]

    def test_not_fused_when_the_producer_output_is_a_graph_output(self) -> None:
        nodes = [dense("d1", "x", "a"), act("r", "a", "y")]
        assert ids(fuse_activations(nodes, {"a", "y"})) == ["d1", "r"]

    def test_not_fused_into_a_layer_without_an_activation_field(self) -> None:
        pool = {"id": "mp", "type": "maxpool", "inputs": ["x"], "outputs": ["a"]}
        assert ids(fuse_activations([pool, act("r", "a", "y")], {"y"})) == ["mp", "r"]

    def test_second_activation_stays_separate(self) -> None:
        nodes = [dense("d1", "x", "a"), act("r", "a", "b"), act("t", "b", "y", "tanh")]
        out = fuse_activations(nodes, {"y"})
        assert ids(out) == ["d1", "t"]
        assert out[0]["activation"] == "relu"
        assert out[1]["inputs"] == ["b"]

    def test_already_fused_producer_is_left_alone(self) -> None:
        nodes = [dense("d1", "x", "a", activation="tanh"), act("r", "a", "y")]
        out = fuse_activations(nodes, {"y"})
        assert ids(out) == ["d1", "r"]
        assert out[0]["activation"] == "tanh"
