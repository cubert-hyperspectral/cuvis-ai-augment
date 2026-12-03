"""Tests for ``ScoreUncrop``: placing a cropped score map back into the full frame."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from cuvis_ai_core.node.node import Node
from cuvis_ai_schemas.enums import ExecutionStage, NodeCategory, NodeTag
from cuvis_ai_schemas.execution import Context
from cuvis_ai_schemas.pipeline import PortSpec

from cuvis_ai_augment.node.crop import Crop, ScoreUncrop


def test_is_node_subclass() -> None:
    assert issubclass(ScoreUncrop, Node)


def test_port_contract() -> None:
    ins, outs = ScoreUncrop.INPUT_SPECS, ScoreUncrop.OUTPUT_SPECS
    assert set(ins) == {"scores", "reference"}
    assert set(outs) == {"scores"}
    for spec in (ins["scores"], ins["reference"], outs["scores"]):
        assert spec.dtype == torch.float32
        assert spec.shape == (-1, -1, -1, -1)
    assert ins["scores"].optional is False
    assert ins["reference"].optional is False


def test_runs_at_val_test_and_inference() -> None:
    assert ScoreUncrop().execution_stages == {
        ExecutionStage.VAL,
        ExecutionStage.TEST,
        ExecutionStage.INFERENCE,
    }


def test_golden_placement() -> None:
    scores = torch.arange(1, 7, dtype=torch.float32).reshape(1, 2, 3, 1)
    reference = torch.zeros(1, 5, 6, 4)
    out = ScoreUncrop(top=1, left=2).forward(scores=scores, reference=reference)["scores"]
    expected = torch.zeros(1, 5, 6, 1)
    expected[0, 1:3, 2:5, 0] = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    assert out.shape == (1, 5, 6, 1)
    assert out.dtype == torch.float32
    assert torch.equal(out, expected)


def test_fill_value_and_channels() -> None:
    scores = torch.ones(2, 2, 2, 3)
    reference = torch.zeros(2, 4, 4, 1)
    out = ScoreUncrop(top=2, left=0, fill_value=-1.0).forward(scores=scores, reference=reference)
    placed = out["scores"]
    assert placed.shape == (2, 4, 4, 3)
    assert torch.equal(placed[:, 2:4, 0:2, :], torch.ones(2, 2, 2, 3))
    assert torch.equal(placed[:, 0:2, :, :], torch.full((2, 2, 4, 3), -1.0))
    assert torch.equal(placed[:, 2:4, 2:4, :], torch.full((2, 2, 2, 3), -1.0))


def test_round_trip_with_crop() -> None:
    # A map computed on Crop's output lands where Crop took it from.
    cube = torch.rand(2, 10, 12, 3)
    cropped = Crop(top=2, bottom=8, left=3, right=10).forward(data=cube)["cropped"]
    restored = ScoreUncrop(top=2, left=3).forward(scores=cropped, reference=cube)["scores"]
    assert restored.shape == cube.shape
    assert torch.equal(restored[:, 2:8, 3:10, :], cube[:, 2:8, 3:10, :])
    outside = torch.ones(10, 12, dtype=torch.bool)
    outside[2:8, 3:10] = False
    assert torch.count_nonzero(restored[:, outside, :]) == 0


def test_gradient_flows() -> None:
    scores = torch.rand(1, 2, 2, 1, requires_grad=True)
    out = ScoreUncrop(top=1, left=1).forward(scores=scores, reference=torch.zeros(1, 4, 4, 1))
    out["scores"].sum().backward()
    assert torch.equal(scores.grad, torch.ones_like(scores))


@pytest.mark.parametrize("kwargs", [{"top": -1}, {"left": -3}])
def test_negative_offset_raises(kwargs: dict) -> None:
    with pytest.raises(ValueError, match=">= 0"):
        ScoreUncrop(**kwargs)


@pytest.mark.parametrize(
    ("top", "left", "map_hw"),
    [
        (0, 0, (6, 6)),  # map taller than the frame
        (3, 0, (3, 2)),  # map runs past the bottom
        (0, 5, (2, 2)),  # map runs past the right edge
    ],
)
def test_map_that_does_not_fit_raises(top: int, left: int, map_hw: tuple[int, int]) -> None:
    node = ScoreUncrop(top=top, left=left)
    with pytest.raises(ValueError, match="does not fit"):
        node.forward(scores=torch.zeros(1, *map_hw, 1), reference=torch.zeros(1, 5, 6, 1))


def test_map_filling_the_frame_is_valid() -> None:
    scores = torch.rand(1, 5, 6, 1)
    out = ScoreUncrop().forward(scores=scores, reference=torch.zeros(1, 5, 6, 2))
    assert torch.equal(out["scores"], scores)


@pytest.mark.parametrize("scores_shape", [(1, 0, 3, 1), (1, 3, 0, 1), (0, 3, 3, 1), (1, 3, 3, 0)])
def test_empty_map_raises(scores_shape: tuple[int, ...]) -> None:
    # An empty map would come out as a frame of fill_value only, which reads as "no scores".
    reference = torch.zeros(scores_shape[0], 4, 4, 1)
    with pytest.raises(ValueError, match="empty"):
        ScoreUncrop().forward(scores=torch.zeros(*scores_shape), reference=reference)


def test_batch_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="batch size 2.*reference has 1"):
        ScoreUncrop().forward(scores=torch.zeros(2, 3, 3, 1), reference=torch.zeros(1, 4, 4, 1))


@pytest.mark.parametrize(
    ("scores_shape", "reference_shape"),
    [
        ((3, 3, 1), (1, 4, 4, 1)),  # scores without a batch axis
        ((1, 3, 3, 1, 1), (1, 4, 4, 1)),  # scores with an extra axis
        ((1, 3, 3, 1), (4, 4)),  # reference without a batch axis
        ((1, 3, 3, 1), (1, 4, 4)),  # reference without a channel axis
        ((1, 3, 3, 1), (1, 4, 4, 2, 3)),  # reference with an extra axis
    ],
)
def test_wrong_rank_raises(scores_shape: tuple[int, ...], reference_shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"scores \[B, h, w, C\]"):
        ScoreUncrop().forward(
            scores=torch.zeros(*scores_shape), reference=torch.zeros(*reference_shape)
        )


def test_hparams_are_stored() -> None:
    node = ScoreUncrop(top=13, left=30, fill_value=0.5)
    assert (node.top, node.left, node.fill_value) == (13, 30, 0.5)


class ScoreUncropTestSource(Node):
    """Test-only source: hands the batch's ``data`` cube on as ``cube``."""

    _category = NodeCategory.SOURCE
    _tags = frozenset({NodeTag.TORCH})

    INPUT_SPECS = {
        "data": PortSpec(dtype=torch.float32, shape=(-1, -1, -1, -1), description="Test cube."),
    }
    OUTPUT_SPECS = {
        "cube": PortSpec(dtype=torch.float32, shape=(-1, -1, -1, -1), description="Test cube."),
    }

    def forward(self, data: torch.Tensor, **_: object) -> dict[str, torch.Tensor]:
        return {"cube": data}


def _crop_uncrop_pipeline():
    from cuvis_ai_core.pipeline.pipeline import CuvisPipeline

    pipeline = CuvisPipeline("crop_uncrop")
    source = ScoreUncropTestSource(name="Source")
    crop = Crop(name="RoiCrop", top=1, bottom=4, left=2, right=5)
    uncrop = ScoreUncrop(name="Uncrop", top=1, left=2)
    pipeline.connect(
        (source.outputs.cube, crop.inputs.data),
        (crop.outputs.cropped, uncrop.inputs.scores),
        (source.outputs.cube, uncrop.inputs.reference),
    )
    return pipeline


@pytest.mark.integration
@pytest.mark.parametrize(
    "stage",
    [ExecutionStage.VAL, ExecutionStage.TEST, ExecutionStage.INFERENCE],
)
def test_stage_transitions_in_a_pipeline(stage: ExecutionStage) -> None:
    pipeline = _crop_uncrop_pipeline()
    cube = torch.rand(1, 5, 6, 2)
    out = pipeline.forward(batch={"data": cube}, context=Context(stage=stage))
    restored = out[("Uncrop", "scores")]
    assert restored.shape == (1, 5, 6, 2)
    assert torch.equal(restored[:, 1:4, 2:5, :], cube[:, 1:4, 2:5, :])


@pytest.mark.integration
def test_skipped_at_train_without_breaking_the_graph() -> None:
    # TRAIN runs Crop but skips the terminal ScoreUncrop instead of failing.
    pipeline = _crop_uncrop_pipeline()
    cube = torch.rand(1, 5, 6, 2)
    out = pipeline.forward(batch={"data": cube}, context=Context(stage=ExecutionStage.TRAIN))
    assert ("Uncrop", "scores") not in out
    assert out[("RoiCrop", "cropped")].shape == (1, 3, 3, 2)


@pytest.mark.integration
def test_reload_smoke(tmp_path: Path) -> None:
    from cuvis_ai_core.pipeline.factory import PipelineBuilder

    pipeline = _crop_uncrop_pipeline()
    path = tmp_path / "crop_uncrop.yaml"
    pipeline.save_to_file(str(path))
    rebuilt = PipelineBuilder().build_from_config(str(path))
    cube = torch.rand(1, 5, 6, 2)
    out = rebuilt.forward(batch={"data": cube}, context=Context(stage=ExecutionStage.INFERENCE))
    assert torch.equal(out[("Uncrop", "scores")][:, 1:4, 2:5, :], cube[:, 1:4, 2:5, :])


def test_export_smoke() -> None:
    node = ScoreUncrop(top=1, left=2).eval()

    class Wrapper(torch.nn.Module):
        def __init__(self, inner: ScoreUncrop) -> None:
            super().__init__()
            # The span exporter traces forward itself when export_module() returns None;
            # cuvis-ai-core before 0.19 has no export_module() at all.
            export_module = getattr(inner, "export_module", None)
            self.inner = (export_module() if callable(export_module) else None) or inner

        def forward(self, scores: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
            return self.inner.forward(scores=scores, reference=reference)["scores"]

    wrapper = Wrapper(node)
    example = (torch.rand(1, 3, 3, 1), torch.zeros(1, 5, 6, 1))
    program = torch.export.export(wrapper, example)
    second = (torch.rand(1, 3, 3, 1), torch.zeros(1, 5, 6, 1))
    assert torch.equal(program.module()(*second), wrapper(*second))


@pytest.mark.integration
def test_manifest_resolves_score_uncrop() -> None:
    from cuvis_ai_core.utils.node_registry import NodeRegistry

    manifest = Path(__file__).resolve().parents[1] / "examples" / "plugins.yaml"
    registry = NodeRegistry()
    registry.register_plugin(str(manifest))
    assert registry.get("ScoreUncrop").__name__ == "ScoreUncrop"
