"""Contract checks for what the plugin's nodes publish: port specs, category and tags."""

from __future__ import annotations

import pytest
import torch
from cuvis_ai_core.node.node import Node
from cuvis_ai_schemas.enums import ExecutionStage, NodeCategory, NodeTag

import cuvis_ai_augment.node as node_package
from cuvis_ai_augment.node.compose import AugmentationCompose


def test_compose_is_node_subclass() -> None:
    assert issubclass(AugmentationCompose, Node)


def test_input_specs_contract() -> None:
    ins = AugmentationCompose.INPUT_SPECS
    assert set(ins.keys()) == {"cube", "mask"}
    assert ins["cube"].dtype == torch.float32
    assert ins["cube"].shape == (-1, -1, -1, -1)
    assert ins["mask"].shape == (-1, -1, -1)
    assert ins["mask"].optional is True


def test_output_specs_contract() -> None:
    outs = AugmentationCompose.OUTPUT_SPECS
    assert set(outs.keys()) == {"cube", "mask"}
    assert outs["cube"].dtype == torch.float32
    assert outs["cube"].shape == (-1, -1, -1, -1)
    assert outs["mask"].shape == (-1, -1, -1)
    assert outs["mask"].optional is True


def test_instance_execution_stages_always_routable() -> None:
    # The node is registered as ALWAYS-routable so cuvis-ai-core keeps it in the
    # executable graph at every stage; TRAIN-only behavior is enforced inside
    # forward() via a Context stage check. See issue #8 for the rationale.
    node = AugmentationCompose(transforms=[])
    assert node.execution_stages == {ExecutionStage.ALWAYS}


def test_instantiable_with_empty_transforms() -> None:
    node = AugmentationCompose(transforms=[])
    assert hasattr(node, "forward")


def test_compose_declares_catalog_category_and_tags() -> None:
    # A plugin catalog entry is generated from these class attributes. Without them the
    # node is listed under "unspecified" and no tag filter finds it.
    assert AugmentationCompose.get_category() is NodeCategory.TRANSFORM
    assert AugmentationCompose.get_tags() == frozenset(
        {NodeTag.AUGMENTATION, NodeTag.MASK, NodeTag.TORCH, NodeTag.TRAINING}
    )


@pytest.mark.parametrize("node_name", node_package.__all__)
def test_every_exported_node_declares_category_and_tags(node_name: str) -> None:
    node_class = getattr(node_package, node_name)
    assert node_class.get_category() is not NodeCategory.UNSPECIFIED
    assert node_class.get_tags()
