"""Crop — a deterministic, fixed-rectangle spatial crop Node.

The stochastic counterparts in this plugin (``RandomSpatialCrop``,
``RandomForegroundBiasedCrop``) live inside :class:`AugmentationCompose` and only
run at TRAIN. ``Crop`` is different: it is a *deterministic* preprocessing op that
selects a fixed sub-rectangle of every frame, so it must run identically at every
stage (train, val, test, inference). It is therefore a standalone Node on the class
default ``EXECUTION_STAGES = {ALWAYS}`` with **no** internal stage gate — cropping a
val/test cube is exactly the intended behavior, not something to short-circuit.

Bounds select ``data[:, top:bottom, left:right, :]``; ``None`` means open-ended,
so the defaults (``top=0, bottom=None, left=0, right=None``) are an identity
passthrough. Unlike raw Python slicing, the bounds are validated against the
actual frame at ``forward``: a rectangle that exceeds (or falls entirely outside)
the data raises ``ValueError`` instead of being silently clipped to a smaller —
or empty — result. When a ``mask`` port is connected its spatial shape must match
the cube's and it is cropped with the *same* rectangle so the pair stays aligned.

``ScoreUncrop`` is the way back for a model's output: it places a score map that
was computed on the cropped region into a frame of the full size, at the crop's
``top``/``left`` offset, so the map lines up with the original frame again.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from cuvis_ai_core.node.node import Node
from cuvis_ai_schemas.enums import ExecutionStage, NodeCategory, NodeTag
from cuvis_ai_schemas.execution import Context
from cuvis_ai_schemas.pipeline import PortSpec
from torch import Tensor

from cuvis_ai_augment.transforms.base import validate_cube_mask_shapes


class Crop(Node):
    """Deterministic fixed-rectangle crop of a ``[B, H, W, C]`` cube (and paired mask).

    Parameters
    ----------
    top, bottom : int or None
        Row bounds (``H`` axis). ``top`` defaults to 0, ``bottom`` to ``None``
        (frame height). Kept rows are ``[top:bottom]``. ``forward`` raises
        ``ValueError`` when ``bottom`` exceeds the actual frame height or the
        resolved rectangle is empty — bounds are never silently clipped.
    left, right : int or None
        Column bounds (``W`` axis). ``left`` defaults to 0, ``right`` to ``None``
        (frame width). Kept columns are ``[left:right]``, validated the same way.

    Notes
    -----
    The cropped tensors are returned ``.contiguous()`` because downstream nodes
    (normalizers, reshapes) frequently call ``.view()``, which requires a compact
    memory layout that a slice view does not guarantee.
    """

    _category = NodeCategory.TRANSFORM
    _tags = frozenset({NodeTag.PREPROCESSING, NodeTag.HYPERSPECTRAL, NodeTag.TORCH})

    INPUT_SPECS = {
        "data": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, -1),
            description="Cube [B, H, W, C] in float32",
        ),
        "mask": PortSpec(
            dtype=torch.int32,
            shape=(-1, -1, -1),
            description="Optional per-pixel mask [B, H, W] (cropped identically)",
            optional=True,
        ),
    }
    OUTPUT_SPECS = {
        "cropped": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, -1),
            description="Cropped cube [B, H', W', C]",
        ),
        "mask_cropped": PortSpec(
            dtype=torch.int32,
            shape=(-1, -1, -1),
            description="Cropped mask [B, H', W'] (only when a mask is connected)",
            optional=True,
        ),
    }

    def __init__(
        self,
        top: int = 0,
        bottom: int | None = None,
        left: int = 0,
        right: int | None = None,
        **kwargs: Any,
    ) -> None:
        top = int(top)
        left = int(left)
        bottom = None if bottom is None else int(bottom)
        right = None if right is None else int(right)
        if top < 0 or left < 0:
            raise ValueError(f"Crop: top/left must be >= 0, got top={top}, left={left}.")
        if bottom is not None and bottom <= top:
            raise ValueError(f"Crop: bottom ({bottom}) must be greater than top ({top}).")
        if right is not None and right <= left:
            raise ValueError(f"Crop: right ({right}) must be greater than left ({left}).")
        self.top, self.bottom, self.left, self.right = top, bottom, left, right
        super().__init__(top=top, bottom=bottom, left=left, right=right, **kwargs)

    def forward(
        self,
        data: Tensor,
        mask: Tensor | None = None,
        context: Context | None = None,
        **_: Any,
    ) -> dict[str, Tensor]:
        # Same cube/mask contract checks every Transform in this plugin performs
        # (4-D cube, 3-D mask, matching spatial shapes) — shared helper, same messages.
        validate_cube_mask_shapes(data, mask)

        # Python slicing silently clips out-of-range indices, which would mask a
        # misconfigured rectangle (or return an empty tensor whose failure only
        # surfaces downstream). Validate the resolved bounds against the actual
        # frame and refuse, mirroring RandomSpatialCrop's size-vs-frame check.
        _, H, W, _ = data.shape
        bottom = self.bottom if self.bottom is not None else H
        right = self.right if self.right is not None else W
        if bottom > H or right > W:
            raise ValueError(
                f"Crop bounds exceed the data: bottom={bottom}, right={right} vs "
                f"frame (H={H}, W={W}). Bounds are not silently clipped."
            )
        if self.top >= bottom or self.left >= right:
            raise ValueError(
                f"Crop rectangle is empty for this frame: rows [{self.top}:{bottom}], "
                f"cols [{self.left}:{right}] on (H={H}, W={W})."
            )

        out: dict[str, Tensor] = {
            "cropped": data[:, self.top : bottom, self.left : right, :].contiguous()
        }
        if mask is not None:
            out["mask_cropped"] = mask[:, self.top : bottom, self.left : right].contiguous()
        return out


class ScoreUncrop(Node):
    """Place a score map computed on a cropped region back into the full frame.

    A pipeline that crops its input (``Crop``) produces maps of the crop's size. A
    viewer that overlays results on the recording, such as CuvisNEXT, needs a map of
    the frame's size: CuvisNEXT shows an unconnected output whose port name ends in
    ``scores`` as a heatmap only when it is a single-channel map of the frame's size.
    This node pads the map with ``fill_value`` so that it sits at the crop's
    ``top``/``left`` offset inside a frame of the ``reference`` tensor's height and
    width. Use the ``top`` and ``left`` of the ``Crop`` that cut the region.

    The node runs at VAL, TEST and INFERENCE, the stages in which a model sees the whole
    cropped region and its output is evaluated or displayed. During TRAIN a training
    graph usually feeds the model random patches (``AugmentationCompose``), whose
    position does not match the crop, and the score nodes that feed this one (for
    example cuvis-ai-unet's ``SegmentationAnomalyScore``) are skipped there too. Keep the
    output terminal, or feed it only to nodes that also skip TRAIN: a node that runs
    at TRAIN and consumes it would miss its input.

    Parameters
    ----------
    top, left : int
        Row and column of the crop's top-left corner in the full frame (``>= 0``).
    fill_value : float
        Value of every pixel outside the placed map (default ``0.0``).

    ``forward`` raises ``ValueError`` when the map does not fit into the frame at this
    offset (the map is never clipped), when the map is empty, when ``scores`` and
    ``reference`` differ in batch size, or when either has the wrong rank.
    """

    _category = NodeCategory.TRANSFORM
    _tags = frozenset({NodeTag.POSTPROCESSING, NodeTag.TORCH, NodeTag.DIFFERENTIABLE, NodeTag.ONNX})
    # Declared on the class: the constructor takes no execution_stages.
    EXECUTION_STAGES = frozenset(
        {ExecutionStage.VAL, ExecutionStage.TEST, ExecutionStage.INFERENCE}
    )

    INPUT_SPECS = {
        "scores": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, -1),
            description="Score map [B, h, w, C] of the cropped region (e.g. a segmentation "
            "model's scores on the output of Crop).",
        ),
        "reference": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, -1),
            description="Any tensor [B, H, W, C] of the full frame with the batch size of scores; "
            "only its shape is read (e.g. the cube the crop was taken from).",
        ),
    }
    OUTPUT_SPECS = {
        "scores": PortSpec(
            dtype=torch.float32,
            shape=(-1, -1, -1, -1),
            description="The map placed at (top, left) in a [B, H, W, C] frame, fill_value "
            "elsewhere.",
        ),
    }

    def __init__(self, top: int = 0, left: int = 0, fill_value: float = 0.0, **kwargs: Any) -> None:
        top = int(top)
        left = int(left)
        fill_value = float(fill_value)
        if top < 0 or left < 0:
            raise ValueError(f"ScoreUncrop: top/left must be >= 0, got top={top}, left={left}.")
        self.top, self.left, self.fill_value = top, left, fill_value
        super().__init__(top=top, left=left, fill_value=fill_value, **kwargs)

    def forward(self, scores: Tensor, reference: Tensor, **_: Any) -> dict[str, Tensor]:
        if scores.ndim != 4 or reference.ndim != 4:
            raise ValueError(
                "ScoreUncrop: expects scores [B, h, w, C] and reference [B, H, W, C], got "
                f"{tuple(scores.shape)} and {tuple(reference.shape)}."
            )
        batch, h, w, _ = scores.shape
        if reference.shape[0] != batch:
            raise ValueError(
                f"ScoreUncrop: scores has batch size {batch}, reference has {reference.shape[0]}."
            )
        if scores.numel() == 0:
            raise ValueError(
                f"ScoreUncrop: the score map {tuple(scores.shape)} is empty; nothing to place."
            )
        height, width = int(reference.shape[1]), int(reference.shape[2])
        pad_bottom = height - self.top - h
        pad_right = width - self.left - w
        if pad_bottom < 0 or pad_right < 0:
            raise ValueError(
                f"ScoreUncrop: a {h} x {w} map at top={self.top}, left={self.left} does not fit "
                f"into the {height} x {width} frame. The map is never clipped."
            )
        # F.pad pads from the last dimension backwards: channels (none), width, height.
        placed = F.pad(
            scores, (0, 0, self.left, pad_right, self.top, pad_bottom), value=self.fill_value
        )
        return {"scores": placed}
