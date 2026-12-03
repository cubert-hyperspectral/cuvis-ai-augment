# Changelog

## [Unreleased]

- Added `ScoreUncrop` (`cuvis_ai_augment.node.crop.ScoreUncrop`): places a score map `[B, h, w, C]` computed on a cropped region back into a frame of the `reference` tensor's height and width, at the `top`/`left` offset of the `Crop` that cut the region, with `fill_value` (default 0) elsewhere. Without it a pipeline that crops to a region of interest ends in a map of the crop's size, which CuvisNEXT cannot overlay: it shows an unconnected output whose port name ends in `scores` as a heatmap only when it is a single-channel map of the frame's size. It runs at VAL, TEST and INFERENCE (`EXECUTION_STAGES` on the class), like the score nodes that feed it, such as cuvis-ai-unet's `SegmentationAnomalyScore`: during TRAIN a training graph usually feeds the model random patches whose position does not match the crop. A map that does not fit into the frame raises instead of being clipped; so do an empty map, a batch size that differs from the reference's and a tensor of the wrong rank. The placement is one `F.pad`, so the node is differentiable and traces with `torch.export`.
- The README documents the two standalone nodes `Crop` and `ScoreUncrop`, and the local manifest example lists both.

## 0.5.1 - 2026-12-03

- `AugmentationCompose` declares its catalog category (`transform`) and tags (`augmentation`, `mask`, `torch`, `training`) on the class, as `Crop` does. A plugin manifest generated from the classes (`emit_metadata` in cuvis-ai-core) listed the node under `unspecified` and without tags; the manifest shipped with cuvis-ai carried both by hand. The first line of the class docstring, which a generated manifest takes as the node's summary, now says that the node augments during training only.

## 0.5.0 - 2026-11-05

- `RandomForegroundBiasedCrop` takes `samples_per_input` (default 1): N foreground-biased crops from every input sample, so `B` inputs give `B * N` crops with the crops of one input next to each other, each with its own offset and its own foreground draw. This is MONAI's `num_samples` pattern: the data module hands each frame over once and the crops multiply inside the graph, where cuvis-ai-core's `samples_per_frame` repeats the frame in the loader and reads it once per crop. In deterministic mode the nnU-Net rule applies per input for `N > 1` (the last `N - round(N * (1 - fg_percent))` crops of every input are forced). `samples_per_input=1` keeps the crops and the RNG stream of 0.4.3 bit for bit. Statistics nodes stay upstream of `AugmentationCompose`, so they see whole frames.

## 0.4.3 - 2026-09-04

- `AugmentationCompose` relies on the class default `EXECUTION_STAGES = {ALWAYS}` (cuvis-ai-core 0.14.1 honors class-level declarations) and no longer injects or warns about an `execution_stages=` constructor argument; stage gating stays inside `forward`. Floors `cuvis-ai-core>=0.14.1`.

## 0.4.2 - 2026-08-31

- Scoped the torch cu128 index pin to a `cuda` dependency group (installed by default in this checkout). This corrects 0.4.1's claim that the tables were local-development-only: uv DOES read a git dependency's `[tool.uv.sources]`, so the unscoped pin leaked into every composed child environment pulling this plugin from git and collided with the host-mirrored torch index there (cu130 on a Jetson Thor host). Consumers never install a dependency's groups, so the scoped pin binds nothing outside this checkout. The committed lock now resolves torch from the cu128 index; CI drops `--no-sources` from its `--locked` invocations accordingly. On an aarch64 checkout, sync without the pin: `uv sync --no-default-groups`.

## 0.4.1 - 2026-08-20

- Documented the torch cu128 index tables as local-development-only: installs of this package as a git or registry dependency never read them, the committed lock is resolved without these sources, and composed child environments mirror the host's torch build (cuvis-ai-core >= 0.12.1).

## 0.4.0 - 2026-08-13

- Added `Crop` node (`cuvis_ai_augment.node.crop.Crop`): a deterministic fixed-rectangle spatial crop of a `[B, H, W, C]` cube and its optional paired `[B, H, W]` mask. Bounds use Python-slice semantics (`data[:, top:bottom, left:right, :]`) with `None` meaning open-ended, so the defaults are an identity passthrough. Unlike the stochastic crops inside `AugmentationCompose` (TRAIN-only), `Crop` is a standalone preprocessing node registered `execution_stages={ALWAYS}` with no internal stage gate — a deterministic crop is meant to apply identically at train/val/test/inference. Cropped outputs are returned `.contiguous()`. Constructor validates `bottom > top`, `right > left`, and non-negative `top`/`left`.
- Added `RandomForegroundBiasedCrop` (spatial family): fixed-size crop with nnU-Net-style class-balanced foreground oversampling — the last `B - round(B * (1 - fg_percent))` samples of each batch (nnU-Net's `get_do_oversample` rule) are centered on a random pixel of a random foreground class (clamped to bounds); remaining samples and foreground-free/mask-less batches behave exactly like `RandomSpatialCrop`, RNG stream included. `fg_labels` restricts which labels count as foreground (default `> 0`); `probabilistic=True` switches the forced subset to an independent per-sample Bernoulli draw (required for batch size 1, where the deterministic rule rounds to zero forced samples, and usable as a stochastic 50/50 augmentation).

## 0.3.3 - 2026-07-17

- Require `cuvis-ai-schemas>=0.8.0` and `cuvis-ai-core>=0.11.2`, adopting the released cuvis-ai-next framework versions.

## 0.3.2 - 2026-06-24

- **`AugmentationCompose` no longer silently augments val/test/inference data** (issue #8). The class-level `execution_stages = {ExecutionStage.TRAIN}` declaration was being shadowed by `cuvis_ai_core.node.Node.__init__`'s unconditional write to `self.execution_stages`, leaving the instance with `{ALWAYS}` — so the node ran at every stage and applied random transforms to val/test cubes. Empirically this corrupted pixel-level evaluation (pixel AUROC at val dropped from ~0.97 to ~0.54 in a Dinomaly2 anomaly-detection pipeline). The fix moves TRAIN-only enforcement *inside* `forward` via a Context stage check, keeping the node ALWAYS-routable so cuvis-ai-core's pipeline still wires its output port to downstream consumers. At val/test/inference the node is now a true identity passthrough; `forward` without a Context (standalone unit-test use) still applies transforms.
- `AugmentationCompose.forward` now accepts an optional `context: Context | None = None` parameter; called inside a cuvis-ai-core pipeline, the runtime passes a `Context(stage=...)` automatically.
- **Warns on an explicit `execution_stages` override.** Passing any non-`{ALWAYS}` set re-introduces the filter-then-no-route problem (the node is dropped from the pipeline at non-matching stages, leaving downstream consumers of its output ports without a producer), so the constructor now emits a `UserWarning` rather than honoring it silently.
- Updated the tutorial notebook takeaway (and its generator and rendered HTML) that still described the node as `execution_stages={TRAIN}`; it now documents the ALWAYS-routable, internally-gated behavior.

## 0.3.1 - 2026-06-24

- Commented out the local `[tool.uv.sources]` `cuvis-ai-core` editable path so the released tag no longer carries a machine-specific source. The lock is unchanged (already generated `--no-sources`); the path stays as a commented dev-only override.
- Added a release gate that rejects any active local `[tool.uv.sources]` path entry, so a local override cannot ship in a tag again.

## 0.3.0 - 2026-06-24

- Migrated `examples/plugins.yaml` to the bare `name:` + `capabilities:` manifest shape required by cuvis-ai-schemas 0.7.0; dropped the retired nested `plugins:/provides:` wrapper.
- Adopted the cuvis-ai-core `register_plugin(path)` API (renamed from `load_plugins`) in the manifest-loading test.
- Require `cuvis-ai-core>=0.10.0` and `cuvis-ai-schemas>=0.7.0`, adopting the released framework versions; relocked against them with `--no-sources`, which drops the unused `cuvis` / `cuvis-il` SDK transitives the old core floor pulled.
- Switched to setuptools-scm tag-driven versioning; the package version now derives from the git tag, with `fallback_version` covering shallow CI checkouts.
- Added the `cuvis_ai_compat.yml` dependency-compatibility gate (audits the plugin's deps against the cuvis-ai-core lock on dependency PRs and a weekly cron).
- Repointed the `[tool.uv.sources]` cuvis-ai-core editable override at the canonical core checkout.

## 0.2.0 - 2026-05-15

- Added the spectral family (`GaussianBandNoise`, `RandomBandDropout`), photometric family (`MultiplicativeIlluminationScaling`), and mixing family (`Cutout`), drawn from the HSI augmentation literature (Nalepa 2019; Ahmad 2024; Roddan 2024; DeVries & Taylor 2017).
- Threaded an optional `wavelengths: list[float] | None = None` argument through `Transform.__call__` and the `AugmentationCompose` `wavelengths` hparam (backward-compatible default; reserved for future wavelength-aware transforms), and added the `Transform._validate_wavelengths` helper.
- Reorganised transforms by family on disk (`spatial.py` / `spectral.py` / `photometric.py` / `mixing.py`); no public symbol moves, all still resolve through `TRANSFORM_REGISTRY` by name.
- Migration: external `Transform` subclasses registered via `extra_transform_modules` must add `wavelengths: list[float] | None = None` to their `__call__` signature (wavelength-agnostic transforms can ignore it).
- Grew the test suite to 90 tests (~99.5% coverage on `cuvis_ai_augment/`).

## 0.1.1 - 2026-05-13

- Added the tutorial notebook `notebooks/use_cases/lentils_augmentation.ipynb` (HuggingFace lentils dataset loader, per-transform 3-band visualisations, Colab-runnable) and the `notebooks` optional-dependency group.
- Added coverage-gap tests, README badges, and the Tutorial / Node API / Compatibility / Acknowledgments sections.
- Corrected the `0.1.0` date and removed the superseded `docs/main-repo-manifest-snippet.yaml`.

## 0.1.0 - 2026-05-13

- Initial release: `AugmentationCompose` node plus four spatial transforms (`RandomHorizontalFlip`, `RandomVerticalFlip`, `Random90Rotate`, `RandomSpatialCrop`) operating on `(B, H, W, C)` float32 cubes and paired `(B, H, W)` masks.
- `execution_stages = {ExecutionStage.TRAIN}` so augmentation is a no-op at val/test/inference; `extra_transform_modules` lets external packages contribute transforms via the same `@register` decorator.
- Added the demo pipeline `configs/pipelines/demo_augment.yaml` and a visual-check notebook.
