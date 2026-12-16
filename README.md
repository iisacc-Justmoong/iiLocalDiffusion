# iiLocalDiffusion

See [Build and resource layout](docs/BuildLayout.md) for dependency sources,
build outputs, and the scope of clean-layout checks.

[Selection-based image generation](docs/image-filter-generation.md) provides
typed C++ and Python filter requests, backend capability resolution, masked
conditioning, native execution, and detached patch/full-image outputs.

[Model inspection and user modality overrides](docs/ModelInspection.md) separate
storage roles from image/video/audio/language outputs. LTX 2 single-file packages
are recognized from bounded metadata and run through the [native video adapter](docs/NativeVideo.md),
without introducing Qt dependencies or changing the image ABI.

[Windows build and execution](docs/WindowsBuildAndRun.md)

Windows model signatures snapshot their change token through iiFileProviderNative
0.8.2 under its metadata publication lock. Provider preview metadata therefore does
not invalidate an unchanged model, while content edits with restored timestamps
still invalidate the cache. `InferenceCacheTests` covers both operations.
Windows signatures use the serialized native change clock instead of a separate
mtime sample, because NTFS alternate-stream publication restores mtime after its
write. The normalized clock still detects restored-mtime content edits.
The installed-consumer test inherits the SDK build configuration and on Windows
loads DLLs from its relocated installation before other SDK installations.
Worker test fixtures use provider temporary directories so cleanup cancels queued
preview work before removing their outputs, including Windows NTFS companions.
Hash-only resource audits load tensor libraries only when an embedding source
requires tensor verification. Text encoder identity checks work without PyTorch.

Package release: **0.6.2** (2026-10-19). That patch packaged its then-current
source snapshot; build, test and installation evidence is recorded in the SDK
patch-release report. Earlier versioned feature notes remain historical.

The current development source is **0.6.3**. Its video request planning removes
the former fixed duration/frame ceiling and default encoding timeout. A staged
worker includes `iild-generate.capabilities.json` for consumers to discover this
contract without running the worker. Model, numeric, codec and system limits
remain; this source version is not a claim of an installed or published release.


The installed and source-default generation catalogs contain no pretrained model
weights, negative embeddings, LoRAs, text encoders, or VAE fallbacks. Callers
supply a complete model or the required components explicitly. An independently
managed catalog can still be selected explicitly; see [generation resources](docs/generation-defaults.md).

LoRA loading also covers generic SD2/SD3/FLUX and other built-in Diffusers image
pipelines with compatible adapter loaders, plus SD/SDXL/FLUX Deforum frames.
Family-specific defaults, activation checks, and examples are described in
[the LoRA contract](docs/lora.md). A selected SDXL adapter requires an
SDXL base; other architectures use their own compatible adapters.

App consumers can also use [in-process native image inference](docs/native-image-generation.md), including iOS builds with `IILD_ENABLE_NATIVE_DIFFUSION=ON`, and [pluggable image upscalers](docs/native-image-generation.md#업스케일러-호환성-계약) with Hires integration, tiled SRVGG/SwinIR CPU and optional Metal, DirectX 12, and Vulkan acceleration, resource limits and cancellation.

See [architecture-aware backend routing](docs/backend-routing.md) for SD1/2/XL/3,
FLUX.1/Krea, FLUX.2/Klein, Z-Image, Qwen Image, Chroma, Krea 2 and Anima,
split checkpoint components, native APIs and unified output publication.

The [iisacc Krea 2 ecosystem contract](docs/krea2.md) separates Raw/Turbo defaults,
FP32/BF16 reference execution, compatible VAE/text conditioning, reproducible
flow schedules, and the additive native V3 sampling API.
Krea 2 packages require a caller-supplied compatible text encoder and tokenizer
when those components are absent from the selected model.

App consumers can use [resident inference sessions](docs/inference-worker.md)
through `iild-generate --worker` to reuse Python initialization, unchanged model
hashes and compatible prepared image pipelines across sequential requests.

[Local model merging](docs/model-merging.md) is available through `iild-merge`
and Python `merge_models(base_model, additional_model, ...)`. Both model inputs
are required; weights and further models are optional. It supports weighted sums
and direct weighted subtraction of matching checkpoints or Diffusers packages,
with one or more LoRAs as additional materials, including checkpoint/LoRA mixtures.
LoRA deltas are fused into the output; originals and source/output provenance are preserved.

[DiT-standard conversion](docs/model-conversion.md) is available through
`iild-convert`. A user-selected Tsubaki checkpoint defines the executable output
contract; SD 1.5, SDXL/Haruka/Hoshino/Illustrious, DiT/Tsubaki and Reference Pro
sources are normalized to that contract so the resulting DiT checkpoints can be
fed directly to `iild-merge`.

iiLocalDiffusion is a C++ runtime for assembling local generative-model
components and orchestrating inference. It does not implement tensor storage,
matrix multiplication, convolution, attention kernels, or device command
execution.

The current `0.3.0` milestone recognizes three pinned Diffusers reference
contracts: Stable Diffusion v1, Stable Diffusion XL Base 1.0, and
FLUX.1-schnell. Its inspector validates metadata and artifact paths without
loading tensors. Native component computation uses MLX 0.32.2 with Metal
or CUDA, or optional LibTorch with AMD ROCm: `LinearLayer` executes batched neural operations from caller-provided
or named safetensors weights. `CoreMLModel` executes explicitly supplied
compiled Core ML components with Neural Engine plan checks. CUDA Tensor Core
eligibility and FP16/BF16/TF32 policies are exposed separately from measured
hardware utilization. Complete image generation remains in the
independent Python oracle, not the C++ library.

## Install for local use

From this repository, install into `~/.local/SDK/iiLocalDiffusion`:

```bash
./install.sh
"$HOME/.local/SDK/iiLocalDiffusion/bin/iild-run" devices
"$HOME/.local/SDK/iiLocalDiffusion/bin/iild-generate" --list-base-models
```

The installer builds Release, runs CTest, installs the C++ package and Python
entry point, and reuses the existing local Python environment and model/runtime
cache. It preserves configured native backend options. See
[local installation](docs/installation.md) for the prefix layout, CMake consumer
setup, interpreter selection, and the source/runtime paths to retain.

## Build and test

Requirements:

- CMake 3.31 or newer
- a C++23 compiler
- iiSDKCore 0.20 Contracts and iiFileProvider Native 0.8.2
- pkg-config
- json-c 0.18 or newer
- for the default native runtime: Apple Silicon with the Xcode Metal compiler,
  or Linux with a CUDA toolkit, cuDNN, and BLAS/LAPACK development libraries
- for Apple Core ML support: a macOS SDK exposing Core ML's macOS 14.4 APIs
- for optional Radeon execution: a compatible HIP-enabled LibTorch SDK (2.x, >=2.9), AMD driver and supported GPU/OS

The build prefers json-c's CMake package and falls back to pkg-config. MLX and
its source dependencies are fetched at pinned versions and archive hashes.
On Apple Silicon, `xcrun metal --version` must succeed; merely installing the
command-line shim is insufficient. See [hardware setup](docs/hardware-compute.md).

Use only the repository's `build/` directory:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Debug
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

The test suite also installs the library under `build/`, relocates the prefix,
configures a clean consumer with `find_package(iiLocalDiffusion)`, and runs
both metadata inspection and native computation. For a metadata-only build,
configure with `-DIILD_ENABLE_MLX=OFF -DIILD_ENABLE_COREML=OFF -DIILD_ENABLE_LIBTORCH=OFF`.
On macOS, CTest removes inherited `DYLD_*` library/framework overrides within
test processes so an older installed SDK cannot replace the newly built or
relocated library. The user's shell configuration is not modified.

Discover hardware and execute a verified native batched linear operation:

```bash
./build/iild-run devices
./build/iild-run compute
```

Native computation and Python generation default to GPU-required automatic
selection: an available CUDA/ROCm GPU, otherwise Metal. CPU is used only when
explicitly selected, either alone or as an opt-in cooperating device. An
unavailable accelerator or failed operation is not
silently retried on CPU. Metal/CUDA/ROCm are backends; MLX and LibTorch are runtimes,
not device-name aliases. See [hardware compute](docs/hardware-compute.md)
for the C++ API, platform options, verification, and remaining limitations.

Radeon uses `--device rocm`. The Python path requires an AMD HIP PyTorch
distribution; native C++ additionally enables `IILD_ENABLE_LIBTORCH=ON` with
that SDK's CMake package. Model/VAE/LoRA/ControlNet arguments, CPU prompt encoding, and
RAM offload remain available. See [Radeon setup and hardware checks](docs/radeon-rocm.md).

Use CPU and GPU together, with weights retained in RAM and bounded GPU staging:

```bash
./build/iild-run compute --cpu-share 0.25 --weight-storage ram --gpu-weight-mib 64
```

The CPU computes a share of the linear layer's output features, concurrently
with the GPU's remaining share. RAM stores weights; it is not an arithmetic
device. The budget limits a staged weight/bias block, not total process memory.

Use eligible matrix precision or an explicitly compiled Neural Engine component:

```bash
./build/iild-run compute --precision fp16
./build/iild-run neural-compute --model /absolute/path/component.mlmodelc
```

Core ML defaults to CPU + Neural Engine, with at least one ANE-preferred
operation required in its anticipated plan. This is independent of MLX and
does not move the Python diffusion pipeline onto ANE. See
[Neural Engine / Tensor Cores](docs/neural-accelerators.md) and
[named-weight conversion](reference/coreml/README.md).

Inspect a local Diffusers model package:

```bash
./build/iild-run inspect /path/to/diffusers-model-package
```

The repository includes a metadata-only fixture for a quick CLI smoke test:

```bash
./build/iild-run inspect tests/fixtures/sd-v1-manifest
./build/iild-run inspect tests/fixtures/sdxl-base-manifest
./build/iild-run inspect tests/fixtures/flux1-schnell-manifest
```

Those fixtures contain placeholder files, not model tensors. Likewise, a
successful `inspect` result means that metadata and required artifact paths are
consistent; it does not mean the weights were parsed or inference succeeded.

## Python reference oracle

Model inputs have three explicit locations: `--model-path PATH` (legacy `--model`),
`--model-api URL`, or `--model-cloud OWNER/MODEL --model-provider PROVIDER`.
API/cloud sources evaluate the model remotely without downloading weights.
See [model sources](docs/model-sources.md) for supported protocols and Python/JSON inputs.

Image and video generation use a fresh random base seed when `--seed` is omitted.
Preset/checkpoint and LTX requests retain the seed in their resolved configuration
and output metadata for replay. An explicit
seed (including zero) is preserved; batches and animations retain their configured
seed-stride and frame/shot policies. See [generation parameters](docs/generation-parameters.md).

Video requests default to a caller-supplied **LTX** model followed by a
**frame Interpolator**, with a final rate of 24 FPS and source spacing of 2.
Set `--interpolation-factor 2..8` to change the spacing. The second stage uses
existing FFmpeg motion compensation and needs no additional model. It preserves
the output duration, LTX source anchors and storyboard cuts.
**FPS <= 12 or GIF output** allows image-model animation: auto selection uses
Deforum, or Interpolator when end prompt/seed inputs are present. Both image
animation modes default to 12 FPS and reject higher-FPS MP4 requests, including
explicit backend/Python calls. See [local model and video selection](docs/local-model-generation.md)
for the routing table, GIF timing and matching model arguments.

[Interpolator video generation](docs/interpolator-video.md) is available through
`iild-generate --backend interpolator`. It blends start/end prompt embeddings
and seeded initial noise, then diffuses every frame with the existing
SD/SDXL/FLUX.1 model runtime. Set `--end-prompt` and/or `--end-seed`; omission
holds the corresponding starting value. Verified MP4/GIF, PNG frames and tensor/
sampling provenance share the video output layer with Deforum. This mode needs
the existing Diffusers environment and FFmpeg/FFprobe, with no OpenCV dependency.

[Deforum 2D video generation](docs/deforum-video.md) is available through
`iild-generate --backend deforum` (or the preset runner's `--animation-mode 2D`).
It applies scheduled camera transforms and img2img diffusion to each preceding
frame, reusing SD/SDXL/FLUX.1 model components, LoRA and static ControlNet.
The output includes a verified H.264 MP4 or GIF, lossless PNG frames and per-frame
sampling/provenance records. Install the optional
`reference/diffusers/requirements-deforum.txt` and provide FFmpeg/FFprobe.
See the linked guide for keyframes, supported combinations and 2D scope.

[Generation I/O and composition](docs/generation-composition.md) supports explicit
diffusion, rectified flow, flow matching, autoregressive and mixed stage contracts.
The native `Generation/GenerationIO.hpp` API validates/routes owned host tensors;
Python adapters connect loaded Diffusers and Transformers runtimes, including
explicit tokenizer/latent bridges. Generic generation can preserve latent,
token and text outputs with reusable safetensors descriptors. Existing full
neural generation remains in the selected Python/backend runtime.

The unified `reference/generate.py` entry point routes Civitai base-model names
to local generation backends. Its pinned catalog describes 104 selected base
types: 79 local, 23 hosted and 2 unknown. Catalog coverage is distinct from
successful inference. Illustrious, NoobAI (including a v-prediction preset),
Pony, FLUX.1 dev and FLUX.1 Krea use the extended image oracle. Other built-in
Diffusers pipelines and explicit local ComfyUI API workflows provide additional
image, video, audio and 3D execution paths.

Unified model merges publish one portable `.iildmodel` ZIP64 stored file rather
than a directory. The same file is a Society catalog item, a native generation
input, and—when it contains exactly one checkpoint stage without pending
LoRAs—a weighted-merge input. Legacy directory packages remain read-compatible.

Weighted merging also provides the explicit `--checkpoint-policy common-layer`
escape hatch for experiments such as Flux/Krea with incompatible namespaces,
shapes or INT8 storage. It projects foreign tensors onto the base layout and is
guaranteed only to preserve the base file contract, not image quality or semantic
equivalence. Strict compatibility remains available with `strict`.

Downloaded SD 1.x and SDXL checkpoints automatically run in the SDK's
Diffusers/PyTorch process with bundled offline configuration and tokenizers.
Image, Deforum/Interpolator and LTX video generation do not require ComfyUI.
Existing graph/GGUF recipes remain available through the explicit optional
`--backend comfyui-local` backend. No model weights are bundled or downloaded
at inference time. See [standalone usage](docs/local-image-generation.md),
[optional managed workflows](docs/managed-comfyui-image.md), and
[file inspection](docs/downloaded-models.md).

```bash
python3 reference/generate.py --list-base-models
python3 reference/generate.py --base-model Illustrious --print-config --model /absolute/path/image-diffusers
reference/diffusers/.venv/bin/python reference/generate.py \
  --model /path/illustrious.safetensors --prompt "a red cube" --device mps
reference/diffusers/.venv/bin/python reference/generate.py --model-config /absolute/path/model-config \
  --base-model NoobAI --preset noobai-v-pred --model /path/noobai.safetensors
reference/diffusers/.venv/bin/python reference/generate.py \
  --backend diffusers --model /path/local-diffusers-package --prompt "a red cube"
python3 reference/generate.py --backend comfyui \
  --workflow /path/workflow-api.json --validate-only
```

See the [Civitai catalog](docs/civitai-models.md),
[derived model contracts](docs/model-families.md),
[generic Diffusers runner](docs/generic-diffusers.md), and
[local workflow runner](docs/comfyui-generation.md). A workflow needs installed
nodes and matching weights; a catalog entry alone is not a compatibility
guarantee. C++ metadata inspection retains its original three contracts.

The Python tools under `reference/diffusers/` are a validation oracle, not a
runtime dependency of the C++ library. They pin both the package versions and
the Hugging Face model revision used by the project's fixed red-cube fixture.

All supported generation values are exposed as CLI options, a typed JSON
`--config`, and Python `resolve_request()`, with shared/preset defaults for
optional values. An explicit model source is required. `generate.py --print-config` shows
the complete resolved values
without model downloads or a Torch installation. Sampling, scheduler settings,
secondary prompts, batching/seeds, dtypes, memory policies and optional
latent/embedding files are covered in [generation parameters](docs/generation-parameters.md).

```bash
uv venv reference/diffusers/.venv --python 3.14
uv pip install \
  --python reference/diffusers/.venv/bin/python \
  -r reference/diffusers/requirements.txt

reference/diffusers/.venv/bin/python \
  reference/diffusers/inspect_pipeline.py

reference/diffusers/.venv/bin/python \
  reference/diffusers/generate.py --model /absolute/path/image-diffusers

reference/diffusers/.venv/bin/python \
  reference/diffusers/inspect_pipeline.py --preset sdxl-base

reference/diffusers/.venv/bin/python \
  reference/diffusers/generate.py --preset sdxl-base --model /absolute/path/image-diffusers

reference/diffusers/.venv/bin/python \
  reference/diffusers/inspect_pipeline.py --preset flux1-schnell

reference/diffusers/.venv/bin/python \
  reference/diffusers/generate.py --preset flux1-schnell --model /absolute/path/image-diffusers
```

The generation default is `--device auto`; explicit choices include
`--device metal` (alias `mps`), `--device cuda`, `--device rocm`, and diagnostic `--device cpu`.
GPU preflight and the actual pipeline execution device are recorded in the
image sidecar. The Python oracle still uses PyTorch, independently of MLX.
CUDA defaults also permit TF32 on eligible Ampere-or-newer NVIDIA GPUs;
`--no-cuda-tf32` selects IEEE FP32 math without disabling FP16/BF16 Tensor
Core kernels. Eligibility and applied policy are recorded, not inferred
instruction utilization.
HIP uses Torch's `cuda` namespace internally but records the actual backend
as `rocm`, never NVIDIA. TF32 switches are rejected on AMD; use
`requirements-rocm.txt` after installing the correct vendor Torch wheel.

To compute text embeddings on CPU and store inactive weights in RAM while
keeping image denoising/decoding on the selected GPU:

```bash
reference/diffusers/.venv/bin/python reference/diffusers/generate.py --model /absolute/path/image-diffusers \
  --preset sdxl-base --cpu-text-encoding --cpu-threads 4 --offload model \
  --output resources/outputs/reference/sdxl-cpu-ram.png
```

`--offload auto|none|model|sequential` controls weight residency separately from
CPU arithmetic. Existing model/VAE/LoRA/ControlNet inputs compose with these options.
Full CPU-only generation remains available through `--device cpu`.

Replace model, VAE, and LoRA weights independently during generation:

```bash
reference/diffusers/.venv/bin/python \
  reference/diffusers/generate.py --model-config /absolute/path/model-config \
  --preset sdxl-base \
  --model /absolute/path/to/sdxl-checkpoint.safetensors \
  --vae /absolute/path/to/sdxl-vae.safetensors \
  --lora /absolute/path/to/sdxl-style.safetensors \
  --lora-scale 0.75
```

The generation oracle accepts local single-file weights as well as the
existing local Diffusers-directory inputs. `--model-config` is required for a
single-file model and selects its local configuration and auxiliary components. SD 1.5 and
SDXL accept original-format checkpoints or denoiser-only files, while FLUX
accepts a transformer-only file. Each file must match the selected model
family. Both `.safetensors` and the local `.safetensor` spelling are accepted;
pickle checkpoints are not. This does not add single-file loading or image
generation to the C++ inspector. See
[`docs/model-inputs.md`](docs/model-inputs.md) for the full contract.

Apply a local LoRA to an explicitly supplied local base model:

```bash
reference/diffusers/.venv/bin/python \
  reference/diffusers/generate.py --model /absolute/path/image-diffusers \
  --preset flux1-schnell \
  --lora /absolute/path/to/adapter.safetensors \
  --lora-scale 0.75 \
  --output resources/outputs/reference/flux-lora.png
```

No adapter is bundled or selected automatically. Supply a local adapter file
or a local directory with an exact safetensors filename. See
[`docs/lora.md`](docs/lora.md) for the complete input and provenance contract.

Load learned Textual Inversion tokens and reference them in prompt text:

```bash
reference/diffusers/.venv/bin/python reference/diffusers/generate.py --model /absolute/path/image-diffusers \
  --preset sd15 \
  --text-embedding /absolute/path/to/style.safetensors \
  --text-embedding-token '<style>' \
  --prompt 'a ceramic cup in <style> style'
```

`--text-embedding` accepts one or more local learned-token files and works
with SD 1.5, SDXL and FLUX, including ControlNet, CPU prompt encoding and
Hires Fix. Token names and target encoders can be selected explicitly.
The existing `--embeddings` option instead supplies completed prompt
tensors; the two input modes cannot be combined. See
[learned text embeddings](docs/text-embeddings.md) for file formats,
multi-vector tokens and encoder selection.

Add one ControlNet with a prepared conditioning image:

```bash
reference/diffusers/.venv/bin/python reference/diffusers/generate.py --model /absolute/path/image-diffusers \
  --preset sd15 \
  --controlnet /absolute/path/to/sd15-controlnet-package \
  --control-image /absolute/path/to/prepared-canny.png \
  --controlnet-scale 0.8
```

The SD1/SDXL/FLUX family presets support a compatible single ControlNet from a local
Diffusers component package or local safetensors
file with its component configuration. Omitting `--controlnet` disables it;
when selected, strength defaults to 1.0 for the full denoising interval.
Inputs must already be the model's expected edges, depth, pose, or other
condition; no detector runs automatically. The default filename adds
`-controlnet`, and sidecars record weight/configuration/image hashes and
control settings. Model, VAE, LoRA, CPU prompt encoding, and RAM offload
remain composable. See [ControlNet inputs and limits](docs/controlnet.md).

The separate [generic Diffusers runner](docs/generic-diffusers.md) also composes
FLUX.1, SD1, SDXL and Qwen Image ControlNet components from local directories or single
safetensors files, reuses native Canny preprocessing, offers offline relative depth
estimation with a separately supplied local Depth Anything model,
and supports FLUX.2 Fun ControlNet, Krea 2 expanded-input Control-LoRA and the
MOSS-Image color/depth adapter with local weights and prepared hints. Those
three adapters require a seed and resident weights, and cannot be combined with
a second LoRA. Krea 2 control inputs use FP32 normalization before the chosen
model precision. MOSS depth hints are converted to grayscale and replicated across
RGB channels; the explicit depth preprocessor can estimate a map from a photograph.
The upstream Krea 2 depth model is not bundled and its weights are noncommercial.
Published adapter headers and tiny numerical models are checked;
full pretrained model generation remains separate validation work.

Add Hires Fix for repeated refinement with every preset, including runs
with ControlNet, LoRA, or a replacement VAE:

```bash
reference/diffusers/.venv/bin/python reference/diffusers/generate.py --model /absolute/path/image-diffusers \
  --preset sd15 --width 512 --height 512 \
  --hires-fix --hires-passes 2 --hires-scale 2 --hires-upscaler lanczos \
  --hires-denoising-strength 0.35 --hires-steps 30 \
  --hires-save-base
```

This generates at 512 × 512, then resizes and refines at 1024 × 1024 and
2048 × 2048. Each refinement uses the preceding output and repeats the same
settings with fresh scheduler and generator state. `--hires-passes` defaults
to 1 when enabled; `--hires-scale` applies per pass. Explicit HiRes dimensions
instead select the first refinement size, whose per-axis factors repeat.
Hires Fix is enabled by default: without explicit resize overrides, dimensions
are the final target and base generation uses half of each axis. An explicit
`--hires-scale` or `--hires-width/height` selects the resize chain above;
`--no-hires-fix` requests a single pass. Hires adds `-hires` to default
filenames. Only the final refinement is saved unless `--hires-save-base`
also preserves the original base image. Sidecars retain ordered stage
records and requested/completed refinement counts. Strength selects the
active portion of each schedule, so `--hires-steps` is not the active step
count. The managed local checkpoint backend also supports repeated HiRes
with its documented resize/strength/steps options. See the
[Hires Fix contract](docs/hires-fix.md) for defaults, composition, metadata,
and quality-validation limits.

Local generation requires an explicit `--model-path`/`--model`; model downloads are outside
the generation request. Generated outputs default to `resources/outputs/reference/`, keeping the
source tree and the system disk free of multi-gigabyte model caches. See
[`reference/diffusers/README.md`](reference/diffusers/README.md) for the exact
commands and limitations.

See [local model arguments](docs/local-model-generation.md) for the required
model/component paths and offline generation contract.

## Temporal video generation

Generate video from text or image keyframes with a temporal diffusion model:

```sh
reference/diffusers/.venv/bin/python reference/generate.py --model /absolute/path/ltx-diffusers \
  --backend video --prompt 'A glass bottle glints in warm sunlight.' \
  --camera dolly-in --duration 5 --output resources/outputs/reference/bottle.mp4
```

The LTX video backend supports first/last image conditions, camera-preset mixes
and JSON shot plans with previous-shot continuity. It records model and input
provenance and verifies the encoded MP4. See [temporal video generation](docs/temporal-video.md)
for configuration, licensing, hardware requirements and validation scope.

## Project boundaries

The ownership boundary, dependency decisions, tensor contracts, and explicit
non-goals are recorded in:

- [`docs/architecture.md`](docs/architecture.md)
- [`docs/stable-diffusion-v1.md`](docs/stable-diffusion-v1.md)
- [`docs/stable-diffusion-xl.md`](docs/stable-diffusion-xl.md)
- [`docs/flux1-schnell.md`](docs/flux1-schnell.md)
- [`docs/model-inputs.md`](docs/model-inputs.md)
- [`docs/lora.md`](docs/lora.md)
- [`docs/text-embeddings.md`](docs/text-embeddings.md)
- [`docs/controlnet.md`](docs/controlnet.md)
- [`docs/hires-fix.md`](docs/hires-fix.md)
- [`docs/hardware-compute.md`](docs/hardware-compute.md)
- [`docs/neural-accelerators.md`](docs/neural-accelerators.md)
- [`docs/dependencies.md`](docs/dependencies.md)

## License

SPDX-License-Identifier: Apache-2.0

The original code and documentation in iiLocalDiffusion are distributed under
the Apache License 2.0. See [LICENSE](LICENSE)
for the full license text.

Third-party code, libraries, tools, and model weights retain their respective
licenses. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for dependency
notices. The SD 1.5 reference uses CreativeML OpenRAIL-M, SDXL Base 1.0 uses
CreativeML Open RAIL++-M, and FLUX.1-schnell uses Apache-2.0; no model weights
are stored in this repository.

Native progress now distinguishes weight loading, denoising and image decoding. The pinned backend patch and cooperative cancellation/deadline contract are described in [native-image-generation.md](docs/native-image-generation.md).

The native image worker preloads the selected checkpoint into anonymous memory and must not reread its weights during denoising, Hires refinement, or reuse of the same resident context. A failed resident preload stops generation instead of falling back to file-backed streaming. An explicitly authorized Q8/VAE F16 derivative may be prepared once and reused while the original remains unchanged. Operating-system swap can still cause physical disk I/O. The contract, intentionally separate legacy APIs, and regression tests are described in the [native documentation](docs/native-image-generation.md#체크포인트-반복-읽기-금지-계약).

`generateNativeImageWithBackend` adds explicit CPU-only image inference for consumers with a background CPU grant and no GPU access. Existing APIs keep automatic placement and ABI layouts. See [native execution](docs/native-image-generation.md#explicit-cpu-execution-for-background-tasks) for resource and cache behavior.

Native VAE validates the full tensor structure before mounting, and automatically adjusts the SDXL tile size according to the memory budget. Abnormal latent values and decoding values are blocked as errors before saving to RGB. Policies and methods for comparing actual weight values are recorded for [VAE validation and automatic optimization](docs/native-image-generation.md#vae-마운트-검증과-자동-최적화).
## Native model packaging

The Qt-free `iiLocalDiffusion::ModelPackaging` module bundles a model folder,
safetensors shards, LoRA/VAE tensors and supporting tokenizer/configuration
assets into one verified safetensors container. GGUF components are retained
byte for byte and can be materialized as GGUF; ONNX model files are rejected. It streams weights
without casting them and provides
byte-identical original-file restoration. See [model packaging](docs/model-packaging.md)
for the format, C++ API, `iild-model-package` CLI and validation contract.

Model merging uses the reserved `.iild-merge-<tempfile token>` workspace beneath the output directory and removes it on normal success or failure. Society holds a parent temporary lease while merging; its container maintenance can recognize an abandoned workspace without deriving temporary names from a user filename.

<!-- workspace-docs:readme:start -->
## Documentation entry points

- Human overview: this English `README.md`.
- Agent instructions: [AGENT.md](AGENT.md).
- Human documentation: [documentation index](docs/README.md).
- Structured agent documentation: [agent index](docs/agent-index.json).
<!-- workspace-docs:readme:end -->

---
수정: Codex (GPT-6) · 2026-12-14 01:24 KST · 개발 소스 버전과 워커 능력 표기 설명
수정: Codex (GPT-6) · 2026-12-15 10:31 KST · 네이티브 워커의 체크포인트 재읽기 금지 계약 추가

## 작성·변경 기록

- 변경: Codex | 2026-12-14T01:24:50+09:00 | 개발 소스 버전과 워커 능력 표기 설명
- 변경: Codex | 2026-12-15T10:31:46+09:00 | 네이티브 워커의 상주 가중치와 재읽기 금지 계약을 추가한다.
