# Diffusers reference oracle

These scripts preserve a known-good implementation against which future C++
components can be compared. They are not called by the iiLocalDiffusion
library.

Complete Anima safetensors passed to `iild-generate --backend local` use the
SDK's native engine inside the persistent worker. Tensor inspection recognizes
the Anima denoiser before its embedded VAE. A VAE-only file remains a component;
an incomplete Anima reports missing companions. See the [worker contract](../../docs/inference-worker.md#complete-anima-checkpoints)
for supported arguments, cache residency, outputs and preview limitations.

When Qwen Image RGB, SDXL, FLUX.1, or FLUX.2 pipelines lack a VAE, the default VAE for the family is used automatically. The same fallback applies to SDXL/FLUX.1 presets and SDXL single checkpoints without a VAE. Omitting `--vae` is the default; to specify one explicitly, pass a local Diffusers VAE directory. An embedded VAE takes precedence, and the decoder fallback remains active with `--no-default-modifiers`. A compatible VAE is selected for each pipeline, excluding RGBA Layered. Refer to [revisions, hashes, redownload, and verification](../../docs/generation-defaults.md#vae-자동-폴백).

The unified launcher and image/video runners accept local `--model-path`
(legacy `--model`), direct `--model-api`, or remote `--model-cloud` with
`--model-provider`. See [model sources](../../docs/model-sources.md) for the API
protocol, cloud provider adapter and local postprocessing. Local-model examples
and tensor-loading contracts below continue to apply only to local sources.

For Civitai models, start with `reference/generate.py --list-base-models` and
`reference/generate.py --preset illustrious --model /absolute/path/image-diffusers --print-config` from the repository
root. Named variants and compatible architecture presets supplement the original
reference presets below. `generate_any.py` runs additional built-in Diffusers
pipelines; `comfyui_runtime.py` executes explicit local API workflows. See
[Civitai compatibility](../../docs/civitai-models.md),
[model families](../../docs/model-families.md),
[generic pipelines](../../docs/generic-diffusers.md), and
[ComfyUI workflows](../../docs/comfyui-generation.md).

## Reproducible environment

The verified host uses macOS arm64 and CPython 3.14. Create the environment on
the external workspace volume:

```bash
uv venv reference/diffusers/.venv --python 3.14
uv pip install \
  --python reference/diffusers/.venv/bin/python \
  -r reference/diffusers/requirements.txt
```

For AMD Radeon, use a separate environment under `resources/.state/reference-runtime/`, install the
GPU/OS-compatible HIP PyTorch wheel first, then install
`requirements-rocm.txt`. It reuses the common direct pins without imposing
the standard Torch version. The [Radeon guide](../../docs/radeon-rocm.md)
includes native C++ setup and platform limitations. A model-free check is:

```bash
python reference/diffusers/hardware.py --device rocm --dtype float16
```

Both scripts use the shared immutable presets in `presets.py`:

- Preset: `sd15` (default); Model revision: `451f4fe16113bff5a5d2269ed5ad43b0592e9a14`; Resolution: 512 x 512; Guidance: 7.5
- Preset: `sdxl-base`; Model revision: `462165984030d82259a11f4367a4eed129e94a7b`; Resolution: 1024 x 1024; Guidance: 5.0
- Preset: `flux1-schnell`; Model revision: `741f7c3ce8b383c54771c7003378a50191e9efe9`; Resolution: 1024 x 1024; Guidance: 0.0

They use only safetensors and disable remote code. The default cache is
`resources/.state/reference-cache/huggingface`, and the Xet chunk cache defaults to
`resources/.state/reference-cache/huggingface-xet`, not the system-volume Hugging Face cache.
Generated files default to `resources/outputs/reference/` and remain available
until explicitly removed. Cache contents can be removed when no process uses them.

Inspect and persist component configs without running denoising:

```bash
reference/diffusers/.venv/bin/python \
  reference/diffusers/inspect_pipeline.py
```

Generate the fixed 512 x 512 reference image:

```bash
reference/diffusers/.venv/bin/python \
  reference/diffusers/generate.py --model /absolute/path/image-diffusers
```

Inspect SDXL Base and generate its fixed 1,024 x 1,024 reference image:

```bash
reference/diffusers/.venv/bin/python \
  reference/diffusers/inspect_pipeline.py --preset sdxl-base

reference/diffusers/.venv/bin/python \
  reference/diffusers/generate.py --preset sdxl-base --model /absolute/path/image-diffusers
```

Inspect FLUX.1-schnell and generate its fixed 1,024 x 1,024 reference image:

```bash
reference/diffusers/.venv/bin/python \
  reference/diffusers/inspect_pipeline.py --preset flux1-schnell

reference/diffusers/.venv/bin/python \
  reference/diffusers/generate.py --preset flux1-schnell --model /absolute/path/image-diffusers
```

The official FLUX.1-schnell repository is gated even though its model license
is Apache-2.0. Accept its terms while signed in on Hugging Face, then make the
same account available to `huggingface_hub` before running these commands.

## Hardware policy

Generation defaults to `--device auto`, which requires an available CUDA,
ROCm, or Metal device. CUDA/HIP takes precedence; on Apple Silicon the PyTorch device is
`mps`. `--device metal` is an alias for `mps`. A CPU-only host must explicitly
select `--device cpu`; no automatic CPU fallback is permitted. An explicitly
unavailable accelerator fails instead of selecting another device.

Before loading large weights, a matrix-product preflight verifies the selected
device and dtype. The pipeline's actual `_execution_device` is checked after
placement/offload setup. `runtime.hardware` in the JSON sidecar records the
requested and selected device, backend, runtime, GPU flag, preflight result,
and no-fallback policy. `PYTORCH_ENABLE_MPS_FALLBACK=1` is rejected for Metal
runs. Out-of-memory or unsupported-kernel errors are not retried on CPU.

`--device rocm` requires an actual HIP build and usable AMD GPU. HIP uses
the Torch `cuda` device namespace, including for offload and CPU conditioning
transfers, but the sidecar records `backend: rocm` with AMD GPU/HIP properties.
Both TF32 CLI switches are NVIDIA-only and fail on ROCm; auto does not touch
NVIDIA precision setters on AMD. All existing model/VAE/LoRA/ControlNet, CPU text and
RAM offload options remain applicable.

This path uses PyTorch, not MLX. The separate C++ MLX component API and its
Metal/CUDA build options are documented in
[hardware-compute.md](../../docs/hardware-compute.md). A complete MLX diffusion
generator is not supplied by these scripts.

### NVIDIA Tensor Core policy

CUDA availability is not treated as proof of Tensor Cores. The oracle checks
device family and compute capability, excludes GTX 16-series and ROCm from
affirmative NVIDIA claims, and records FP16/BF16/TF32 eligibility at
`runtime.hardware.tensor_cores`. Kernel dispatch remains PyTorch's choice;
`usage_verified` stays false without an external kernel profile.

TF32 matrix/convolution math is enabled by default on eligible Ampere-or-newer
NVIDIA GPUs. Use `--no-cuda-tf32` for IEEE FP32 multiplication or
`--cuda-tf32` to explicitly require TF32 capability. These flags require CUDA
and do not disable FP16/BF16 Tensor Core kernels. They apply before GPU
preflight/model loading and preserve LoRA/CPU-encoding/offload order. Numeric
results may differ with TF32; the sidecar records the actual applied policy.

Apple Neural Engine execution is a separate compiled-model C++ Core ML path,
not an MPS alias or an automatic transformation of this Python image pipeline.
See [Neural Engine / Tensor Cores](../../docs/neural-accelerators.md).

### CPU computation and RAM offload

`--cpu-text-encoding` computes prompt embeddings on CPU while keeping
denoising and VAE decoding on the GPU. It runs after base validation and LoRA
activation, before offload hooks. `--cpu-threads N` controls PyTorch CPU
intra-op parallelism (positive integer; default retains PyTorch's setting).

```bash
reference/diffusers/.venv/bin/python reference/diffusers/generate.py --model /absolute/path/image-diffusers \
  --preset sdxl-base --device auto --cpu-text-encoding --cpu-threads 4 \
  --offload model --output resources/outputs/reference/sdxl-cpu-ram.png
```

`--offload` independently selects `auto`, `none`, `model`, or `sequential`.
Model offload retains inactive whole models in RAM, while sequential offload
transfers submodules as called. Both execute those models on the GPU; RAM
storage alone is not CPU arithmetic. `auto` preserves the original presets
unless CPU text encoding is requested: then SD/SDXL use model offload and
FLUX retains sequential offload. Explicit `none` moves the entire pipeline
to the GPU, including already-used text encoders. `--device cpu` still runs
the whole pipeline on CPU/RAM and rejects model/sequential GPU offload.

CPU encoding defaults to float32 for SD/SDXL and bfloat16 for FLUX, restores the
encoder storage dtype, and transfers all embeddings to the chosen GPU/dtype.
An explicit `--cpu-text-dtype` overrides that encoder policy.
The sidecar records CPU conditioning devices/shapes, CPU thread count,
participating devices, requested/effective offload, and weight storage.
CPU text encoding is a stage before GPU denoising, not concurrent denoiser
sharding. Neither CPU cooperation nor offload guarantees a speedup. Apple
unified RAM remains the same finite physical memory; offload does not make
oversized models fit automatically. See the
[resource contracts](../../docs/hardware-compute.md#cpugpu-cooperation-and-ram-storage).

## Replace model components

`generate.py --model` requires a local Diffusers directory,
or an explicit local `.safetensors`/`.safetensor` file. `--vae` independently
replaces the VAE with a local single file, and `--lora` adds an optional
adapter. For example, use an SDXL checkpoint and separately selected VAE:

```bash
reference/diffusers/.venv/bin/python \
  reference/diffusers/generate.py --model-config /absolute/path/model-config \
  --preset sdxl-base \
  --model /absolute/path/to/sdxl-checkpoint.safetensors \
  --vae /absolute/path/to/sdxl-vae.safetensors \
  --lora /absolute/path/to/sdxl-style.safetensors \
  --lora-scale 0.8
```

SD 1.5 and SDXL accept original-format checkpoints containing their neural
components or a standalone UNet. FLUX accepts a standalone transformer. The
loader classifies the role from tensor keys; a VAE or LoRA passed as the model
is rejected. Native Diffusers component state dictionaries and supported
original-format component weights are delegated to Diffusers' single-file
loaders. This is weight replacement within the chosen architecture, not
cross-family conversion.

Single-file models still need configs, tokenizers, scheduler settings, and
any neural components not embedded in the file. `--model-config` selects that
explicit local Diffusers-format configuration source:

```bash
reference/diffusers/.venv/bin/python \
  reference/diffusers/generate.py \
  --preset flux1-schnell \
  --model /absolute/path/to/flux-schnell.safetensor \
  --model-config /absolute/path/to/flux-schnell-diffusers-package \
  --vae /absolute/path/to/flux-vae.safetensors \
  --local-files-only
```

`--model-config` must be an explicit local directory for a single-file model.
It supplies configs, tokenizers and any neural components not embedded in the
checkpoint. There is no default configuration repository. Model and adapter
revision arguments are rejected; all model inputs are local paths.

## LoRA override and bundled fallback

`generate_any.py` (`--backend diffusers`) uses the same local LoRA selection,
strength and activation implementation as `generate.py`. SD2, SD3, FLUX and
other installed image pipeline loaders accept `--lora` and `--lora-scale`;
missing adapter APIs fail before loading the base model. Both runners select
compatible per-family defaults from `fallback_lora`/`fallback_loras` in the
shared resource manifest. Generic runs retain their arbitrary prompt-input
contract; automatic learned negative embeddings remain on the preset,
standalone and Deforum paths. Deforum verifies adapter activation for every
generated frame and records `frames[].lora.applied`.

SDXL automatically applies seven learned negative embeddings, but its bundled
fallback LoRA list is empty. Adapters are applied only when explicitly selected
or registered in a custom resource manifest.
See [generation defaults](../../docs/generation-defaults.md) for family compatibility,
long CLIP conditioning, installed assets, and explicit baseline comparisons.

Apply one local LoRA safetensors file after the selected base pipeline has
passed its contract:

```bash
reference/diffusers/.venv/bin/python \
  reference/diffusers/generate.py --model /absolute/path/image-diffusers \
  --preset flux1-schnell \
  --lora /absolute/path/to/style.safetensors \
  --lora-scale 0.75 \
  --output resources/outputs/reference/flux-style.png
```

LoRA adapters must be local files or directories. Directory inputs require an
exact weight filename. Model, configuration and adapter Hub IDs are rejected;
all local-source tensor loading is local-only. See [local model arguments](../../docs/local-model-generation.md)
for image, animation and temporal-video examples.

## Optional learned text embeddings

`--text-embedding` (alias `--textual-inversion`) loads local Textual
Inversion weights into the tokenizer and text encoder so they can be used
as learned tokens in a prompt:

```bash
reference/diffusers/.venv/bin/python reference/diffusers/generate.py --model /absolute/path/image-diffusers \
  --preset sd15 --text-embedding /absolute/path/to/style.safetensors \
  --text-embedding-token '<style>' --text-embedding-encoder text_encoder \
  --prompt 'a ceramic cup in <style> style' --hires-fix
```

Multiple `.safetensors` / `.safetensor` files are supported, with optional
token and encoder lists matched to the file count. SD 1.5 uses CLIP;
SDXL supports both CLIP encoders; FLUX supports CLIP and T5. Multi-vector
tokens retain their expansion through CPU encoding, ControlNet and both
Hires Fix stages. Omission disables the feature. The existing `--embeddings`
option supplies completed prompt tensors, bypassing encoding, and cannot
be combined with learned-token inputs. See
[text-embeddings.md](../../docs/text-embeddings.md) for layouts, selection,
validation and provenance.

## Optional ControlNet

Pass a compatible ControlNet and a local image already prepared for its
conditioning task. One ControlNet is supported with each existing preset:

```bash
reference/diffusers/.venv/bin/python reference/diffusers/generate.py --model /absolute/path/image-diffusers \
  --preset sdxl-base \
  --controlnet /absolute/path/to/sdxl-controlnet-package \
  --control-image /absolute/path/to/prepared-depth.png \
  --controlnet-scale 0.8 \
  --control-guidance-start 0.0 --control-guidance-end 1.0 \
  --cpu-text-encoding --offload model
```

Omitting `--controlnet` leaves it disabled. A selected model defaults to
scale 1.0, start 0.0, end 1.0, and guess mode false. Scale is non-negative,
and the interval requires `0 <= start < end <= 1`. The scale alias is
`--controlnet-conditioning-scale`. `--guess-mode` is available for SD/SDXL;
FLUX Union models use a required model-specific `--control-mode` instead.
Nonzero `--guidance-rescale` is unsupported by these ControlNet pipelines.

`--controlnet` accepts a local Diffusers component directory or a local `.safetensors` /
`.safetensor` file. A single file uses a sibling `config.json` when present;
otherwise provide `--controlnet-config` as a local component configuration directory.
Native Diffusers tensor names work in all three families; supported
original-format SD/SDXL ControlNet files use Diffusers' conversion loader.
`--controlnet-variant` independently chooses package filenames such as
`fp16`, without inheriting the base model's `--weight-variant`.

The image is oriented from EXIF, converted to RGB, and resized by Diffusers
to the requested generation size. No Canny, depth, or pose detector is
included. The same image conditions every requested batch image. ControlNet
composition precedes LoRA activation, optional CPU text encoding, and
device/offload setup. Image and weight/configuration identities and control
settings accompany each PNG in its sidecar. The default filename uses
`*-controlnet.png`; the base fixture is preserved. See the
[complete ControlNet contract](../../docs/controlnet.md) for compatibility,
JSON/Python usage, hashing, and family-specific limitations.

## Default Hires Fix

Still-image dimensions are the final target: 1024×1024 runs a 512×512 base
and a 1024×1024 refinement by default. Model grid rounding applies to the base.
`--no-hires-fix` explicitly selects a single pass. The explicit resize options
in the example below select the existing growing refinement chain.

The SD1/SDXL/FLUX family presets support repeated img2img refinement, with or without
ControlNet and with the existing model/VAE/LoRA choices:

```bash
reference/diffusers/.venv/bin/python reference/diffusers/generate.py --model /absolute/path/image-diffusers \
  --preset sdxl-base --width 1024 --height 1024 \
  --hires-fix --hires-passes 2 --hires-scale 1.5 --hires-upscaler lanczos \
  --hires-denoising-strength 0.35 --hires-steps 30 \
  --hires-save-base --cpu-text-encoding --offload model
```

The first pass generates the base image. Each of the N `--hires-passes`
then resizes the preceding output's RGB pixels and refines it with the same
selected components. The example progresses from 1024 × 1024 to 1536 × 1536
and finally 2304 × 2304. The scale applies at every pass. `--hires-width` /
`--hires-height` can instead select the first refinement size; one missing
axis is inferred from the base aspect ratio, and those first per-axis factors
repeat at later passes. Additional options select a shared refinement seed,
guidance, scheduler and scheduler constructor configuration. Every refinement
starts fresh scheduler and per-image generator state, reusing its configured
seed rather than incrementing it by pass. The default is enabled;
passes default to 1, the method is Lanczos,
and strength is 0.35. Steps and seed inherit the base settings. Strength
selects a portion of each requested schedule, so the active refinement step
count is normally smaller.

`--output` refers to the final image. The optional first-stage PNG adds
`-base` to that stem, with separate metadata; default final names add
`-hires` after other modifiers. Final and base output paths are checked
together for collisions. Intermediate refinement images are not saved.
Sidecars record ordered `hires_fix.stages` entries with input/upscale/
refinement/output identity and execution data, plus `requested_passes` and
`completed_passes`. The existing `hires_fix.upscale` and `hires_fix.refinement`
fields retain the last stage's data; `hires_fix.base` retains base evidence.
The managed local checkpoint backend supports the subset `--hires-fix`,
`--hires-passes`, `--hires-scale`, `--hires-upscaler`, `--hires-steps` and
`--hires-strength`. It records the stage plan under `request.hires` and
completion through its ComfyUI workflow and final-image checks. See
[hires-fix.md](../../docs/hires-fix.md) for every option, batch seeds,
ControlNet composition and validation limits.

## All generation values and defaults

The CLI, JSON `--config` and Python `resolve_request()` share one argument
schema. Omitted values and top-level JSON null use neutral/preset defaults;
explicit zero and false are retained. `--print-config` prints replayable
JSON and exits before loading dependencies or touching a GPU.

See [generation-parameters.md](../../docs/generation-parameters.md) for every
value and its fallback, including scheduler/configuration, custom schedules,
secondary prompts, SDXL micro-conditioning, FLUX true CFG, image counts,
seed stride, dtype/variant, memory policies, PNG storage options and optional
latent/embedding safetensors, learned Textual Inversion tokens, optional
ControlNet conditioning and Hires Fix.
`generation.example.json` is a partial starter with ControlNet and Hires Fix disabled.
Every batch image is saved with its own seed, hash and complete parameter
sidecar. External img2img inputs, separate refiner checkpoints,
Multi-ControlNet and IP-Adapter pipelines are outside this interface.

## Interpretation

`inspect_pipeline.py` loads actual component weights through Diffusers and
writes normalized metadata to `resources/outputs/reference/pipeline-inspection.json` for
SD 1.5, `resources/outputs/reference/pipeline-inspection-sdxl-base.json` for SDXL Base, or
`resources/outputs/reference/pipeline-inspection-flux1-schnell.json` for FLUX.1-schnell.
It verifies the selected pipeline's required component classes; for SDXL it
also checks the critical 2,048/2,816 conditioning widths and VAE contract. For
FLUX.1-schnell it checks both tokenizers and text encoders, the 64-channel
packed-latent transformer contract, 16-channel shifted VAE, and flow-matching
scheduler.
Its `--model` remains a Diffusers directory or pinned repository; the new
single-file and VAE inputs belong to `generate.py` only. C++ `iild-run inspect`
continues to inspect package metadata without loading weights.

`generate.py` writes each RGB PNG and a JSON sidecar containing the model preset
and revision, all fixture parameters, direct package versions, device, dtype,
attention-slicing state, safety-checker and watermarker presence, and output
SHA-256. Custom runs also identify the model's weight role, configuration
source, VAE override, and each component's source. Its `adapters` array is empty
when neither a compatible default nor an override applies, or records the exact LoRA
source, identity, scale, registered components, and active state. A separate
ControlNet record preserves its model/configuration files, conditioning
image hashes, and applied controls. For presets
that support it, attention slicing is enabled automatically on MPS to reduce
peak memory use, except SDXL, which keeps PyTorch SDPA by default. SDXL FP16
sliced attention can overflow its QK scores on MPS before a preview is decoded.
Explicit `--attention-slicing` remains available; MPS FP16 UNet/ControlNet
attention uses Diffusers' `upcast_attention` to accumulate scores in FP32 while
keeping model weights and attention outputs in FP16. The optimization sidecar
records `sliced_attention_upcast_modules`. `--no-attention-slicing` explicitly
selects the pipeline's unsliced processor.
For SDXL on fp16 accelerators, the pinned Diffusers pipeline's verified
`force_upcast` path performs VAE decode in float32. Loading only the VAE as
float32 up front is intentionally avoided: Diffusers 0.40's current MPS branch
casts it back to the latent dtype and can produce NaNs. The oracle also rejects
uniform RGB output so that this failure cannot pass merely because a PNG was
written.

FLUX.1-schnell defaults to BF16 without an `fp16` weight variant, no negative
prompt, and `max_sequence_length=256`. Explicit dtype/token-limit overrides
are available; `--true-cfg-scale` greater than 1 separately enables negative
prompts and a second denoiser pass. The fixed fixture uses four
steps, while positive step overrides remain available for diagnostic runs.
Guidance is fixed at 0.0, and width and height must be multiples of 16. On MPS
and CUDA the default `--offload auto` keeps the full pipeline off the
accelerator, enables VAE
slicing and tiling, and uses sequential CPU offload. Attention slicing is
deliberately rejected for this preset. The optimization sidecar records that
these switches were enabled, not that a particular VAE branch executed; at
batch one and exactly 1,024 square, slicing or tiling may not activate.
CPU offload describes where inactive weights are stored: each neural component
executes on the selected GPU when called. Tokenization, seed generation, file
I/O, and output readback remain explicit host work, not GPU fallback.
With `--cpu-text-encoding`, text encoders instead run explicitly on CPU before
the offloaded pipeline receives their precomputed embeddings.

The full 12B official snapshot has not been loaded on the verified 32 GiB M1
Max host. Its BF16 weights leave too little headroom for Python, activations,
and the operating system, so swap pressure or process termination remains
possible even with sequential offload. A tiny FLUX pipeline verifies the API
and MPS path only; it is not a production-model memory or quality result.

The CPU generator reduces one source of platform drift but does not make PNGs
pixel-identical across PyTorch versions or accelerators. Future numerical
parity fixtures should export initial latents and intermediate tensors as
safetensors or NPY plus explicit shape, dtype, layout, hashes, and tolerances.

The SD 1.5 repository's CreativeML OpenRAIL-M terms, the SDXL Base repository's
CreativeML Open RAIL++-M terms, and FLUX.1-schnell's Apache-2.0 terms apply
independently of the Python package licenses. SDXL Base and FLUX.1-schnell
contain no safety checker. The fixed SDXL oracle explicitly disables its
optional invisible watermarker by default; `--watermark` can enable it when
its optional dependency is installed. FLUX.1-schnell has no watermarker component.
Those facts are not a product safety policy.

## Deforum animation

`generate.py --animation-mode 2D` adds scheduled 2D feedback and verified MP4/GIF
output. The unified launcher accepts `--backend deforum`. This mode defaults to
12 FPS and requires FPS <= 12 or GIF output. Install optional
`requirements-deforum.txt` alongside this environment and provide FFmpeg/FFprobe.
See [the full guide](../../docs/deforum-video.md) and `deforum.example.json`.

## Interpolator animation

`generate.py --animation-mode Interpolator` blends start/end prompt embeddings
and seeded noise before a full diffusion pass for each frame. The unified
launcher accepts `--backend interpolator`, `--end-prompt` and `--end-seed`.
Both endpoints are CPU-encoded once before GPU/offload setup. This mode defaults
to 12 FPS and requires FPS <= 12 or GIF output. MP4/GIF publication
uses the shared `animation_video.py`; OpenCV is not required. Provide FFmpeg
and FFprobe alongside the existing environment. See
[the guide](../../docs/interpolator-video.md) and `interpolator.example.json`.

## Directed temporal video

The installed front door defaults ordinary video requests to local LTX at
24 FPS followed by a frame Interpolator. `--fps` is the final rate;
`--interpolation-factor` defaults to 2 and accepts 2–8. The CPU postprocess
reuses FFmpeg `minterpolate` and requires no additional model.
FPS <= 12 or GIF selects image-model animation. Explicit LTX requests
can also use low FPS. See [video selection](../../docs/local-model-generation.md).
It supports `--backend video` with LTX video diffusion,
camera motion descriptions, image keyframes and shot plans. Install
`requirements-video.txt` alongside this environment for the T5 SentencePiece
tokenizer. Run
`python ../generate.py --backend video --help` for the dedicated options, or
use `--config video.example.json --print-config` to inspect a replayable request.
See [the video contract](../../docs/temporal-video.md) for generation commands,
output provenance and the distinction from the existing animation backends.

### SDXL HiRes refinement budget

SDXL-family HiRes defaults use strength 0.25 and a full schedule of at least `ceil(10 / strength)` steps, preserving at least ten actual img2img updates. The base step count remains unchanged. Explicit `--hires-steps` and `--hires-strength` remain authoritative; other model families retain their existing defaults. Use `--hires-save-base` when comparing color before and after refinement. An explicit `--vae` overrides embedded weights for both stages; do not average incompatible/reparameterized VAEs when preparing merged checkpoints.
