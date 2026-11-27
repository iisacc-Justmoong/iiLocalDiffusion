# Third-party notices

The optional Python image-filter extension includes pybind11 3.1.0 headers
(BSD-3-Clause). Its copyright and license are installed in
`share/doc/iiLocalDiffusion/licenses/pybind11/LICENSE`.

The native ModelPackaging static module uses OpenSSL Crypto (Apache-2.0)
for streaming SHA-256 and the existing json-c dependency for manifest parsing.
OpenSSL is linked from the installed platform distribution; its original
license remains applicable. Society embeds the OpenSSL license with its
existing OpenSSL-dependent runtime. No model weights are redistributed by
the SDK or the packaging CLI.

The optional native Pose preprocessor uses ONNX Runtime 1.30.0 (MIT, with
upstream third-party notices). The macOS ARM64 archive and SHA-256 are pinned
in `cmake/IildPose.cmake`; enabling this path installs its LICENSE and
ThirdPartyNotices.txt under `share/iiLocalDiffusion/licenses/onnxruntime`.
DWPose/MMPose tensor geometry and ControlNet pose conventions were adapted
into Qt/OpenCV/Python-free native C++, with bounded validation and an analytic
rasterizer, from IDEA-Research/DWPose revision
`3dca5db79d9f9ffdd378753ddf6ec66535aace88`. Copyright 2023 IDEA and
2018-2020 Open-MMLab (Apache-2.0); the complete original license/attributions
are retained and installed in `docs/Licenses/DWPose.txt`. No pretrained
detector/pose weights are included; weight licenses remain separate.

The optional in-process image backend uses stable-diffusion.cpp
`d04e8950c1ec8d30248cbe996682b3182fb1adf6` and ggml
`e20c3a14aa70ee84ca58499814206dd08d8026bc` (MIT). Its bundled JSON,
ZIP, Darts Clone, stb, PyTorch-derived RNG, and SentencePiece-derived tokenizer
notices are retained in `ThirdParty/NativeDiffusion` and installed with the two
upstream licenses under `share/iiLocalDiffusion/licenses`. The app embeds these
notices. Web UI, server, WebP/WebM and RPC are disabled. Base checkpoints are not
downloaded or redistributed by this backend. The user-supplied LoRA and seven
negative embeddings listed in `resources/generation-defaults.json` are installed
as generation defaults; their original weight licenses remain separate from the
SDK code license. Three legacy PT embeddings have tensor-identical safetensors
copies, with source and derivative hashes recorded in that manifest.

The optional Windows DirectX 12 model backend uses the native Dawn WebGPU
implementation (BSD-3-Clause) supplied by the build's Dawn package. The Dawn
license is included in `docs/Licenses/Dawn-BSD-3-Clause.txt`. Dawn distributions
may also include separately licensed components; their matching notices remain
part of the distribution used for the build.

The standalone checkpoint runner reuses Diffusers 0.40.0 (Apache-2.0),
PyTorch 2.13.0 and the already pinned Transformers/Accelerate environment.
It adds no inference package or service. Approximately 4.8 MB of SD1/SDXL
configuration and CLIP tokenizer files are bundled under
`reference/diffusers/configs/`; exact revisions and SHA-256 hashes appear in
`configs/manifest.json`. SD1 resources come from
`stable-diffusion-v1-5/stable-diffusion-v1-5` revision
`451f4fe16113bff5a5d2269ed5ad43b0592e9a14` (CreativeML Open RAIL-M).
SDXL resources come from `stabilityai/stable-diffusion-xl-base-1.0` revision
`462165984030d82259a11f4367a4eed129e94a7b` (CreativeML Open RAIL++-M).
License texts accompany the resources. The SD1 pipeline index was modified to
declare no external safety-checker/feature-extractor weights, because those are
not contained in standard checkpoints or this package. Actual checker presence
is retained in generation provenance. User-selected checkpoints retain their
own licenses; no checkpoint, VAE or text-encoder weights are redistributed.

The temporal video backend uses the existing Diffusers (Apache-2.0), PyTorch,
Transformers and Accelerate distributions, plus optional protobuf 7.36.1
(BSD-3-Clause) for SentencePiece tokenizer conversion. Protobuf's upstream
distribution retains its license and notices; see [the package](https://pypi.org/project/protobuf/7.36.1/).
The separately supplied validation model's
LTX Video 2B 0.9.5 weights are governed by Lightricks' version-specific Open
RAIL-M license; see the [pinned license](https://huggingface.co/Lightricks/LTX-Video-0.9.5/blob/e58e28c39631af4d1468ee57a853764e11c1d37e/ltx-video-2b-v0.9.5.license.txt).
This is distinct from the licenses of newer LTX checkpoints. Model weights are
not bundled with iiLocalDiffusion. Generation requires explicit local model
paths; user-selected weights retain their own license terms.

iiLocalDiffusion currently links privately against
[`json-c`](https://github.com/json-c/json-c), distributed under the MIT
License. The dependency is discovered from the system using its CMake package
or pkg-config and is not vendored in this repository.

The default native computation build additionally links MLX 0.32.2 (MIT),
including its bundled JACCL code. Its fetched dependencies include
nlohmann/json 3.11.3 (MIT), fmt 12.1.0 (MIT), and, for Metal builds, Apple's
metal-cpp 26 (Apache-2.0). Source archives and SHA-256 hashes are fixed in
`cmake/IildMlx.cmake`. No MLX Python package is required by the C++ library.

CUDA builds additionally use NVIDIA CCCL 3.1.3 (Apache-2.0 with upstream
exceptions), NVTX 3.1.1 (Apache-2.0 with LLVM exceptions), cuDNN frontend
1.16.0 (MIT), and CUTLASS 4.4.2 headers (BSD-3-Clause). CUTLASS's separately
licensed Python DSL is not used. NVIDIA's CUDA/cuDNN binary libraries and
driver are separately installed platform dependencies and retain their own
terms; they are not redistributed by iiLocalDiffusion's install rules.

The optional ROCm backend links LibTorch (PyTorch, BSD-style license with
upstream third-party notices) and an externally installed AMD HIP/ROCm SDK.
Vendor libraries, kernel packages and drivers retain their own terms and are
not bundled by this project. The selected LibTorch SDK's LICENSE is included
under `share/licenses/iiLocalDiffusion/libtorch/` for the C++ header code.
No Python interpreter is embedded in C++.
The optional safetensors-cpp reader is pinned to
`af90b6c3006cdcecf8b7d7254f5f32d301728acc` under MIT. Its pinned header includes
the bundled code's MIT notices and the unused FP16 conversion helper's CC0
notice; the complete header and LICENSE are installed under
`share/licenses/iiLocalDiffusion/safetensors-cpp/`. LibTorch, rather than those
conversion helpers, owns all matrix arithmetic and dtype conversion.

The fetched upstream license documents are included by the native install
under `share/licenses/iiLocalDiffusion/`. Backend resources such as
`mlx.metallib` or CUDA JIT headers must accompany their runtime. The MLX API
and third-party tensor types remain private to the implementation.

The tools under `reference/diffusers/` optionally use PyTorch, Hugging Face
Diffusers, Transformers, Accelerate, huggingface_hub, Hugging Face Xet, PEFT,
safetensors, NumPy, and Pillow. Those tools are development oracles and are not
part of the C++ runtime dependency graph. See each upstream distribution for
its full notices. Hugging Face Xet 1.6.0 and PEFT 0.20.0 declare Apache-2.0.
Optional ControlNet uses the existing Diffusers 0.40.0 (Apache-2.0)
model/pipeline implementations and Pillow image handling. It introduces no
new third-party package or condition detector. User-selected ControlNet
weights retain their own license terms and are not bundled.

The FLUX.2 Fun control integration adapts the control-branch architecture
and conditioning contract of Alibaba VideoX-Fun revision
`e8c314fbfa494d0429bbef605c9f6112b79a7ead`, copyright Alibaba, Inc. and
affiliates (Apache-2.0). It uses Diffusers blocks with temporary hooks instead
of the upstream custom pipeline. The Apache-2.0 license text is included as
`reference/diffusers/vendor_moss/LICENSE.txt`. User-selected model weights,
including the separately licensed FLUX.2 Fun checkpoints, are not bundled.

Optional Deforum 2D animation uses OpenCV through
`opencv-python-headless==4.13.0.92` (OpenCV Apache-2.0, plus the wheel's packaging
and third-party notices). It also invokes separately installed FFmpeg/FFprobe;
the required libx264-enabled FFmpeg build is GPL. These executables are not
bundled. No Deforum notebook or AUTOMATIC1111 extension source is copied into
this repository. See `docs/deforum-video.md` and `docs/dependencies.md`.

Interpolator reuses the existing PyTorch, Diffusers, NumPy and Pillow packages
and the shared external FFmpeg/FFprobe video path. It introduces no additional
third-party package or bundled model. The DiffusionBee Interpolator's published
prompt/seed blending behavior was reviewed as a method reference; no
DiffusionBee source is vendored or imported. See `docs/interpolator-video.md`.

The separate post-LTX frame Interpolator invokes the existing external FFmpeg
`minterpolate` filter and uses Pillow to validate output PNGs. No FFmpeg source,
new third-party runtime or interpolation-model weights are bundled. The external
FFmpeg build retains the licensing described above. See `docs/temporal-video.md`.

Apple builds link privately against the system Foundation and Core ML
frameworks, subject to Apple's platform/SDK terms. These frameworks are not
redistributed by the install. The optional offline `reference/coreml/` tool
uses coremltools 9.0 (BSD-3-Clause), NumPy 2.3.5 (BSD-3-Clause), safetensors
0.6.2 (Apache-2.0), and ml_dtypes 0.5.3 (Apache-2.0), plus their packaged
dependencies. Their Python environment is not part of the C++ runtime or
installed library. Each upstream distribution retains its full notices.

No model weights are included. The configured Stable Diffusion 1.5 reference
repository declares the CreativeML OpenRAIL-M model license. The configured
Stable Diffusion XL Base 1.0 reference declares the CreativeML Open RAIL++-M
model license. The configured Black Forest Labs FLUX.1-schnell reference is
licensed under Apache-2.0. FLUX.1-dev is not a configured reference and its
separate non-commercial terms are not treated as interchangeable with Schnell.

Native inference also applies `native-mapped-upload.patch` to the pinned MIT backend. It removes a redundant host allocation/copy for unchanged memory-mapped tensors; conversion paths retain upstream behavior.

The tensor-wakeup patch wakes progress waits when model readers finish, preserving progress cadence, conversion behavior, and joined-thread cancellation.

The pinned ggml Metal backend includes `native-metal-shared-upload.patch` to identify shared storage. The mapped loader copies disjoint shared-memory tensors concurrently; private GPU buffers retain serialized uploads. MIT licenses remain unchanged.

Q8 disk preparation uses the pinned MIT backend streaming converter. `native-conversion-cancellation.patch` adds cooperative abort checks before and after tensor conversion, preserving worker joining and error propagation. No new dependency is introduced.
The conversion patch also uses read-only mmap and reduces queued output reservations to 256 MiB to leave headroom for source and conversion scratch memory on mobile devices.

`native-thread-safe-logging.patch` gives concurrent logging calls independent buffers and passes preformatted ggml messages as string arguments. Conversion scratch contexts use RAII so cancellation exceptions release them.

The bundled Qwen-Image VAE and original configuration are from [Qwen/Qwen-Image](https://huggingface.co/Qwen/Qwen-Image/tree/75e0b4be04f60ec59a75f475837eced720f823b6/vae), revision `75e0b4be04f60ec59a75f475837eced720f823b6`, under Apache-2.0. The unmodified license is installed at `share/iiLocalDiffusion/resources/vae/qwen-image/LICENSE`; file identities are recorded in `generation-defaults.json`. The SDK consumes the unmodified weights through its existing Diffusers and stable-diffusion.cpp dependencies. `native-vae-fallback.patch` adds metadata-only Qwen RGB, SDXL, FLUX.1 and FLUX.2 VAE omission inspection to the MIT native backend; no new dependency or weights conversion is introduced.

### Additional bundled VAE components

- SDXL: unmodified `stabilityai/sdxl-vae` at `6f5909a7e596173e25d4e97b07fd19cdf9611c76`. Upstream declares MIT in its model card; the original card is preserved in `resources/vae/sdxl/README.md` (upstream supplies no separate license file).
- FLUX.1: `diffusers/FLUX.1-vae` at `da548cfb003bdeebaff6da0211fc8fbc67cb563a`, byte-identical weights and configuration to BFL FLUX.1 schnell at `741f7c3ce8b383c54771c7003378a50191e9efe9`. Apache-2.0 terms and provenance are in `resources/vae/flux1/LICENSE` and `NOTICE.md`.
- FLUX.2: unmodified VAE from `black-forest-labs/FLUX.2-klein-4B` at `e7b7dc27f91deacad38e78976d1f2b499d76a294`, Apache-2.0. Original license and model card are included in `resources/vae/flux2/`.

Only these VAE components are bundled, with pinned SHA-256 and configuration identities in `generation-defaults.json`. Other denoiser checkpoints retain their own licenses. Existing Diffusers and stable-diffusion.cpp load the files; no additional runtime dependency is introduced.

### Krea 2 checkpoint name mapping

The original Krea 2 transformer name mapping in `reference/diffusers/krea2_single_file.py` follows the Apache-2.0 [Diffusers conversion contract](https://github.com/huggingface/diffusers/blob/86ef420b17363c28e36ebad6b58555e9aa8feda2/src/diffusers/loaders/single_file_utils.py). The scalar FP8 layout and dequantization behavior also follow the Apache-2.0 [ComfyUI quantization format](https://github.com/Comfy-Org/ComfyUI/blob/master/QUANTIZATION.md) and [Comfy Kitchen eager backend](https://github.com/Comfy-Org/comfy-kitchen/blob/main/comfy_kitchen/backends/eager/quantization.py). Krea 2 model weights have their own community license.

The original FLUX.1 transformer mapping in `reference/diffusers/flux1_transformer_stream.py` follows the Apache-2.0 [Diffusers single-file conversion contract](https://github.com/huggingface/diffusers/blob/86ef420b17363c28e36ebad6b58555e9aa8feda2/src/diffusers/loaders/single_file_utils.py), including its fused projections and modulation ordering. FLUX model weights have their own licenses.

The MOSS Qwen3.5 ConvRot INT8 format and portable arithmetic in `reference/diffusers/moss_convrot.py` follow the Apache-2.0 [Comfy Kitchen eager backend](https://github.com/Comfy-Org/comfy-kitchen/blob/cdab4787a89de5ea9d2bd0bf6ddc6b9e94249d27/comfy_kitchen/backends/eager/quantization.py) and [rotation helpers](https://github.com/Comfy-Org/comfy-kitchen/blob/cdab4787a89de5ea9d2bd0bf6ddc6b9e94249d27/comfy_kitchen/tensor/int8_utils.py). Unmodified copies of those files and the corresponding activations module are held under `resources/test-fixtures/comfy-kitchen-cdab-*.py` solely as offline test references, alongside their upstream `LICENSE` and `NOTICE` files. The Apache 2.0 license text is also included in `reference/diffusers/vendor_moss/LICENSE.txt`. Model files have separate licenses.

### MOSS-Image reference pipeline

The MOSS-Image reference pipeline in `reference/diffusers/vendor_moss/pipeline.py`
is distributed by OpenMOSS under the Apache License 2.0, included alongside it
as `LICENSE.txt`. It is based on model repository revision
`85975793d8b3d432f1b6e27f352abaa4c2a4c0d3`; the upstream source SHA-256 is
`1dac1aca9feb1bfdfc727a401e4b67d61a505d3190706d1b7d2d784f88678b31`.
The local source changes the MPS timestep sinusoid to run in float64 on the CPU,
as in the upstream MPS runtime, because MPS does not support float64. It also
accepts optional masks for iiLocalDiffusion's color-map regional attention; the
original unmasked path remains the default. Its SHA-256 is
`15696ad1d31d9dd4fcc44cb1cee966766ff7b7b5f293f7213721a65cdf9569db`.
An unmodified copy of that source is retained as the offline comparison fixture
`resources/test-fixtures/moss-image-pipeline-upstream-85975793.py`.
Source: https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base/tree/85975793d8b3d432f1b6e27f352abaa4c2a4c0d3

Native CPU super-resolution implements model tensor layouts and operations described by
[SwinIR](https://github.com/JingyunLiang/SwinIR/tree/6545850fbf8df298df73d81f3e8cba638787c8bd)
(Apache-2.0) and [Real-ESRGAN SRVGG](https://github.com/xinntao/Real-ESRGAN/tree/a4abfb2979a7bbff3f69f58f58ae324608821e27)
(BSD-3-Clause). Their license texts are distributed in `docs/Licenses/`. Model
weights are supplied separately and can have different licenses.
