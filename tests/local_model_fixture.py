"""Metadata-only baseline fixtures for requests without SDK-supplied weights.

These synthetic pipelines do not contain the trained encoders/adapter targets.
Disable modifiers explicitly while testing independent option contracts.
"""

import json
from pathlib import Path

MODEL = str(Path(__file__).resolve().parent / "fixtures/sd-v1-manifest")


def create_sdxl_fixture(directory):
    """Give an override-only synthetic pipeline its own VAE, without SDK weights."""
    root = Path(directory)
    vae = root / "vae" / "diffusion_pytorch_model.safetensors"
    vae.parent.mkdir()
    vae.write_bytes(b"test VAE fixture")
    (root / "model_index.json").write_text(json.dumps({
        "_class_name": "StableDiffusionXLPipeline", "vae": ["diffusers", "AutoencoderKL"]}))


def local_parser(factory):
    parser = factory()
    parser.set_defaults(model=MODEL, default_modifiers=False, hires_fix=False)
    return parser


def local_request(values=None):
    import generate
    return generate.resolve_request({"model": MODEL, "default_modifiers": False,
                                     "hires_fix": False, **(values or {})})
