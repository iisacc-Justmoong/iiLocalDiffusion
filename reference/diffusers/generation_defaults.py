"""One installed resource manifest for the SDK's default image modifiers."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

from text_embedding_options import TextEmbeddingSelection
from weight_files import resolve_weight_file


def resource_directory():
    override = os.environ.get("IILD_GENERATION_RESOURCES")
    if override:
        return Path(override).expanduser().resolve()
    package = Path(__file__).resolve().parents[2]
    resources = package / "resources"
    # The checkout also contains caller-provisioned assets.  The installed
    # package contains only the empty catalog at the root of its resources.
    return resources / "empty" if (package / "CMakeLists.txt").is_file() else resources


def read_defaults(directory=None):
    root = (Path(directory) if directory else resource_directory()).expanduser().resolve()
    path = root / "generation-defaults.json"
    if path.stat().st_size > 1024 * 1024:
        raise ValueError("Generation defaults manifest is too large.")
    manifest = json.loads(path.read_text())
    if not isinstance(manifest, dict) or manifest.get("version") != 1:
        raise ValueError("Unsupported generation-defaults resource manifest.")
    return root, manifest


def sdk_resource_directory():
    """The installed SDK catalog, independent of an application override."""
    package = Path(__file__).resolve().parents[2]
    resources = package / 'resources'
    return (resources / 'empty' if (package / 'CMakeLists.txt').is_file() else resources).resolve()


def resource_catalogs(directory=None):
    """Requested catalog first, then the installed SDK catalog when present."""
    root, manifest = read_defaults(directory)
    yield root, manifest
    sdk = sdk_resource_directory()
    if sdk != root and (sdk / 'generation-defaults.json').is_file():
        yield read_defaults(sdk)


def checked_resource(root, item):
    relative = Path(item["file"])
    path = root / relative
    if relative.is_absolute() or ".." in relative.parts or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("A generation-defaults resource escapes its package.")
    file = resolve_weight_file(str(path), "generation default")
    if file.size_bytes != item["size"] or (file.sha256 is not None and file.sha256 != item["sha256"]):
        raise ValueError(f"Bundled generation resource differs from its manifest: {path}")
    return file


def checked_native_resource(root, item):
    """Validate a local native safetensors or GGUF component without changing it."""
    relative = Path(item["file"])
    path = root / relative
    if relative.is_absolute() or ".." in relative.parts or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("A generation-defaults resource escapes its package.")
    from native_image import native_weight
    file = native_weight(path, "generation default")
    if file.size_bytes != item["size"] or (file.sha256 is not None and file.sha256 != item["sha256"]):
        raise ValueError(f"Bundled generation resource differs from its manifest: {path}")
    return file


def resolve_krea2_components(inspection, components, directory=None):
    """Mount missing Krea2 components from the local resource catalog only.

    Explicit and embedded components keep precedence. The native engine checks
    the complete Qwen3-VL-4B/Wan tensor contracts during context preparation.
    """
    components = dict(components)
    present = set(inspection.get("component_slots", [])) | set(components)
    missing = {"llm", "vae"} - present
    if not missing:
        return components
    root, manifest = read_defaults(directory)
    if "llm" in missing:
        entries = manifest.get("fallback_llms", [])
        if not isinstance(entries, list) or len(entries) > 64:
            raise ValueError("Invalid fallback text encoder catalog.")
        selected = [entry for entry in entries if "krea2" in entry.get("families", [])]
        if len(selected) != 1 or selected[0].get("class_name") != "Qwen3VLForConditionalGeneration":
            raise ValueError("Provide a compatible Qwen3-VL-4B encoder or select a resource catalog containing one for Krea2.")
        components["llm"] = checked_resource(root, selected[0]).path
    if "vae" in missing:
        entries = ([manifest["fallback_vae"]] if "fallback_vae" in manifest else []) + manifest.get("fallback_vaes", [])
        selected = [entry for entry in entries if "wan" in entry.get("families", [])]
        if len(selected) != 1 or selected[0].get("class_name") != "AutoencoderKLWan":
            raise ValueError("Provide a compatible Wan2.1 VAE or select a resource catalog containing one for Krea2.")
        components["vae"] = checked_resource(root, selected[0]).path
    return components


def resolve_anima_components(inspection, components, directory=None):
    """Mount cataloged Anima components only for slots absent from the model."""
    components = dict(components)
    present = set(inspection.get("component_slots", [])) | set(components)
    missing = {"llm", "vae"} - present
    if not missing:
        return components
    root, manifest = read_defaults(directory)
    if "llm" in missing:
        entries = manifest.get("fallback_llms", [])
        if not isinstance(entries, list) or len(entries) > 64 or any(not isinstance(item, dict) for item in entries):
            raise ValueError("Invalid fallback text encoder catalog.")
        selected = [entry for entry in entries if isinstance(entry.get("families"), list)
                    and "anima" in entry["families"]]
        if len(selected) != 1 or selected[0].get("class_name") != "Qwen3ForCausalLM":
            raise ValueError("Provide a compatible Qwen3-0.6B-Base encoder or select a resource catalog containing one for Anima.")
        components["llm"] = checked_native_resource(root, selected[0]).path
    if "vae" in missing:
        vaes = manifest.get("fallback_vaes", [])
        if not isinstance(vaes, list) or len(vaes) > 64 or any(not isinstance(item, dict) for item in vaes):
            raise ValueError("Invalid fallback VAE catalog.")
        entries = ([manifest["fallback_vae"]] if "fallback_vae" in manifest else []) + vaes
        selected = [entry for entry in entries if isinstance(entry, dict)
                    and isinstance(entry.get("families"), list) and "qwen-image" in entry["families"]]
        if len(selected) != 1 or selected[0].get("class_name") != "AutoencoderKLQwenImage":
            raise ValueError("Provide a compatible Qwen Image VAE or select a resource catalog containing one for Anima.")
        components["vae"] = checked_native_resource(root, selected[0]).path
    return components


def append_default_tokens(prompt, tokens):
    # Token aliases have no whitespace or attention syntax. Preserve custom text
    # and make resolved JSON requests safe to replay without duplicate defaults.
    import re
    missing = [token for token in tokens if not re.search(r"(?<![\w])" + re.escape(token) + r"(?![\w])", prompt)]
    return ", ".join(part for part in (prompt, ", ".join(missing)) if part)


def canonical_lora_family(family):
    return {"sd1": "sd15", "sdxl": "sdxl-base", "flux1-schnell": "flux1",
            "flux1-dev": "flux1"}.get(family, family)


def fallback_loras(manifest):
    """Keep the original single entry readable while allowing per-family defaults."""
    entries = manifest.get("fallback_loras", [])
    if not isinstance(entries, list):
        raise ValueError("fallback_loras must be an array.")
    entries = ([manifest["fallback_lora"]] if "fallback_lora" in manifest else []) + entries
    if len(entries) > 64:
        raise ValueError("The defaults manifest allows at most 64 fallback LoRAs.")
    seen = set()
    for item in entries:
        if not isinstance(item, dict):
            raise ValueError("Invalid fallback LoRA entry.")
        scale = item.get("scale")
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale == 0:
            raise ValueError("A fallback LoRA must have a finite nonzero strength.")
        families = item.get("families")
        if not isinstance(families, list) or not families:
            raise ValueError("A fallback LoRA requires explicit model families.")
        for family in families:
            if not isinstance(family, str) or not family or family in ("*", "other", "sd1-or-sd2"):
                raise ValueError("A fallback LoRA requires an unambiguous model family.")
            family = canonical_lora_family(family)
            if family in seen:
                raise ValueError(f"Duplicate fallback LoRA family: {family}")
            seen.add(family)
    return entries


def pipeline_lora_family(name, folder):
    for prefix, family in (("StableDiffusionXL", "sdxl-base"), ("StableDiffusion3", "sd3"),
                           ("Flux2", "flux2"), ("Flux", "flux1"), ("QwenImage", "qwen-image"),
                           ("HunyuanDiT", "hunyuan-dit"), ("Chroma", "chroma"), ("ZImage", "z-image")):
        if name.startswith(prefix):
            return family
    if name.startswith("StableDiffusion"):
        # SD 1.x and SD 2.x share a pipeline class but not their CLIP width.
        path = Path(folder) / "text_encoder/config.json"
        config = json.loads(path.read_text()) if path.is_file() else {}
        return {768: "sd15", 1024: "sd2"}.get(config.get("hidden_size"), "sd1-or-sd2")
    return "pipeline:" + name


def resolve_default_lora(preset, args):
    resolve_family_default_lora(preset.family, args)


def resolve_family_default_lora(family, args):
    args.default_modifier_metadata = {"enabled": args.default_modifiers, "family": family}
    if not args.default_modifiers:
        args.default_modifier_metadata["fallback_lora_status"] = "disabled"
        return
    root, manifest = read_defaults(getattr(args, "generation_resources", None))
    choices = fallback_loras(manifest)
    if args.lora is not None:
        args.default_modifier_metadata["fallback_lora_status"] = "explicit-override"
        return
    fallback = next((item for item in choices if canonical_lora_family(family) in
                     [canonical_lora_family(value) for value in item["families"]]), None)
    if fallback is not None:
        if args.lora_revision is not None or args.lora_weight_name is not None:
            raise ValueError("An explicit --lora is required with revision or weight-name overrides.")
        args.lora = checked_resource(root, fallback).path
        if args.lora_scale is None:
            args.lora_scale = fallback["scale"]
        args.default_modifier_metadata["fallback_lora"] = fallback["file"]
        args.default_modifier_metadata["fallback_lora_status"] = "selected"
    else:
        args.default_modifier_metadata["fallback_lora_status"] = "not-configured-for-family"


def resolve_default_embeddings(preset, args):
    if not args.default_modifiers:
        return
    root, manifest = read_defaults(getattr(args, "generation_resources", None))
    selected = [item for item in manifest["negative_embeddings"] if preset.family in item["families"]]
    if not selected:
        return
    if getattr(args, "embeddings_file", None) is not None:
        raise ValueError("Precomputed --embeddings require --no-default-modifiers because default negatives must be encoded.")
    tokens = []
    by_file = {Path(item.file.resolved_file): item for item in args.text_embedding_selections}
    for item in selected:
        file = checked_resource(root, item)
        explicit = by_file.get(Path(file.resolved_file))
        if explicit is not None:
            if explicit.token not in (None, item["token"]):
                raise ValueError("A bundled negative embedding cannot be registered under two token names.")
            args.text_embedding_selections.remove(explicit)
        args.text_embedding_selections.append(TextEmbeddingSelection(file, item["token"], "auto"))
        tokens.append(item["token"])
    args.negative_prompt = append_default_tokens(args.negative_prompt, tokens)
    if args.negative_prompt_2:
        args.negative_prompt_2 = append_default_tokens(args.negative_prompt_2, tokens)
    args.default_modifier_metadata["negative_embeddings"] = [item["file"] for item in selected]
    args.default_modifier_metadata["negative_tokens"] = tokens
