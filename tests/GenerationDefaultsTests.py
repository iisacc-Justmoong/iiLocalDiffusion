#!/usr/bin/env python3
"""Public request defaults, replacement precedence, and packaged asset identity."""
import resource_fixture
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference/diffusers"))
import generate
from _file_provider import provider
from generation_defaults import append_default_tokens, checked_resource, read_defaults, fallback_loras
from generation_config import configuration_values


class GenerationDefaultsTests(unittest.TestCase):
    def request(self, preset="sdxl-base", **values):
        model = ROOT / "tests/fixtures" / {"sdxl-base": "sdxl-base-manifest", "sd15": "sd-v1-manifest",
                                         "flux1-schnell": "flux1-schnell-manifest"}[preset]
        # These cases exercise an explicitly selected, caller-owned catalog.
        values.setdefault("generation_resources", str(ROOT / "resources"))
        return generate.resolve_request({"preset": preset, "model": str(model), **values})[1]

    def test_sdxl_keeps_all_seven_embeddings_without_automatic_lora(self):
        args = self.request()
        self.assertIsNone(args.lora_selection)
        self.assertEqual(args.default_modifier_metadata["fallback_lora_status"], "not-configured-for-family")
        self.assertEqual(len(args.text_embedding_selections), 7)
        for item in args.text_embedding_selections:
            self.assertIn(item.token, args.negative_prompt)
            self.assertTrue(Path(item.file.path).is_file())
        self.assertEqual(len(args.default_modifier_metadata["negative_tokens"]), 7)

    def test_custom_lora_replaces_fallback_but_keeps_default_negatives(self):
        with resource_fixture.TemporaryDirectory() as temporary:
            path = Path(temporary) / "custom.safetensors"
            path.write_bytes(b"local adapter identity fixture")
            args = self.request(lora=str(path), lora_scale=0.35, negative_prompt="blurred text")
            self.assertEqual(args.lora_selection.weight_name, path.name)
            self.assertEqual(args.lora_scale, 0.35)
            self.assertTrue(args.negative_prompt.startswith("blurred text, "))
            self.assertEqual(len(args.text_embedding_selections), 7)

    def test_secondary_negative_keeps_custom_text_and_defaults(self):
        args = self.request(negative_prompt="artifact", negative_prompt_2="bad anatomy")
        for item in args.text_embedding_selections:
            self.assertIn(item.token, args.negative_prompt_2)
        self.assertTrue(args.negative_prompt_2.startswith("bad anatomy, "))

    def test_resolved_configuration_replay_does_not_duplicate_tokens(self):
        first = self.request()
        _, second = generate.resolve_request(configuration_values(first))
        self.assertEqual(first.negative_prompt, second.negative_prompt)
        self.assertEqual(first.text_embedding_selections, second.text_embedding_selections)

    def test_incompatible_families_never_receive_sdxl_lora(self):
        sd15 = self.request("sd15")
        self.assertIsNone(sd15.lora_selection)
        self.assertEqual(len(sd15.text_embedding_selections), 3)
        flux = self.request("flux1-schnell")
        self.assertIsNone(flux.lora_selection)
        self.assertEqual(flux.text_embedding_selections, [])

    def test_explicit_baseline_is_available_for_controlled_comparisons(self):
        args = self.request(default_modifiers=False)
        self.assertIsNone(args.lora_selection)
        self.assertEqual(args.text_embedding_selections, [])
        self.assertEqual(args.negative_prompt, "")

    def test_missing_default_package_fails_instead_of_silent_fallback(self):
        with resource_fixture.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(SystemExit, "generation-defaults"):
                self.request(generation_resources=directory)

    def test_all_manifest_identities_match_actual_files(self):
        root, manifest = read_defaults(ROOT / "resources")
        for item in [*fallback_loras(manifest), *manifest["negative_embeddings"]]:
            file = checked_resource(root, item)
            self.assertEqual(file.sha256, item["sha256"])
        checked_resource(root, manifest["fallback_vae"])
        with self.assertRaisesRegex(ValueError, "differs"):
            checked_resource(root, {**manifest["negative_embeddings"][0], "sha256": "0" * 64})

    def test_token_deduplication_does_not_confuse_substrings(self):
        self.assertEqual(append_default_tokens("x_token_extra", ["x_token"]), "x_token_extra, x_token")
        self.assertEqual(append_default_tokens("(x_token:0.8)", ["x_token"]), "(x_token:0.8)")

    def test_resource_audit_verifies_text_encoders(self):
        spec = importlib.util.spec_from_file_location("prepare_generation_defaults", ROOT / "scripts/prepare_generation_defaults.py")
        audit = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(audit)
        with resource_fixture.TemporaryDirectory() as temporary:
            root = Path(temporary)
            payload = b"text encoder identity fixture"
            (root / "encoder.safetensors").write_bytes(payload)
            entry = {"file": "encoder.safetensors", "size": len(payload),
                     "sha256": hashlib.sha256(payload).hexdigest()}
            manifest = {"version": 1, "negative_embeddings": [], "fallback_llms": [entry]}
            path = root / "generation-defaults.json"
            path.write_text(json.dumps(manifest))
            with patch.dict(sys.modules, {"torch": None, "safetensors.torch": None}):
                audit.prepare(root, check=True)
                (root / entry["file"]).write_bytes(b"x" * len(payload))
                with self.assertRaisesRegex(ValueError, "resource identity changed"):
                    audit.prepare(root, check=True)

    def test_optional_moss_weight_is_checked_when_present_and_never_rewritten(self):
        spec = importlib.util.spec_from_file_location("prepare_generation_defaults", ROOT / "scripts/prepare_generation_defaults.py")
        audit = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(audit)
        with resource_fixture.TemporaryDirectory() as temporary:
            root = Path(temporary)
            payload = b"moss optional resource"
            entry = {"file": "moss.safetensors", "size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
            catalog = root / "generation-defaults.json"
            catalog.write_text(json.dumps({"version": 1, "negative_embeddings": [], "fallback_moss_text_weights": entry}))
            audit.prepare(root, check=True)
            (root / entry["file"]).write_bytes(payload)
            audit.prepare(root, check=True)
            (root / entry["file"]).write_bytes(b"x" * len(payload))
            with self.assertRaisesRegex(ValueError, "resource identity changed"):
                audit.prepare(root, check=False)

    def test_optional_llm_is_checked_only_when_present_and_never_rewritten(self):
        spec = importlib.util.spec_from_file_location("prepare_generation_defaults", ROOT / "scripts/prepare_generation_defaults.py")
        audit = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(audit)
        with resource_fixture.TemporaryDirectory() as temporary:
            root = Path(temporary)
            payload = b"optional Anima encoder"
            entry = {"file": "anima.safetensors", "size": len(payload),
                     "sha256": hashlib.sha256(payload).hexdigest(), "optional": True}
            catalog = root / "generation-defaults.json"
            catalog.write_text(json.dumps({"version": 1, "negative_embeddings": [], "fallback_llms": [entry]}))
            audit.prepare(root, check=True)
            (root / entry["file"]).write_bytes(payload)
            audit.prepare(root, check=True)
            (root / entry["file"]).write_bytes(b"x" * len(payload))
            with self.assertRaisesRegex(ValueError, "resource identity changed"):
                audit.prepare(root, check=False)
            self.assertEqual(json.loads(catalog.read_text())["fallback_llms"][0]["sha256"], entry["sha256"])


if __name__ == "__main__":
    unittest.main()
