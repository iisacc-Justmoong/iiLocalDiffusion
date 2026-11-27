#!/usr/bin/env python3
"""Default resources must never register or package pretrained parameters."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import resource_fixture

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference/diffusers"))


class EmptyPretrainedParametersTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop("IILD_GENERATION_RESOURCES", None)

    def test_default_catalog_has_no_trained_components(self):
        from generation_defaults import read_defaults

        root, manifest = read_defaults()
        self.assertEqual(root, (ROOT / "resources/empty").resolve())
        self.assertEqual(manifest, {"version": 1, "fallback_loras": [], "negative_embeddings": []})

    def test_python_requests_keep_prompts_and_modifiers_empty(self):
        import generate

        for preset, fixture in (("sdxl-base", "sdxl-base-manifest"),
                                ("sd15", "sd-v1-manifest"),
                                ("flux1-schnell", "flux1-schnell-manifest")):
            with self.subTest(preset=preset):
                prompt = "" if preset.startswith("flux") else "user text"
                _, args = generate.resolve_request({"preset": preset,
                    "model": str(ROOT / "tests/fixtures" / fixture), "negative_prompt": prompt})
                self.assertEqual(args.negative_prompt, prompt)
                self.assertEqual(args.text_embedding_selections, [])
                self.assertIsNone(args.lora_selection)

    def test_missing_required_components_report_how_to_supply_them(self):
        from generation_defaults import resolve_anima_components, resolve_krea2_components
        from vae_defaults import select_fallback_vae

        with self.assertRaisesRegex(ValueError, "provide a compatible VAE"):
            select_fallback_vae("qwen-image")
        for resolver in (resolve_anima_components, resolve_krea2_components):
            with self.subTest(resolver=resolver.__name__), self.assertRaisesRegex(ValueError, "Provide a compatible"):
                resolver({"component_slots": []}, {})
        import flux_tokenizer
        with resource_fixture.TemporaryDirectory(prefix="empty-tokenizer-") as temporary:
            args = SimpleNamespace(pipeline_class=None, inputs={}, generation_resources=None)
            index = {"_class_name": "FluxPipeline", "tokenizer": ["transformers", "CLIPTokenizer"]}
            with self.assertRaisesRegex(ValueError, "Provide FLUX tokenizer"):
                flux_tokenizer.resolve(args, index, Path(temporary))

    def test_explicit_lora_remains_usable_without_implicit_embeddings(self):
        import generate

        with resource_fixture.TemporaryDirectory(prefix="explicit-parameters-") as temporary:
            path = Path(temporary) / "adapter.safetensors"
            path.write_bytes(b"explicit adapter fixture")
            _, args = generate.resolve_request({"preset": "sdxl-base",
                "model": str(ROOT / "tests/fixtures/sdxl-base-manifest"),
                "lora": str(path), "lora_scale": 0.4, "negative_prompt": "text"})
            self.assertEqual(args.lora_selection.weight_name, path.name)
            self.assertEqual(args.lora_scale, 0.4)
            self.assertEqual(args.negative_prompt, "text")
            self.assertEqual(args.text_embedding_selections, [])

    def test_missing_vae_in_preset_request_has_an_actionable_cli_error(self):
        import generate

        with resource_fixture.TemporaryDirectory(prefix="missing-preset-vae-") as temporary:
            model = Path(temporary)
            (model / "model_index.json").write_text(
                '{"_class_name":"StableDiffusionXLPipeline","vae":["diffusers","AutoencoderKL"]}')
            with self.assertRaisesRegex(SystemExit, "provide a compatible VAE"):
                generate.resolve_request({"preset": "sdxl-base", "model": str(model)})

    def test_install_resource_rule_excludes_all_unselected_resources(self):
        with resource_fixture.TemporaryDirectory(prefix="empty-parameters-") as temporary:
            root = Path(temporary)
            source = root / "source"
            resources = source / "resources"
            resources.mkdir(parents=True)
            for name in ("model.safetensors", "encoder.gguf", "embedding.pt", "vae/config.json"):
                path = resources / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("fixture", encoding="utf-8")
            (source / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.24)\nproject(EmptyResources NONE)\n"
                f'include("{ROOT}/cmake/IildInstallResources.cmake")\n'
                'iild_install_resources("${CMAKE_CURRENT_SOURCE_DIR}/resources" resources)\n',
                encoding="utf-8")
            # CMake binary directories remain inside the mandated project build/.
            build = ROOT / "build/empty-parameters-tests" / root.name
            self.addCleanup(lambda: shutil.rmtree(build, ignore_errors=True))
            subprocess.run(["cmake", "-S", str(source), "-B", str(build)], check=True, capture_output=True)
            stage = root / "stage"
            subprocess.run(["cmake", "--install", str(build), "--prefix", str(stage)],
                           check=True, capture_output=True)
            self.assertFalse(any(p.is_file() for p in (stage / "resources").rglob("*")))

    def test_reinstall_removes_only_verified_previous_bundle_weights(self):
        with resource_fixture.TemporaryDirectory(prefix="retired-parameters-") as temporary:
            stage = Path(temporary)
            installed = stage / "share/iiLocalDiffusion/resources"
            installed.mkdir(parents=True)
            former = "former.safetensors"
            (installed / former).write_bytes(b"bundled fixture")
            changed = installed / "changed.safetensors"
            changed.write_bytes(b"caller-owned replacement")
            personal = installed / "personal.safetensors"
            personal.write_bytes(b"caller-owned model")
            digest = hashlib.sha256(b"bundled fixture").hexdigest()
            script = stage / "retire.cmake"
            script.write_text(f'include("{ROOT}/cmake/IildRetireBundledWeights.cmake")\n'
                              f'iild_retire_bundled_weight("{installed}" "{former}" "{digest}")\n'
                              f'iild_retire_bundled_weight("{installed}" "{changed.name}" "{digest}")\n')
            subprocess.run(["cmake", f"-DCMAKE_INSTALL_PREFIX={stage}", "-P", str(script)],
                           check=True, capture_output=True, text=True)
            self.assertFalse((installed / former).exists())
            self.assertEqual(changed.read_bytes(), b"caller-owned replacement")
            self.assertEqual(personal.read_bytes(), b"caller-owned model")

    def test_deploy_copies_only_the_catalog(self):
        with resource_fixture.TemporaryDirectory(prefix="deploy-empty-") as temporary:
            root = Path(temporary)
            source = root / "source"
            resources = source / "resources"
            resources.mkdir(parents=True)
            (resources / "generation-defaults.json").write_text('{"version":1}')
            (resources / "user-model.safetensors").write_bytes(b"caller-owned")
            (source / "main.cpp").write_text("int main() { return 0; }\n")
            (source / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.24)\nproject(EmptyDeploy LANGUAGES CXX)\n"
                'set(iiLocalDiffusion_GENERATION_RESOURCES "${CMAKE_CURRENT_SOURCE_DIR}/resources")\n'
                f'include("{ROOT}/cmake/IildGenerationResources.cmake")\n'
                'add_executable(consumer main.cpp)\niiLocalDiffusion_deploy_generation_resources(consumer)\n')
            build = ROOT / "build/empty-deploy-tests" / root.name
            self.addCleanup(lambda: shutil.rmtree(build, ignore_errors=True))
            subprocess.run(["cmake", "-S", str(source), "-B", str(build)], check=True, capture_output=True)
            subprocess.run(["cmake", "--build", str(build)], check=True, capture_output=True)
            deployed = build / "iiLocalDiffusion/resources"
            self.assertTrue((deployed / "generation-defaults.json").is_file())
            self.assertFalse((deployed / "user-model.safetensors").exists())

    def test_symlinked_metal_headers_reinstall_into_existing_directory(self):
        with resource_fixture.TemporaryDirectory(prefix="metal-header-install-") as temporary:
            root = Path(temporary)
            source = root / "source"
            dependencies = source / "resources/dependencies"
            dependencies.mkdir(parents=True)
            actual = source / "resources/metal-cpp-source"
            actual.mkdir()
            (actual / "header.h").write_text("new header", encoding="utf-8")
            try:
                (dependencies / "metal_cpp-src").symlink_to(actual, target_is_directory=True)
            except OSError as error:
                self.skipTest(f"Creating a directory symlink is unavailable: {error}")
            (source / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.24)\nproject(MetalInstall NONE)\n"
                f'include("{ROOT}/cmake/IildDependencyLayout.cmake")\n'
                'install(DIRECTORY "${FETCHCONTENT_SOURCE_DIR_METAL_CPP}/" DESTINATION include/metal_cpp)\n')
            build = ROOT / "build/metal-header-install-tests" / root.name
            self.addCleanup(lambda: shutil.rmtree(build, ignore_errors=True))
            stage = root / "stage"
            destination = stage / "include/metal_cpp"
            destination.mkdir(parents=True)
            (destination / "keep.txt").write_text("caller file", encoding="utf-8")
            subprocess.run(["cmake", "-S", str(source), "-B", str(build)], check=True, capture_output=True)
            subprocess.run(["cmake", "--install", str(build), "--prefix", str(stage)],
                           check=True, capture_output=True)
            self.assertEqual((destination / "header.h").read_text(), "new header")
            self.assertEqual((destination / "keep.txt").read_text(), "caller file")


if __name__ == "__main__":
    unittest.main()
