"""Python contracts use synthetic buffers and never run a model."""
import unittest

import iild_image_filter as f


class ImageFilterTests(unittest.TestCase):
    def test_selection_and_normalization(self):
        request = f.ImageFilterGenerationRequest()
        request.source = f.FilterImage(3, 2, bytes([255, 0, 0, 255] * 6))
        request.selection = f.FilterSelection(3, 2, bytes([0, 255, 0, 0, 128, 0]))
        prepared = f.MaskedImageConditioningBuilder().execute(request)
        self.assertEqual((prepared.bounds.x, prepared.bounds.y, prepared.bounds.width, prepared.bounds.height),
                         (1, 0, 1, 2))
        generated = f.FilterExecutionResult()
        image = f.NativeGenerationResult()
        image.width = prepared.image.width; image.height = prepared.image.height
        image.rgb = bytes([0, 0, 255] * (image.width * image.height))
        generated.image = image
        output = f.GeneratedPatchNormalizer().execute(prepared, generated)
        self.assertEqual(output.patch.rgba[3::4], bytes([255, 128]))
        self.assertEqual(output.composite.rgba[0:4], bytes([255, 0, 0, 255]))
        self.assertEqual(output.composite.rgba[4:8], bytes([0, 0, 255, 255]))
        self.assertEqual(output.composite.rgba[16:20], bytes([127, 0, 128, 255]))

    def test_capabilities_validation_and_cancellation(self):
        capabilities = f.FilterBackendCapabilities()
        capabilities.available = True; capabilities.image_to_image = True; capabilities.inpaint = True
        self.assertEqual(f.GenerationCapabilityResolver().execute(capabilities), f.FilterGenerationRoute.INPAINT)
        request = f.ImageFilterGenerationRequest()
        request.source = f.FilterImage(1, 1, bytes([10, 20, 30, 255]))
        request.selection = f.FilterSelection(1, 1, b"\xff")
        prepared = f.MaskedImageConditioningBuilder().execute(request)
        cancel = f.CancellationFlag(); cancel.cancelled = True
        with self.assertRaisesRegex(ValueError, "cancelled"):
            f.GenerativeFilterExecution().execute(request, prepared, cancel)
        request.selection = f.FilterSelection(1, 1, b"\x00")
        with self.assertRaisesRegex(ValueError, "empty"):
            f.MaskedImageConditioningBuilder().execute(request)


if __name__ == "__main__":
    unittest.main()
