"""Verify repeat configuration preserves both adjacent native API patches."""
import resource_fixture
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(sys.argv.pop(1)).resolve()
GIT = sys.argv.pop(1)
FILES = ("include/stable-diffusion.h", "src/stable-diffusion.cpp")


class NativeFilterCapabilityPatchTests(unittest.TestCase):
    def setUp(self):
        self.temporary = resource_fixture.TemporaryDirectory(prefix="native-filter-patches-")
        self.addCleanup(self.temporary.cleanup)
        self.work = Path(self.temporary.name)
        for name in FILES:
            target = self.work / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(SOURCE / name, target)

    def apply(self, name, *arguments):
        return subprocess.run(
            [GIT, "apply", *arguments, str(ROOT / "cmake/patches" / (name + ".patch"))],
            cwd=self.work, text=True, capture_output=True,
        )

    def test_both_patches_can_be_removed_and_reapplied(self):
        before = {name: (self.work / name).read_bytes() for name in FILES}
        self.assertEqual(self.apply("native-reference-capacity", "--reverse", "--check", "-C0").returncode, 0)
        for name, arguments in (
            ("native-filter-capability", ("--reverse",)),
            ("native-reference-capacity", ("--reverse",)),
            ("native-reference-capacity", ()),
            ("native-filter-capability", ()),
        ):
            result = self.apply(name, *arguments)
            self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(before, {name: (self.work / name).read_bytes() for name in FILES})

    def test_modified_filter_is_not_accepted_as_applied(self):
        source = self.work / "src/stable-diffusion.cpp"
        text = source.read_text()
        line = "return sd_ctx != nullptr && sd_ctx->sd != nullptr && sd_version_is_inpaint(sd_ctx->sd->version);"
        self.assertEqual(text.count(line), 1)
        source.write_text(text.replace(line, "return false;"))
        self.assertNotEqual(self.apply("native-filter-capability", "--reverse", "--check").returncode, 0)


if __name__ == "__main__":
    unittest.main()
