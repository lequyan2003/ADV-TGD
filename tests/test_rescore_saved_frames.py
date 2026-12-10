"""Run from the project root: python -m unittest tests.test_rescore_saved_frames (needs torch)"""
import importlib.util
import os
import sys
import tempfile
import unittest

from PIL import Image

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    import rescore_saved_frames as rs


def save(path, rgb):
    Image.new("RGB", (8, 8), rgb).save(path)


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class ScorePairTest(unittest.TestCase):
    class Scorer:
        """The embedding of an image is its (red, green) value, normalised."""
        models = {"M": None}

        def embed(self, name, images):
            v = torch.tensor([[im.getpixel((0, 0))[0], im.getpixel((0, 0))[1]] for im in images], dtype=torch.float32)
            return torch.nn.functional.normalize(v, dim=1)

    class Processor:
        """Blending keeps the frame's red channel and sets green to 255, so blended differs from aligned."""

        def align_face(self, path):
            return None, "M_src"

        def blend_image(self, frame_path, src_path, m_src):
            return Image.new("RGB", (8, 8), (Image.open(frame_path).getpixel((0, 0))[0], 255, 0))

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = self.dir = self.tmp.name
        save(os.path.join(d, "src_aligned.png"), (255, 0, 0))
        save(os.path.join(d, "tgt_aligned.png"), (0, 255, 0))
        save(os.path.join(d, "src.png"), (255, 0, 0))
        save(os.path.join(d, "tgt.png"), (0, 255, 0))
        for step, rgb in ((10, (200, 50, 0)), (20, (100, 100, 0)), (30, (50, 200, 0))):
            save(os.path.join(d, f"step_{step:06d}.png"), rgb)
        save(os.path.join(d, "final_best_REEVALUATED.png"), (100, 100, 0))
        save(os.path.join(d, "final_best_blended_REEVALUATED.png"), (100, 255, 0))
        self.steps = [os.path.join(d, f"step_{s:06d}.png") for s in (10, 20, 30)]
        self.pick = os.path.join(d, "final_best_REEVALUATED.png")

    def tearDown(self):
        self.tmp.cleanup()

    def test_aligned_frames_use_the_aligned_target(self):
        row = rs.score_pair(self.Scorer(), self.dir, self.steps, self.pick)["M"]
        self.assertAlmostEqual(row["src_vs_tgt"], 0.0, places=5)
        self.assertAlmostEqual(row["last"], 200 / (50 ** 2 + 200 ** 2) ** 0.5, places=5)
        self.assertAlmostEqual(row["best_step"], row["last"], places=5)
        self.assertAlmostEqual(row["main_pick"], 2 ** -0.5, places=5)

    def test_blended_frames_use_the_blended_pick_and_original_target(self):
        spec = {"src_path": os.path.join(self.dir, "src.png"), "tgt_path": os.path.join(self.dir, "tgt.png")}
        row = rs.score_pair(self.Scorer(), self.dir, self.steps, self.pick, spec, self.Processor())["M"]
        # blended frames are (red, 255): the cosine to the target (0, 255) grows as the red value shrinks
        self.assertAlmostEqual(row["last"], 255 / (50 ** 2 + 255 ** 2) ** 0.5, places=5)
        self.assertAlmostEqual(row["best_step"], row["last"], places=5)
        self.assertAlmostEqual(row["main_pick"], 255 / (100 ** 2 + 255 ** 2) ** 0.5, places=5)


if __name__ == "__main__":
    unittest.main()
