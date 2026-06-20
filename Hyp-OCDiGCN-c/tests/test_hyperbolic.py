import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import torch

from hyp_ocdigcn.hyperbolic import LearnableCurvature, expmap0, poincare_distance


class HyperbolicTests(unittest.TestCase):
    def test_expmap_stays_inside_ball(self):
        torch.manual_seed(0)
        z = torch.randn(32, 8) * 3
        c = torch.tensor(1.7)
        h = expmap0(z, c)
        radius_values = c * torch.sum(h * h, dim=1)
        self.assertTrue(torch.all(radius_values < 1.0))

    def test_distance_is_symmetric_and_zero_on_diagonal(self):
        torch.manual_seed(1)
        c = torch.tensor(0.8)
        x = expmap0(torch.randn(16, 4), c)
        y = expmap0(torch.randn(16, 4), c)
        dxy = poincare_distance(x, y, c)
        dyx = poincare_distance(y, x, c)
        dxx = poincare_distance(x, x, c)
        self.assertTrue(torch.all(dxy >= 0))
        self.assertTrue(torch.allclose(dxy, dyx, atol=1e-5))
        self.assertTrue(torch.allclose(dxx, torch.zeros_like(dxx), atol=1e-4))

    def test_learnable_curvature_range(self):
        module = LearnableCurvature(c_init=1.0, c_min=0.05, c_max=5.0)
        c = module().detach()
        self.assertGreaterEqual(float(c), 0.05)
        self.assertLessEqual(float(c), 5.0)


if __name__ == "__main__":
    unittest.main()
