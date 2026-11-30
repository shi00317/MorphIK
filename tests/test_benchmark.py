import math
import unittest

import torch

from morphik.benchmark import _errors_in_units, _graphik_statistics


class BenchmarkTests(unittest.TestCase):
    def test_pose_errors_use_the_chain_length(self):
        position = torch.tensor([0.02])
        rotation = torch.tensor([math.pi / 4])
        converted = _errors_in_units(position, rotation, chain_length_m=1.5)
        torch.testing.assert_close(converted, torch.tensor([[30.0, 45.0]]))

    def test_graphik_trims_candidates_and_averages_by_target(self):
        errors = torch.tensor([
            [[1., 11.], [3., 13.], [100., 15.], [7., 90.]],
            [[2., 12.], [4., 14.], [6., 16.], [8., 18.]],
            [[50., 10.], [50., 10.], [50., 10.], [50., 10.]],
        ])
        stats = _graphik_statistics(errors, torch.tensor([10., 20.]))

        self.assertEqual(stats["targets_retained"], 2)
        self.assertEqual(stats["candidates_retained"], 6)
        self.assertEqual(stats["position_mm"], {"mean": 3.5, "min": 1.5, "max": 5.5, "q1": 2.5, "q3": 4.5})
        self.assertEqual(stats["rotation_deg"], {"mean": 13.5, "min": 11.5, "max": 15.5, "q1": 12.5, "q3": 14.5})
