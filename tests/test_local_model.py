"""Synthetic CPU tests; no remote source or training dataset is required."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from flood_mapping import models
from flood_mapping.common import BACKBONE_SCHEMA, atomic_torch_save
from flood_mapping.graph import DynamicRuleGraph
from flood_mapping.losses import dirichlet_maps, evidential_loss, multiclass_dice_ce


class LocalModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.stats = {
            "mean": torch.zeros(4), "std": torch.ones(4),
            "hand_input_mean": torch.tensor(0.), "hand_input_std": torch.tensor(1.),
        }
        self.image = torch.randn(2, 4, 32, 48)
        self.image[:, 2] = (self.image[:, 2] > 0).float()
        self.image[:, 3] = self.image[:, 3].abs()
        self.target = torch.randint(0, 3, (2, 1, 32, 48))
        self.valid = torch.ones_like(self.target, dtype=torch.bool)

    def model(self):
        return models.MSCAEviNet((0, 1, 2, 3), self.stats["mean"], self.stats["std"],
                                self.stats["hand_input_mean"], self.stats["hand_input_std"])

    @patch.object(models, "MODEL_SIZE", (32, 48))
    @patch.object(models, "ATTENTION_SIZE", (4, 6))
    def test_forward_backward_and_graph(self):
        model = self.model()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        for _ in range(2):
            optimizer.zero_grad()
            logits, four = model(self.image)
            self.assertEqual(tuple(logits.shape), (2, 3, 32, 48))
            self.assertEqual(tuple(four.shape), (2, 4, 32, 48))
            self.assertTrue(torch.isfinite(logits).all())
            self.assertTrue((four[:, 2] > 0).all() and (four[:, 2] < 1).all())
            self.assertTrue((four[:, 3] >= 0).all())
            loss = multiclass_dice_ce(logits, self.target, self.valid)
            loss.backward()
            optimizer.step()
        grad = model.encoder.inc.project.weight.grad
        self.assertIsNotNone(grad)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(float(grad.abs().sum()), 0.)

        graph = DynamicRuleGraph()
        evidence = graph(four.detach())
        probabilities, uncertainty = dirichlet_maps(evidence)
        self.assertEqual(tuple(evidence.shape), (2, 3, 32, 48))
        self.assertTrue(torch.isfinite(evidence).all() and (evidence >= 0).all())
        torch.testing.assert_close(probabilities.sum(dim=1), torch.ones_like(uncertainty[:, 0]))
        self.assertTrue((uncertainty > 0).all() and (uncertainty <= 1).all())
        loss = evidential_loss(evidence, self.target, self.valid)
        loss.backward()
        self.assertTrue(torch.isfinite(graph.rule_raw_evidence.grad).all())

    def test_checkpoint_roundtrip(self):
        model = self.model()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model.pt"
            atomic_torch_save(path, {"model": model.state_dict()})
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual(checkpoint["backbone_schema"], BACKBONE_SCHEMA)
            models.load_extractor_weights(self.model(), checkpoint, self.stats)
            checkpoint.pop("backbone_schema")
            with self.assertRaisesRegex(ValueError, "different backbone"):
                models.load_extractor_weights(self.model(), checkpoint, self.stats)


if __name__ == "__main__":
    unittest.main()
