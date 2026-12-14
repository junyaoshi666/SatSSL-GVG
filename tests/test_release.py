"""Offline checks. All example arrays are generated in memory."""
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

import numpy as np
from safetensors.torch import load_file
import torch

from encode import encode
from satssl import Event, load_encoder, make_history, read_batch, validate_batch
from satssl.api import WEIGHTS
from satssl.example import history, training_batch
from satssl.ground import aggregate, fit_pca, image_features
from satssl.guidance import ground_loss
from satssl.pretrain import Trainer, select_pairs
from train import load_step


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_matched_frozen_encoders(self):
        records = json.loads((WEIGHTS / "manifest.json").read_text())
        self.assertEqual(len(records), 2)
        self.assertEqual(len({r["sha256"] for r in records}), 2)
        x = history()
        for variant in ("satssl", "satssl_gvg"):
            model = load_encoder(variant, 42)
            self.assertFalse(model.training)
            self.assertFalse(any(p.requires_grad for p in model.parameters()))
            z = encode(model, x)
            self.assertEqual(z.shape, (1, 256))
            np.testing.assert_array_equal(z, encode(model, x))

    def test_reject_bad_hash(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "manifest.json").write_bytes((WEIGHTS / "manifest.json").read_bytes())
            (path / "satssl_seed42.safetensors").write_bytes(b"invalid")
            with self.assertRaises(ValueError):
                load_encoder("satssl", 42, weights_dir=path)

    def test_history_and_npz(self):
        x = history()
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "example.npz"
            np.savez(p, **{k: v.numpy() for k, v in x.items()}, ignored=[123])
            restored = read_batch(p)
            self.assertEqual(restored.keys(), x.keys())
            for k in x:
                self.assertTrue(torch.equal(x[k], restored[k]))
        valid = np.ones((3, 3), dtype=bool)
        event = Event(date(2024, 5, 1), "S1", np.ones((2, 3, 3)), valid, 1)
        other = Event(event.day, "S2", np.full((10, 3, 3), 0.1), valid)
        leap = make_history([other, event], date(2024, 5, 4))
        self.assertEqual(leap["modality"][0, :2].tolist(), [1, 2])
        self.assertEqual(leap["relative_days"][0, 0].item(), -3)
        self.assertAlmostEqual(float(leap["absolute_days"][0, 0]), 121 / 366)
        with self.assertRaises(ValueError):
            make_history([event] * 57, date(2024, 5, 3))

    def test_reject_unusable_inputs(self):
        for key, value in [("relative_days", 1), ("absolute_days", 0.8), ("orbit", 4),
                           ("values", float("nan")), ("valid_mask", False), ("modality", 0)]:
            bad = history()
            bad[key][0, 0] = value
            with self.assertRaises(ValueError, msg=key):
                validate_batch(bad)
        with self.assertRaises(ValueError):
            make_history([Event(date(2025, 8, 1), "S1", np.ones((2, 3, 3)), np.ones((3, 3)))],
                         date(2025, 7, 1))

    def test_ground_projection(self):
        generator = torch.Generator().manual_seed(8)
        feats = image_features(torch.randn(320, 6, 384, generator=generator), 2)
        groups = torch.arange(32).repeat_interleave(10)
        z = aggregate(feats, groups, fit_pca(feats))
        self.assertEqual(z.shape, (32, 256))
        torch.testing.assert_close(z.norm(dim=1), torch.ones(32))

    def test_gvg_gradient(self):
        torch.manual_seed(5)
        satellite = torch.randn(32, 256, requires_grad=True)
        ground = torch.randn(32, 256)
        loss = ground_loss(ground, satellite)
        loss.backward()
        self.assertTrue(torch.isfinite(satellite.grad).all())
        self.assertGreater(satellite.grad.norm().item(), 0)
        self.assertLess(abs(ground_loss(ground, ground).item()), 1e-6)

    def test_pair_selection(self):
        rng = np.random.default_rng(448)
        dates = np.array(["2024-06-01"] * 37 + ["2025-06-02"] * 35, dtype="datetime64[D]")
        areas = np.arange(72) % 33
        rows, pos = select_pairs(dates, areas, rng)
        self.assertEqual(len(set(areas[rows])), 32)
        self.assertEqual(len(set(dates[rows])), 1)
        self.assertEqual(len(set(pos)), 16)
        with self.assertRaises(ValueError):
            select_pairs(dates, areas % 20, rng)

    def test_pretraining(self):
        a, b, pos, g = training_batch()
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "step.npz"
            values = {prefix + k: t.numpy() for prefix, x in
                      (("independent_", a), ("paired_", b)) for k, t in x.items()}
            values.update(area=np.arange(32), date=[f"2025-07-{15 + i % 15}" for i in range(32)],
                          center="2025-07-22", positions=pos.numpy(), ground=g.numpy())
            np.savez(p, **values)
            losses = []
            for variant in ("satssl", "satssl_gvg"):
                trainer = Trainer(variant)
                inputs = load_step(p, variant == "satssl_gvg")
                before = trainer.student.spatial.event_token.detach().clone()
                metrics = trainer.step(*inputs)
                self.assertTrue(np.isfinite(metrics["loss"]))
                self.assertFalse(torch.equal(before, trainer.student.spatial.event_token))
                self.assertEqual(metrics["guidance"] == 0.0, variant == "satssl")
                losses.append((metrics["independent"], metrics["paired"]))
                path = Path(tmp) / (variant + ".safetensors")
                trainer.save_encoder(path)
                self.assertEqual(load_file(str(path)).keys(), trainer.student.state_dict().keys())
            self.assertEqual(losses[0], losses[1])
            values["area"][1] = 0
            np.savez(p, **values)
            with self.assertRaises(ValueError):
                load_step(p, True)


if __name__ == "__main__":
    unittest.main()
