import unittest

import torch

from dispam.models.registry import build_model, forward_with_decoder_features
from dispam.models.urwkv import _weighted_values


class RWKVTests(unittest.TestCase):
    def test_bidirectional_scan_matches_direct_weights(self):
        torch.manual_seed(7)
        key = torch.randn(2, 7, 4)
        value = torch.randn_like(key)
        decay, first = torch.randn(4), torch.randn(4)
        positions = torch.arange(7)
        distance = (positions[:, None] - positions).abs().unsqueeze(-1)
        bias = torch.where(distance == 0, first, -(distance - 1) * decay) / 7
        for scale in (1, 500):
            weights = (key[:, None] * scale + bias).softmax(dim=2)
            expected = (weights * value[:, None]).sum(dim=2)
            actual = _weighted_values(key * scale, value, decay, first)
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    def test_both_encoder_stages_receive_gradients(self):
        torch.manual_seed(11)
        model = build_model("urwkv", 1, 1, (64, 32, 2))
        image = torch.randn(1, 1, 64, 32, 2)
        logits, features = forward_with_decoder_features(model, image)
        self.assertEqual(logits.shape, image.shape)
        self.assertEqual(features.shape, (1, 16, 64, 32, 2))
        logits.square().mean().backward()
        for stage in (model.model.Brwkv_4, model.model.Brwkv_5):
            for direction in (stage.block_forward_rwkv, stage.block_backward_rwkv):
                for name, parameter in direction.named_parameters():
                    with self.subTest(parameter=name):
                        self.assertIsNotNone(parameter.grad)
                        self.assertTrue(torch.isfinite(parameter.grad).all())
                        self.assertGreater(parameter.grad.abs().sum().item(), 0)

    def test_mixed_precision_spatial_mixing(self):
        from dispam.models.urwkv import BinaryOrientatedRWKV2D

        block = BinaryOrientatedRWKV2D(16)
        features = torch.randn(2, 16, 6, 6, dtype=torch.bfloat16)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            output = block(features)
        output.float().square().mean().backward()
        grad = block.block_forward_rwkv.att.spatial_decay.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().sum().item(), 0)
