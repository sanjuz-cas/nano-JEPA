"""Unit tests for Nano JEPA model components."""

import math
import pytest
import torch
from model import (
    MLP,
    Attention,
    Block,
    Transformer,
    NanoJEPA,
    variance_loss,
    covariance_loss,
    jepa_loss,
)


class TestMLP:
    """Tests for the MLP module."""

    def test_mlp_forward(self):
        """Test MLP forward pass."""
        dim = 128
        hidden_dim = 256
        batch_size = 4
        seq_len = 16

        mlp = MLP(dim=dim, hidden_dim=hidden_dim)
        x = torch.randn(batch_size, seq_len, dim)
        out = mlp(x)

        assert out.shape == (batch_size, seq_len, dim)

    def test_mlp_parameters(self):
        """Test MLP has correct parameters."""
        dim = 64
        hidden_dim = 128

        mlp = MLP(dim=dim, hidden_dim=hidden_dim)

        # Check fc1 and fc2 exist
        assert hasattr(mlp, "fc1")
        assert hasattr(mlp, "fc2")
        assert hasattr(mlp, "act")

        # Check dimensions
        assert mlp.fc1.in_features == dim
        assert mlp.fc1.out_features == hidden_dim
        assert mlp.fc2.in_features == hidden_dim
        assert mlp.fc2.out_features == dim


class TestAttention:
    """Tests for the Attention module."""

    def test_attention_forward(self):
        """Test attention forward pass."""
        dim = 192
        heads = 6
        batch_size = 2
        seq_len = 32

        attn = Attention(dim=dim, heads=heads)
        x = torch.randn(batch_size, seq_len, dim)
        out = attn(x)

        assert out.shape == (batch_size, seq_len, dim)

    def test_attention_head_dim(self):
        """Test attention head dimension calculation."""
        dim = 256
        heads = 8

        attn = Attention(dim=dim, heads=heads)

        assert attn.head_dim == dim // heads
        assert attn.heads == heads

    def test_attention_assertion(self):
        """Test attention fails when dim not divisible by heads."""
        with pytest.raises(AssertionError):
            Attention(dim=100, heads=7)  # 100 is not divisible by 7


class TestBlock:
    """Tests for the Transformer Block module."""

    def test_block_forward(self):
        """Test block forward pass."""
        dim = 128
        heads = 4
        mlp_ratio = 4.0
        batch_size = 2
        seq_len = 16

        block = Block(dim=dim, heads=heads, mlp_ratio=mlp_ratio)
        x = torch.randn(batch_size, seq_len, dim)
        out = block(x)

        assert out.shape == (batch_size, seq_len, dim)

    def test_block_residual(self):
        """Test that block preserves residual connection."""
        dim = 64
        heads = 2
        mlp_ratio = 2.0

        block = Block(dim=dim, heads=heads, mlp_ratio=mlp_ratio)

        x = torch.randn(1, 8, dim)
        out = block(x)

        # Output should be different from input (due to learned transformations)
        assert not torch.allclose(x, out)


class TestTransformer:
    """Tests for the Transformer module."""

    def test_transformer_forward(self):
        """Test transformer forward pass."""
        dim = 128
        depth = 3
        heads = 4
        mlp_ratio = 4.0
        batch_size = 2
        seq_len = 16

        transformer = Transformer(dim=dim, depth=depth, heads=heads, mlp_ratio=mlp_ratio)
        x = torch.randn(batch_size, seq_len, dim)
        out = transformer(x)

        assert out.shape == (batch_size, seq_len, dim)

    def test_transformer_gradient_checkpointing(self):
        """Test transformer with gradient checkpointing enabled."""
        dim = 64
        depth = 2
        heads = 2
        mlp_ratio = 2.0

        transformer = Transformer(
            dim=dim, depth=depth, heads=heads, mlp_ratio=mlp_ratio, grad_ckpt=True
        )

        x = torch.randn(1, 8, dim, requires_grad=True)
        out = transformer(x)
        loss = out.sum()
        loss.backward()

        assert x.grad is not None


class TestNanoJEPA:
    """Tests for the main NanoJEPA model."""

    def test_nanojepa_initialization(self):
        """Test NanoJEPA model initialization."""
        model = NanoJEPA(
            img_size=64,
            patch_size=8,
            embed_dim=128,
            context_depth=2,
            target_depth=2,
            predictor_depth=1,
            heads=4,
            mlp_ratio=4.0,
            mask_ratio=0.75,
            grad_ckpt=False,
        )

        assert model.img_size == 64
        assert model.patch_size == 8
        assert model.embed_dim == 128
        assert model.num_patches == 64  # (64/8)^2
        assert model.num_keep == 16  # 64 * (1 - 0.75)

    def test_nanojepa_forward(self):
        """Test NanoJEPA forward pass."""
        model = NanoJEPA(
            img_size=64,
            patch_size=8,
            embed_dim=128,
            context_depth=2,
            target_depth=2,
            predictor_depth=1,
            heads=4,
            grad_ckpt=False,
        )

        batch_size = 2
        x = torch.randn(batch_size, 3, 64, 64)
        pred_mask, target_mask = model(x)

        num_masked = model.num_patches - model.num_keep
        expected_len = batch_size * num_masked

        assert pred_mask.shape == (expected_len, model.embed_dim)
        assert target_mask.shape == (expected_len, model.embed_dim)
        assert target_mask.requires_grad is False

    def test_nanojepa_target_encoder_frozen(self):
        """Test that target encoder parameters are frozen."""
        model = NanoJEPA(
            img_size=32,
            patch_size=8,
            embed_dim=64,
            context_depth=1,
            target_depth=1,
            predictor_depth=1,
            heads=2,
            grad_ckpt=False,
        )

        for param in model.target_encoder.parameters():
            assert param.requires_grad is False

        for param in model.target_patch_embed.parameters():
            assert param.requires_grad is False

        assert model.target_pos_embed.requires_grad is False

    def test_nanojepa_update_target(self):
        """Test EMA target update."""
        model = NanoJEPA(
            img_size=32,
            patch_size=8,
            embed_dim=64,
            context_depth=1,
            target_depth=1,
            predictor_depth=1,
            heads=2,
            grad_ckpt=False,
        )

        # Store initial target parameters
        initial_target_param = model.target_encoder.blocks[0].norm1.weight.clone()
        initial_context_param = model.context_encoder.blocks[0].norm1.weight.clone()

        # Modify context encoder slightly
        with torch.no_grad():
            model.context_encoder.blocks[0].norm1.weight += 0.1

        # Update target with momentum
        model.update_target(momentum=0.99)

        updated_target_param = model.target_encoder.blocks[0].norm1.weight

        # Target should have moved towards context
        assert not torch.allclose(initial_target_param, updated_target_param)

    def test_nanojepa_different_resolutions(self):
        """Test NanoJEPA with different image resolutions."""
        configs = [
            (32, 8),
            (64, 8),
            (128, 16),
            (224, 16),
        ]

        for img_size, patch_size in configs:
            model = NanoJEPA(
                img_size=img_size,
                patch_size=patch_size,
                embed_dim=64,
                context_depth=1,
                target_depth=1,
                predictor_depth=1,
                heads=2,
                grad_ckpt=False,
            )

            x = torch.randn(1, 3, img_size, img_size)
            pred_mask, target_mask = model(x)

            assert pred_mask.shape[0] > 0
            assert target_mask.shape[0] > 0

    def test_nanojepa_masking_strategies(self):
        """Test hybrid masking (block vs random)."""
        # Low resolution - should use random masking
        model_low = NanoJEPA(img_size=32, patch_size=8, embed_dim=64, heads=2)
        visible_low, mask_low = model_low.make_mask_ids(2, torch.device("cpu"))

        # High resolution - should use block masking
        model_high = NanoJEPA(img_size=128, patch_size=8, embed_dim=64, heads=2)
        visible_high, mask_high = model_high.make_mask_ids(2, torch.device("cpu"))

        # Both should have correct number of visible/masked patches
        assert visible_low.shape[1] == model_low.num_keep
        assert mask_low.shape[1] == model_low.num_patches - model_low.num_keep

        assert visible_high.shape[1] == model_high.num_keep
        assert mask_high.shape[1] == model_high.num_patches - model_high.num_keep


class TestLossFunctions:
    """Tests for JEPA loss functions."""

    def test_variance_loss(self):
        """Test variance loss computation."""
        x = torch.randn(32, 64)
        loss = variance_loss(x)

        assert loss.dim() == 0
        assert loss >= 0

    def test_covariance_loss(self):
        """Test covariance loss computation."""
        x = torch.randn(32, 64)
        loss = covariance_loss(x)

        assert loss.dim() == 0
        assert loss >= 0

    def test_covariance_loss_small_batch(self):
        """Test covariance loss with batch size < 2."""
        x = torch.randn(1, 64)
        loss = covariance_loss(x)

        assert loss == 0

    def test_jepa_loss(self):
        """Test full JEPA loss."""
        pred = torch.randn(64, 128)
        target = torch.randn(64, 128)

        loss = jepa_loss(pred, target, std_weight=0.05, cov_weight=0.04)

        assert loss.dim() == 0
        assert loss >= 0

    def test_jepa_loss_without_regularization(self):
        """Test JEPA loss without variance/covariance regularization."""
        pred = torch.randn(64, 128)
        target = torch.randn(64, 128)

        loss = jepa_loss(pred, target, std_weight=0.0, cov_weight=0.0)

        # Should be just smooth L1 loss
        expected = torch.nn.functional.smooth_l1_loss(pred, target, beta=1.0)
        assert torch.isclose(loss, expected)

    def test_jepa_loss_perfect_prediction(self):
        """Test JEPA loss with perfect prediction."""
        x = torch.randn(64, 128)

        loss = jepa_loss(x, x, std_weight=0.05, cov_weight=0.04)

        # Loss should be very small (only regularization terms)
        assert loss < 1.0


class TestIntegration:
    """Integration tests for training workflow."""

    def test_training_step(self):
        """Test a single training step."""
        model = NanoJEPA(
            img_size=32,
            patch_size=8,
            embed_dim=64,
            context_depth=1,
            target_depth=1,
            predictor_depth=1,
            heads=2,
            grad_ckpt=False,
        )

        model.train()
        x = torch.randn(4, 3, 32, 32)

        pred_mask, target_mask = model(x)
        loss = jepa_loss(pred_mask, target_mask)

        loss.backward()

        # Check gradients exist for trainable parameters
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"

    def test_checkpoint_save_load(self):
        """Test saving and loading model checkpoint."""
        import tempfile
        import os

        model = NanoJEPA(
            img_size=32,
            patch_size=8,
            embed_dim=64,
            context_depth=1,
            target_depth=1,
            predictor_depth=1,
            heads=2,
            grad_ckpt=False,
        )

        # Save checkpoint
        with tempfile.NamedTemporaryFile(suffix=".pth", delete=False) as tmp:
            checkpoint = {
                "model": model.state_dict(),
                "epoch": 5,
                "loss": 0.5,
            }
            torch.save(checkpoint, tmp.name)
            tmp_path = tmp.name

        try:
            # Load checkpoint
            loaded_checkpoint = torch.load(tmp_path, weights_only=True)
            loaded_model = NanoJEPA(
                img_size=32,
                patch_size=8,
                embed_dim=64,
                context_depth=1,
                target_depth=1,
                predictor_depth=1,
                heads=2,
                grad_ckpt=False,
            )
            loaded_model.load_state_dict(loaded_checkpoint["model"])

            # Verify parameters match
            for (name1, param1), (name2, param2) in zip(
                model.named_parameters(), loaded_model.named_parameters()
            ):
                assert torch.allclose(param1, param2), f"Mismatch in {name1}"

            assert loaded_checkpoint["epoch"] == 5
            assert loaded_checkpoint["loss"] == 0.5

        finally:
            os.unlink(tmp_path)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
