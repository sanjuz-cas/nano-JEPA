"""Configuration tests for Nano JEPA."""

import pytest
from config import Config, parse_config
import sys


def get_args(args_list):
    """Helper to parse args from list."""
    old_argv = sys.argv
    try:
        sys.argv = ['test'] + args_list
        return parse_config()
    finally:
        sys.argv = old_argv


class TestConfig:
    """Tests for configuration defaults and parsing."""

    def test_default_config(self):
        """Test default configuration values."""
        args = get_args([])

        assert args.data_path == "./dataset"
        assert args.output_dir == "./outputs"
        assert args.img_size == 64
        assert args.patch_size == 8
        assert args.embed_dim == 384
        assert args.context_depth == 6
        assert args.target_depth == 6
        assert args.predictor_depth == 3
        assert args.heads == 12
        assert args.mlp_ratio == 4.0
        assert args.mask_ratio == 0.75
        assert args.batch_size == 256
        assert args.epochs == 20
        assert args.lr == 3e-4

    def test_custom_data_path(self):
        """Test custom data path."""
        args = get_args(["--data-path", "/custom/path"])
        assert args.data_path == "/custom/path"

    def test_custom_model_params(self):
        """Test custom model parameters."""
        args = get_args([
            "--img-size", "224",
            "--patch-size", "16",
            "--embed-dim", "768",
            "--context-depth", "12",
        ])

        assert args.img_size == 224
        assert args.patch_size == 16
        assert args.embed_dim == 768
        assert args.context_depth == 12

    def test_custom_training_params(self):
        """Test custom training parameters."""
        args = get_args([
            "--batch-size", "128",
            "--epochs", "50",
            "--lr", "1e-3",
            "--weight-decay", "0.1",
        ])

        assert args.batch_size == 128
        assert args.epochs == 50
        assert args.lr == 1e-3
        assert args.weight_decay == 0.1

    def test_boolean_flags(self):
        """Test boolean flag parsing."""
        args = get_args(["--compile", "--synthetic", "--tsne"])

        assert args.compile is True
        assert args.synthetic is True
        assert args.tsne is True

    def test_negative_boolean_flags(self):
        """Test negative boolean flags."""
        args = get_args([
            "--compile", "false",
            "--aug", "false",
            "--scale-lr", "false",
        ])

        assert args.compile is False
        assert args.aug is False
        assert args.scale_lr is False

    def test_output_dir(self):
        """Test custom output directory."""
        args = get_args(["--output-dir", "/custom/outputs"])
        assert args.output_dir == "/custom/outputs"

    def test_warmup_epochs(self):
        """Test warmup epochs parameter."""
        args = get_args(["--warmup-epochs", "5"])
        assert args.warmup_epochs == 5

    def test_save_every(self):
        """Test checkpoint saving frequency."""
        args = get_args(["--save-every", "10"])
        assert args.save_every == 10

    def test_flops_per_image(self):
        """Test FLOPs per image parameter."""
        args = get_args(["--flops-per-image", "48e9"])
        assert args.flops_per_image == 48e9

    def test_peak_tflops(self):
        """Test peak TFLOPs parameter."""
        args = get_args(["--peak-tflops", "312.0"])
        assert args.peak_tflops == 312.0

    def test_compile_mode(self):
        """Test torch.compile mode."""
        args = get_args(["--compile-mode", "reduce-overhead"])
        assert args.compile_mode == "reduce-overhead"

    def test_mask_ratio_range(self):
        """Test mask ratio parameter."""
        args = get_args(["--mask-ratio", "0.5"])
        assert args.mask_ratio == 0.5

        args = get_args(["--mask-ratio", "0.9"])
        assert args.mask_ratio == 0.9

    def test_all_heads_options(self):
        """Test different attention head configurations."""
        for heads in [4, 6, 8, 12, 16]:
            args = get_args(["--heads", str(heads)])
            assert args.heads == heads

    def test_mlp_ratio_variations(self):
        """Test different MLP ratio values."""
        for ratio in [2.0, 3.0, 4.0, 6.0]:
            args = get_args(["--mlp-ratio", str(ratio)])
            assert args.mlp_ratio == ratio

    def test_tsne_samples(self):
        """Test t-SNE samples parameter."""
        args = get_args(["--tsne-samples", "1000"])
        assert args.tsne_samples == 1000

    def test_benchmark_steps(self):
        """Test benchmark steps parameter."""
        args = get_args(["--benchmark-steps", "100"])
        assert args.benchmark_steps == 100

    def test_resume_checkpoint(self):
        """Test resume checkpoint path."""
        args = get_args(["--resume", "./outputs/checkpoint.pth"])
        assert args.resume == "./outputs/checkpoint.pth"

    def test_static_graph_flag(self):
        """Test static graph flag for DDP."""
        args = get_args(["--static-graph", "true"])
        assert args.static_graph is True

        args = get_args(["--static-graph", "false"])
        assert args.static_graph is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
