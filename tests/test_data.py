"""Unit tests for data loading and augmentation."""

import pytest


class TestSyntheticDataset:
    """Tests for the synthetic dataset."""

    def test_synthetic_dataset_available(self):
        """Test that SyntheticDataset is available when torchvision is installed."""
        try:
            from data import SyntheticDataset
            assert SyntheticDataset is not None
        except ImportError:
            pytest.skip("torchvision not installed")

    def test_dataloader_available(self):
        """Test that get_dataloader is available when torchvision is installed."""
        try:
            from data import get_dataloader
            assert get_dataloader is not None
        except ImportError:
            pytest.skip("torchvision not installed")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
