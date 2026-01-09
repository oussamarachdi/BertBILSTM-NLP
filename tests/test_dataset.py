import pytest
import torch
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.dataset import ResumeDataset, collate_fn

def test_dataset_length():
    """Test dataset length."""
    X = [[1, 2, 3], [4, 5]]
    Y = [[1, 2, 3], [4, 5]]
    
    dataset = ResumeDataset(X, Y)
    assert len(dataset) == 2

def test_dataset_getitem():
    """Test dataset item retrieval."""
    X = [[1, 2, 3], [4, 5]]
    Y = [[1, 2, 3], [4, 5]]
    
    dataset = ResumeDataset(X, Y)
    
    x, y = dataset[0]
    assert torch.equal(x, torch.tensor([1, 2, 3], dtype=torch.long))
    assert torch.equal(y, torch.tensor([1, 2, 3], dtype=torch.long))
    
    x, y = dataset[1]
    assert torch.equal(x, torch.tensor([4, 5], dtype=torch.long))
    assert torch.equal(y, torch.tensor([4, 5], dtype=torch.long))

def test_collate_fn():
    """Test collate function for batching."""
    # Create sample batch
    batch = [
        (torch.tensor([1, 2, 3]), torch.tensor([1, 2, 3])),
        (torch.tensor([4, 5]), torch.tensor([4, 5]))
    ]
    
    inputs, targets, masks = collate_fn(batch, pad_val=0, tag_pad_val=0)
    
    # Check shapes
    assert inputs.shape == (2, 3)  # batch_size=2, max_len=3
    assert targets.shape == (2, 3)
    assert masks.shape == (2, 3)
    
    # Check padding
    assert inputs[0].tolist() == [1, 2, 3]
    assert inputs[1].tolist() == [4, 5, 0]  # Padded
    
    assert targets[0].tolist() == [1, 2, 3]
    assert targets[1].tolist() == [4, 5, 0]  # Padded
    
    # Check masks
    assert masks[0].tolist() == [1, 1, 1]
    assert masks[1].tolist() == [1, 1, 0]  # Last is padding

def test_collate_fn_with_ignore_index():
    """Test collate function with -100 as padding for labels."""
    batch = [
        (torch.tensor([1, 2, 3]), torch.tensor([1, 2, 3])),
        (torch.tensor([4, 5]), torch.tensor([4, 5]))
    ]
    
    inputs, targets, masks = collate_fn(batch, pad_val=0, tag_pad_val=-100)
    
    # Check that target padding uses -100
    assert targets[1].tolist() == [4, 5, -100]
