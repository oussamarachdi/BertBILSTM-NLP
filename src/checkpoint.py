"""
Model checkpointing utilities for saving and loading models.

Handles saving model weights, optimizer state, vocabulary, and configuration
to enable training resumption and model deployment.
"""

import os
import json
import torch
from typing import Dict, Any, Optional
from pathlib import Path


class ModelCheckpoint:
    """
    Handles model checkpointing with best model tracking.
    
    Args:
        checkpoint_dir: Directory to save checkpoints
        monitor: Metric to monitor for best model (e.g., 'f1', 'loss')
        mode: 'max' for metrics to maximize, 'min' for metrics to minimize
        save_best_only: If True, only save when monitored metric improves
        verbose: Print messages when saving
    
    Example:
        >>> checkpoint = ModelCheckpoint('outputs/', monitor='f1', mode='max')
        >>> checkpoint.save(model, optimizer, epoch=1, metrics={'f1': 0.85})
    """
    
    def __init__(
        self,
        checkpoint_dir: str,
        monitor: str = 'f1',
        mode: str = 'max',
        save_best_only: bool = True,
        verbose: bool = True
    ):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.monitor = monitor
        self.mode = mode
        self.save_best_only = save_best_only
        self.verbose = verbose
        
        self.best_score = float('-inf') if mode == 'max' else float('inf')
        self.best_epoch = -1
    
    def is_better(self, score: float) -> bool:
        """Check if current score is better than best score."""
        if self.mode == 'max':
            return score > self.best_score
        else:
            return score < self.best_score
    
    def save(
        self,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        epoch: int = 0,
        metrics: Dict[str, float] = None,
        vocab: Dict[str, Any] = None,
        config: Dict[str, Any] = None,
        filename: str = None
    ):
        """
        Save model checkpoint.
        
        Args:
            model: PyTorch model to save
            optimizer: Optimizer state to save (for resuming training)
            epoch: Current epoch number
            metrics: Dictionary of evaluation metrics
            vocab: Vocabulary dictionaries (word2idx, tag2idx)
            config: Model configuration
            filename: Custom filename (default: checkpoint_epoch_{epoch}.pt)
        """
        metrics = metrics or {}
        
        # Check if this is the best model
        score = metrics.get(self.monitor, None)
        is_best = False
        
        if score is not None and self.is_better(score):
            self.best_score = score
            self.best_epoch = epoch
            is_best = True
        
        # Skip saving if not best and save_best_only is True
        if self.save_best_only and not is_best:
            return
        
        # Prepare checkpoint
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'metrics': metrics,
        }
        
        if optimizer is not None:
            checkpoint['optimizer_state_dict'] = optimizer.state_dict()
        
        if vocab is not None:
            checkpoint['vocab'] = vocab
        
        if config is not None:
            checkpoint['config'] = config
        
        # Determine filename
        if filename is None:
            if is_best:
                filename = 'best_model.pt'
            else:
                filename = f'checkpoint_epoch_{epoch}.pt'
        
        filepath = self.checkpoint_dir / filename
        
        # Save checkpoint
        torch.save(checkpoint, filepath)
        
        if self.verbose:
            msg = f"Saved checkpoint to {filepath}"
            if is_best:
                msg += f" (best {self.monitor}: {score:.4f})"
            print(msg)
        
        # Save metadata
        if is_best:
            metadata = {
                'best_epoch': epoch,
                'best_score': score,
                'monitor': self.monitor,
                'metrics': metrics
            }
            metadata_path = self.checkpoint_dir / 'best_model_metadata.json'
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
    
    @staticmethod
    def load(
        filepath: str,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        device: str = 'cpu'
    ) -> Dict[str, Any]:
        """
        Load model checkpoint.
        
        Args:
            filepath: Path to checkpoint file
            model: Model to load weights into
            optimizer: Optimizer to load state into (optional)
            device: Device to load model to
        
        Returns:
            Dictionary with epoch, metrics, vocab, config
        
        Example:
            >>> model = BiLSTM_CRF(vocab_size, tagset_size)
            >>> info = ModelCheckpoint.load('outputs/best_model.pt', model)
            >>> print(f"Loaded model from epoch {info['epoch']}")
        """
        checkpoint = torch.load(filepath, map_location=device)
        
        # Load model weights
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # Load optimizer state if provided
        if optimizer is not None and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        return {
            'epoch': checkpoint.get('epoch', 0),
            'metrics': checkpoint.get('metrics', {}),
            'vocab': checkpoint.get('vocab', None),
            'config': checkpoint.get('config', None)
        }
