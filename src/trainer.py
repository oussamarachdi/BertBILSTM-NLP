"""
Trainer class for training NER models with evaluation and checkpointing.

Handles training loop, validation, early stopping, and progress tracking.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, Any, Optional, Callable
from tqdm import tqdm
import numpy as np

from src.metrics import compute_metrics
from src.checkpoint import ModelCheckpoint


class Trainer:
    """
    Trainer for NER models with comprehensive training utilities.
    
    Args:
        model: PyTorch model to train
        train_loader: DataLoader for training data
        val_loader: DataLoader for validation data
        optimizer: Optimizer
        device: Device to train on ('cuda' or 'cpu')
        checkpoint_dir: Directory to save checkpoints
        idx2tag: Mapping from tag indices to tag strings (for metrics)
        max_grad_norm: Maximum gradient norm for clipping
        
    Example:
        >>> trainer = Trainer(model, train_loader, val_loader, optimizer)
        >>> trainer.train(epochs=10)
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        checkpoint_dir: str = 'outputs',
        idx2tag: Dict[int, str] = None,
        max_grad_norm: float = 5.0
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.device = device
        self.idx2tag = idx2tag
        self.max_grad_norm = max_grad_norm
        
        # Initialize checkpoint manager
        self.checkpoint = ModelCheckpoint(
            checkpoint_dir=checkpoint_dir,
            monitor='f1',
            mode='max',
            save_best_only=True,
            verbose=True
        )
        
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_f1': [],
            'val_precision': [],
            'val_recall': []
        }
    
    def train_epoch(self) -> float:
        """
        Train for one epoch.
        
        Returns:
            Average training loss
        """
        self.model.train()
        total_loss = 0
        num_batches = 0
        
        pbar = tqdm(self.train_loader, desc='Training')
        for batch in pbar:
            inputs, targets, masks = batch
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass - handle different model types
            if hasattr(self.model, 'neg_log_likelihood'):
                # BiLSTM-CRF
                loss = self.model.neg_log_likelihood(inputs, targets)
            else:
                # BERT or other models
                masks = masks.to(self.device)
                loss, _ = self.model(inputs, masks, targets)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            if self.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            
            # Update weights
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            # Update progress bar
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        return total_loss / num_batches
    
    def evaluate(self) -> Dict[str, float]:
        """
        Evaluate model on validation set.
        
        Returns:
            Dictionary with evaluation metrics
        """
        self.model.eval()
        total_loss = 0
        num_batches = 0
        
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc='Evaluating')
            for batch in pbar:
                inputs, targets, masks = batch
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                
                # Get predictions
                if hasattr(self.model, 'neg_log_likelihood'):
                    # BiLSTM-CRF
                    loss = self.model.neg_log_likelihood(inputs, targets)
                    predictions = self.model(inputs)
                else:
                    # BERT or other models
                    masks = masks.to(self.device)
                    loss, logits = self.model(inputs, masks, targets)
                    predictions = torch.argmax(logits, dim=-1)
                
                total_loss += loss.item()
                num_batches += 1
                
                # Convert to lists for metrics calculation
                for i in range(inputs.size(0)):
                    # Get actual sequence length
                    seq_len = (targets[i] != -100).sum().item()
                    
                    pred_seq = predictions[i][:seq_len].cpu().tolist()
                    label_seq = targets[i][:seq_len].cpu().tolist()
                    
                    all_predictions.append(pred_seq)
                    all_labels.append(label_seq)
        
        # Compute metrics
        metrics = compute_metrics(all_predictions, all_labels, self.idx2tag)
        metrics['loss'] = total_loss / num_batches
        
        return metrics
    
    def train(
        self,
        epochs: int,
        early_stopping_patience: int = 5,
        vocab: Dict = None,
        config: Dict = None
    ) -> Dict[str, list]:
        """
        Train model for multiple epochs with early stopping.
        
        Args:
            epochs: Number of epochs to train
            early_stopping_patience: Stop if no improvement for this many epochs
            vocab: Vocabulary to save with checkpoints
            config: Configuration to save with checkpoints
            
        Returns:
            Training history
        """
        best_f1 = 0
        patience_counter = 0
        
        print(f"\nTraining on device: {self.device}")
        print(f"Total epochs: {epochs}")
        print(f"Early stopping patience: {early_stopping_patience}\n")
        
        for epoch in range(epochs):
            print(f"\n{'='*60}")
            print(f"Epoch {epoch + 1}/{epochs}")
            print(f"{'='*60}")
            
            # Train
            train_loss = self.train_epoch()
            self.history['train_loss'].append(train_loss)
            
            # Evaluate
            val_metrics = self.evaluate()
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['val_f1'].append(val_metrics['f1'])
            self.history['val_precision'].append(val_metrics['precision'])
            self.history['val_recall'].append(val_metrics['recall'])
            
            # Print metrics
            print(f"\nTrain Loss: {train_loss:.4f}")
            print(f"Val Loss:   {val_metrics['loss']:.4f}")
            print(f"Val F1:     {val_metrics['f1']:.4f}")
            print(f"Val Prec:   {val_metrics['precision']:.4f}")
            print(f"Val Rec:    {val_metrics['recall']:.4f}")
            
            # Save checkpoint
            self.checkpoint.save(
                model=self.model,
                optimizer=self.optimizer,
                epoch=epoch,
                metrics=val_metrics,
                vocab=vocab,
                config=config
            )
            
            # Early stopping
            if val_metrics['f1'] > best_f1:
                best_f1 = val_metrics['f1']
                patience_counter = 0
            else:
                patience_counter += 1
                
            if patience_counter >= early_stopping_patience:
                print(f"\nEarly stopping triggered after {epoch + 1} epochs")
                print(f"Best F1: {best_f1:.4f}")
                break
        
        print(f"\n{'='*60}")
        print("Training completed!")
        print(f"Best F1 score: {best_f1:.4f}")
        print(f"{'='*60}\n")
        
        return self.history
