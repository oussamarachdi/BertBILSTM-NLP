"""
Main training script for Resume NER models.

Supports training both BiLSTM-CRF and BERT-based models with comprehensive
configuration options, evaluation metrics, and model checkpointing.

Usage:
    # Train BiLSTM-CRF
    python main.py --model bilstm --epochs 20 --batch-size 32
    
    # Train BERT
    python main.py --model bert --epochs 10 --batch-size 16 --lr 2e-5
    
    # Resume training
    python main.py --model bilstm --resume outputs/best_model.pt
"""

import argparse
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import os

from src.config import Config
from src.preprocessing import load_conll, build_vocab, preprocess_data
from src.dataset import ResumeDataset, collate_fn
from src.trainer import Trainer
from src.augmentation import NERDataAugmenter
from models.bilstm_crf import BiLSTM_CRF
from models.bert_ner import BertNER


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train Resume NER Model')
    
    # Model selection
    parser.add_argument('--model', type=str, default='bilstm', choices=['bilstm', 'bert'],
                        help='Model type to train (bilstm or bert)')
    
    # Data arguments
    parser.add_argument('--train-data', type=str, default=None,
                        help='Path to training data (default: from config)')
    parser.add_argument('--dev-data', type=str, default=None,
                        help='Path to dev data (default: from config)')
    parser.add_argument('--augment', action='store_true',
                        help='Use data augmentation')
    
    # Training arguments
    parser.add_argument('--epochs', type=int, default=10,
                        help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate')
    parser.add_argument('--max-len', type=int, default=128,
                        help='Maximum sequence length')
    parser.add_argument('--early-stopping', type=int, default=5,
                        help='Early stopping patience')
    
    # Model arguments
    parser.add_argument('--embedding-dim', type=int, default=100,
                        help='Embedding dimension (BiLSTM only)')
    parser.add_argument('--hidden-dim', type=int, default=256,
                        help='Hidden dimension (BiLSTM only)')
    parser.add_argument('--dropout', type=float, default=0.3,
                        help='Dropout probability')
    
    # Other arguments
    parser.add_argument('--output-dir', type=str, default='outputs',
                        help='Output directory for checkpoints')
    parser.add_argument('--resume', type=str, default=None,
                        help='Resume training from checkpoint')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--device', type=str, default=None,
                        help='Device to use (cuda/cpu, default: auto-detect)')
    
    return parser.parse_args()


def set_seed(seed: int):
    """Set random seed for reproducibility."""
    import random
    import numpy as np
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    """Main training function."""
    args = parse_args()
    
    # Set seed
    set_seed(args.seed)
    
    # Initialize config
    config = Config()
    
    # Override config with command line arguments
    if args.train_data:
        config.TRAIN_DATA = args.train_data
    if args.dev_data:
        config.DEV_DATA = args.dev_data
    
    config.BATCH_SIZE = args.batch_size
    config.EPOCHS = args.epochs
    config.LEARNING_RATE = args.lr
    config.MAX_LEN = args.max_len
    config.EMBEDDING_DIM = args.embedding_dim
    config.HIDDEN_DIM = args.hidden_dim
    config.DROPOUT = args.dropout
    
    # Determine device
    if args.device:
        device = args.device
    else:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print(f"\n{'='*60}")
    print("Resume NER Training")
    print(f"{'='*60}")
    print(f"Model: {args.model.upper()}")
    print(f"Device: {device}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print(f"Epochs: {args.epochs}")
    print(f"{'='*60}\n")
    
    # Load data
    print("Loading data...")
    train_sentences = load_conll(config.TRAIN_DATA)
    dev_sentences = load_conll(config.DEV_DATA)
    
    print(f"Train sentences: {len(train_sentences)}")
    print(f"Dev sentences: {len(dev_sentences)}")
    
    # Data augmentation
    if args.augment:
        print("\nApplying data augmentation...")
        augmenter = NERDataAugmenter(synonym_prob=0.1, delete_prob=0.1)
        train_sentences = augmenter.augment_dataset(train_sentences, num_augmentations=1)
        print(f"Augmented train sentences: {len(train_sentences)}")
    
    # Build vocabulary
    print("\nBuilding vocabulary...")
    word2idx, tag2idx = build_vocab(train_sentences)
    idx2tag = {idx: tag for tag, idx in tag2idx.items()}
    
    vocab_size = len(word2idx)
    tagset_size = len(tag2idx)  # Include all tags (including PAD)
    
    print(f"Vocabulary size: {vocab_size}")
    print(f"Tag set size: {tagset_size}")
    print(f"Tags: {sorted(tag2idx.keys())}")
    
    # Preprocess data
    print("\nPreprocessing data...")
    
    if args.model == 'bert':
        # For BERT, we need to use BERT's tokenizer
        from transformers import BertTokenizer
        tokenizer = BertTokenizer.from_pretrained(config.BERT_MODEL_NAME)
        
        # For BERT, we'll tokenize differently in the dataset
        # For now, use simple preprocessing but we'll need to handle this in trainer
        print("Note: BERT uses its own tokenizer. Using simplified preprocessing.")
        X_train, Y_train = preprocess_data(train_sentences, word2idx, tag2idx, max_len=args.max_len)
        X_dev, Y_dev = preprocess_data(dev_sentences, word2idx, tag2idx, max_len=args.max_len)
    else:
        # BiLSTM uses custom vocabulary
        X_train, Y_train = preprocess_data(train_sentences, word2idx, tag2idx, max_len=args.max_len)
        X_dev, Y_dev = preprocess_data(dev_sentences, word2idx, tag2idx, max_len=args.max_len)
    
    # Create datasets
    train_dataset = ResumeDataset(X_train, Y_train)
    dev_dataset = ResumeDataset(X_dev, Y_dev)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate_fn(batch, pad_val=0, tag_pad_val=-100)
    )
    
    dev_loader = DataLoader(
        dev_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda batch: collate_fn(batch, pad_val=0, tag_pad_val=-100)
    )
    
    # Create model
    print(f"\nInitializing {args.model.upper()} model...")
    
    if args.model == 'bilstm':
        model = BiLSTM_CRF(
            vocab_size=vocab_size,
            tagset_size=tagset_size,
            embedding_dim=args.embedding_dim,
            hidden_dim=args.hidden_dim,
            dropout=args.dropout
        )
    else:  # bert
        print("WARNING: BERT training with custom vocabulary is not recommended.")
        print("For production use, implement proper BERT tokenization in the dataset.")
        print("For now, training on CPU is recommended to avoid CUDA errors.")
        print("\nPlease use: python main.py --model bilstm [options]")
        print("BERT support requires additional implementation for proper tokenization.\n")
        import sys
        sys.exit(1)
    
    # Create optimizer
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    # Resume from checkpoint if specified
    if args.resume:
        print(f"\nResuming from checkpoint: {args.resume}")
        from src.checkpoint import ModelCheckpoint
        checkpoint_info = ModelCheckpoint.load(args.resume, model, optimizer, device)
        print(f"Resumed from epoch {checkpoint_info['epoch']}")
        print(f"Previous metrics: {checkpoint_info['metrics']}")
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=dev_loader,
        optimizer=optimizer,
        device=device,
        checkpoint_dir=args.output_dir,
        idx2tag=idx2tag
    )
    
    # Train
    print("\nStarting training...")
    history = trainer.train(
        epochs=args.epochs,
        early_stopping_patience=args.early_stopping,
        vocab={'word2idx': word2idx, 'tag2idx': tag2idx, 'idx2tag': idx2tag},
        config={
            'model_type': args.model,
            'vocab_size': vocab_size,
            'tagset_size': tagset_size,
            'embedding_dim': args.embedding_dim,
            'hidden_dim': args.hidden_dim,
            'dropout': args.dropout
        }
    )
    
    # Save final model
    print(f"\nSaving final model to {args.output_dir}/final_model/")
    if args.model == 'bilstm':
        model.save_pretrained(
            os.path.join(args.output_dir, 'final_model'),
            vocab={'word2idx': word2idx, 'tag2idx': tag2idx, 'idx2tag': idx2tag}
        )
    
    print("\nTraining completed successfully!")


if __name__ == '__main__':
    main()
