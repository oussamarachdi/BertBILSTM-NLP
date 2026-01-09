"""
Evaluation script for trained NER models.

Loads a trained model and evaluates it on test data, generating detailed
metrics reports including per-entity-type performance.

Usage:
    python evaluate.py --model-path outputs/best_model.pt --model-type bilstm
    python evaluate.py --model-path outputs/best_model.pt --model-type bert --test-data data/splits/test.conll
"""

import argparse
import torch
from torch.utils.data import DataLoader
import json

from src.config import Config
from src.preprocessing import load_conll, preprocess_data
from src.dataset import ResumeDataset, collate_fn
from src.metrics import compute_metrics, print_metrics
from src.checkpoint import ModelCheckpoint
from models.bilstm_crf import BiLSTM_CRF
from models.bert_ner import BertNER


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Evaluate Resume NER Model')
    
    parser.add_argument('--model-path', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--model-type', type=str, required=True, choices=['bilstm', 'bert'],
                        help='Type of model (bilstm or bert)')
    parser.add_argument('--test-data', type=str, default=None,
                        help='Path to test data (default: from config)')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size for evaluation')
    parser.add_argument('--device', type=str, default=None,
                        help='Device to use (cuda/cpu, default: auto-detect)')
    parser.add_argument('--output-file', type=str, default=None,
                        help='Save metrics to JSON file')
    
    return parser.parse_args()


def evaluate_model(model, test_loader, idx2tag, device):
    """
    Evaluate model on test data.
    
    Args:
        model: Trained model
        test_loader: DataLoader for test data
        idx2tag: Mapping from indices to tags
        device: Device to run evaluation on
        
    Returns:
        Dictionary with evaluation metrics
    """
    model.eval()
    model.to(device)
    
    all_predictions = []
    all_labels = []
    
    print("\nEvaluating model...")
    
    with torch.no_grad():
        for batch in test_loader:
            inputs, targets, masks = batch
            inputs = inputs.to(device)
            targets = targets.to(device)
            
            # Get predictions
            if hasattr(model, 'neg_log_likelihood'):
                # BiLSTM-CRF
                predictions = model(inputs)
            else:
                # BERT
                masks = masks.to(device)
                logits = model(inputs, masks)
                predictions = torch.argmax(logits, dim=-1)
            
            # Convert to lists
            for i in range(inputs.size(0)):
                seq_len = (targets[i] != -100).sum().item()
                
                pred_seq = predictions[i][:seq_len].cpu().tolist()
                label_seq = targets[i][:seq_len].cpu().tolist()
                
                all_predictions.append(pred_seq)
                all_labels.append(label_seq)
    
    # Compute metrics
    metrics = compute_metrics(all_predictions, all_labels, idx2tag)
    
    return metrics


def main():
    """Main evaluation function."""
    args = parse_args()
    
    # Initialize config
    config = Config()
    
    # Determine device
    if args.device:
        device = args.device
    else:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print(f"\n{'='*60}")
    print("Resume NER Model Evaluation")
    print(f"{'='*60}")
    print(f"Model path: {args.model_path}")
    print(f"Model type: {args.model_type.upper()}")
    print(f"Device: {device}")
    print(f"{'='*60}\n")
    
    # Load test data
    test_data_path = args.test_data if args.test_data else config.TEST_DATA
    print(f"Loading test data from {test_data_path}...")
    test_sentences = load_conll(test_data_path)
    print(f"Test sentences: {len(test_sentences)}")
    
    # Load checkpoint to get vocabulary
    print(f"\nLoading model checkpoint...")
    checkpoint = torch.load(args.model_path, map_location=device)
    
    vocab = checkpoint.get('vocab', None)
    if vocab is None:
        raise ValueError("Checkpoint does not contain vocabulary. Cannot evaluate.")
    
    word2idx = vocab['word2idx']
    tag2idx = vocab['tag2idx']
    idx2tag = vocab['idx2tag']
    
    # Convert idx2tag keys from strings to ints if needed
    if isinstance(list(idx2tag.keys())[0], str):
        idx2tag = {int(k): v for k, v in idx2tag.items()}
    
    print(f"Vocabulary size: {len(word2idx)}")
    print(f"Tag set size: {len(tag2idx)}")
    
    # Preprocess test data
    print("\nPreprocessing test data...")
    X_test, Y_test = preprocess_data(test_sentences, word2idx, tag2idx)
    
    # Create dataset and dataloader
    test_dataset = ResumeDataset(X_test, Y_test)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda batch: collate_fn(batch, pad_val=0, tag_pad_val=-100)
    )
    
    # Load model
    print(f"\nLoading {args.model_type.upper()} model...")
    
    if args.model_type == 'bilstm':
        model_config = checkpoint.get('config', {})
        vocab_size = model_config.get('vocab_size', len(word2idx))
        tagset_size = model_config.get('tagset_size', len(tag2idx) - 1)
        embedding_dim = model_config.get('embedding_dim', 100)
        hidden_dim = model_config.get('hidden_dim', 256)
        dropout = model_config.get('dropout', 0.3)
        
        model = BiLSTM_CRF(
            vocab_size=vocab_size,
            tagset_size=tagset_size,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            dropout=dropout
        )
    else:  # bert
        tagset_size = len(tag2idx) - 1
        model = BertNER(num_labels=tagset_size)
    
    # Load weights
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Evaluate
    metrics = evaluate_model(model, test_loader, idx2tag, device)
    
    # Print metrics
    print_metrics(metrics, detailed=True)
    
    # Save metrics to file if specified
    if args.output_file:
        # Convert metrics to JSON-serializable format
        metrics_json = {
            'precision': metrics['precision'],
            'recall': metrics['recall'],
            'f1': metrics['f1'],
            'num_true_entities': metrics['num_true_entities'],
            'num_pred_entities': metrics['num_pred_entities'],
            'per_type': {
                entity_type: {
                    'precision': type_metrics['precision'],
                    'recall': type_metrics['recall'],
                    'f1': type_metrics['f1'],
                    'support': type_metrics['support']
                }
                for entity_type, type_metrics in metrics['per_type'].items()
            }
        }
        
        with open(args.output_file, 'w') as f:
            json.dump(metrics_json, f, indent=2)
        
        print(f"\nMetrics saved to {args.output_file}")
    
    print("\nEvaluation completed!")


if __name__ == '__main__':
    main()
