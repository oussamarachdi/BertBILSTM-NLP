"""
Evaluation metrics for Named Entity Recognition.

This module provides functions to compute precision, recall, F1-score
for NER tasks at both token-level and entity-level.
"""

from typing import List, Dict, Tuple
from collections import defaultdict
import numpy as np


def get_entities(labels: List[str]) -> List[Tuple[str, int, int]]:
    """
    Extract entities from BIO-tagged sequence.
    
    Args:
        labels: List of BIO tags (e.g., ['B-SKILL', 'I-SKILL', 'O'])
    
    Returns:
        List of tuples (entity_type, start_idx, end_idx)
    
    Example:
        >>> get_entities(['B-SKILL', 'I-SKILL', 'O', 'B-NAME'])
        [('SKILL', 0, 2), ('NAME', 3, 4)]
    """
    entities = []
    current_entity = None
    start_idx = 0
    
    for i, label in enumerate(labels):
        if label.startswith('B-'):
            # Save previous entity if exists
            if current_entity is not None:
                entities.append((current_entity, start_idx, i))
            # Start new entity
            current_entity = label[2:]  # Remove 'B-' prefix
            start_idx = i
        elif label.startswith('I-'):
            # Continue current entity
            entity_type = label[2:]  # Remove 'I-' prefix
            if current_entity != entity_type:
                # Invalid sequence: I- without matching B-
                if current_entity is not None:
                    entities.append((current_entity, start_idx, i))
                current_entity = entity_type
                start_idx = i
        else:  # 'O' or other
            # End current entity
            if current_entity is not None:
                entities.append((current_entity, start_idx, i))
                current_entity = None
    
    # Don't forget last entity
    if current_entity is not None:
        entities.append((current_entity, start_idx, len(labels)))
    
    return entities


def compute_metrics(
    predictions: List[List[str]], 
    labels: List[List[str]],
    idx2tag: Dict[int, str] = None
) -> Dict[str, float]:
    """
    Compute precision, recall, and F1-score for NER predictions.
    
    Args:
        predictions: List of predicted tag sequences (as strings or indices)
        labels: List of ground truth tag sequences (as strings or indices)
        idx2tag: Optional mapping from indices to tag strings
    
    Returns:
        Dictionary with overall and per-entity metrics
    
    Example:
        >>> preds = [['B-SKILL', 'I-SKILL', 'O']]
        >>> labels = [['B-SKILL', 'I-SKILL', 'B-NAME']]
        >>> metrics = compute_metrics(preds, labels)
        >>> print(f"F1: {metrics['f1']:.2f}")
    """
    # Convert indices to tags if needed
    if idx2tag is not None:
        predictions = [[idx2tag.get(idx, 'O') for idx in pred] for pred in predictions]
        labels = [[idx2tag.get(idx, 'O') for idx in label] for label in labels]
    
    # Entity-level metrics
    true_entities = []
    pred_entities = []
    
    for pred_seq, label_seq in zip(predictions, labels):
        # Ensure same length
        min_len = min(len(pred_seq), len(label_seq))
        pred_seq = pred_seq[:min_len]
        label_seq = label_seq[:min_len]
        
        true_entities.extend(get_entities(label_seq))
        pred_entities.extend(get_entities(pred_seq))
    
    # Convert to sets for comparison
    true_set = set(true_entities)
    pred_set = set(pred_entities)
    
    # Calculate metrics
    tp = len(true_set & pred_set)  # True positives
    fp = len(pred_set - true_set)  # False positives
    fn = len(true_set - pred_set)  # False negatives
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    # Per-entity-type metrics
    entity_types = set([e[0] for e in true_entities] + [e[0] for e in pred_entities])
    per_type_metrics = {}
    
    for entity_type in entity_types:
        true_type = set([e for e in true_entities if e[0] == entity_type])
        pred_type = set([e for e in pred_entities if e[0] == entity_type])
        
        tp_type = len(true_type & pred_type)
        fp_type = len(pred_type - true_type)
        fn_type = len(true_type - pred_type)
        
        p_type = tp_type / (tp_type + fp_type) if (tp_type + fp_type) > 0 else 0.0
        r_type = tp_type / (tp_type + fn_type) if (tp_type + fn_type) > 0 else 0.0
        f1_type = 2 * p_type * r_type / (p_type + r_type) if (p_type + r_type) > 0 else 0.0
        
        per_type_metrics[entity_type] = {
            'precision': p_type,
            'recall': r_type,
            'f1': f1_type,
            'support': len(true_type)
        }
    
    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'per_type': per_type_metrics,
        'num_true_entities': len(true_entities),
        'num_pred_entities': len(pred_entities)
    }


def print_metrics(metrics: Dict[str, float], detailed: bool = True):
    """
    Pretty print evaluation metrics.
    
    Args:
        metrics: Dictionary returned by compute_metrics
        detailed: Whether to print per-entity-type metrics
    """
    print("\n" + "="*60)
    print("EVALUATION METRICS")
    print("="*60)
    print(f"Overall Precision: {metrics['precision']:.4f}")
    print(f"Overall Recall:    {metrics['recall']:.4f}")
    print(f"Overall F1-Score:  {metrics['f1']:.4f}")
    print(f"\nTrue Entities:     {metrics['num_true_entities']}")
    print(f"Predicted Entities: {metrics['num_pred_entities']}")
    
    if detailed and 'per_type' in metrics:
        print("\n" + "-"*60)
        print("PER-ENTITY-TYPE METRICS")
        print("-"*60)
        print(f"{'Entity Type':<15} {'Precision':<12} {'Recall':<12} {'F1':<12} {'Support':<10}")
        print("-"*60)
        
        for entity_type, type_metrics in sorted(metrics['per_type'].items()):
            print(f"{entity_type:<15} "
                  f"{type_metrics['precision']:<12.4f} "
                  f"{type_metrics['recall']:<12.4f} "
                  f"{type_metrics['f1']:<12.4f} "
                  f"{type_metrics['support']:<10}")
    
    print("="*60 + "\n")
