import pytest
import torch
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.bilstm_crf import BiLSTM_CRF
from models.bert_ner import BertNER

class TestBiLSTMCRF:
    def test_model_initialization(self):
        """Test BiLSTM-CRF model initialization."""
        vocab_size = 1000
        tagset_size = 10
        
        model = BiLSTM_CRF(vocab_size, tagset_size)
        
        assert model.embedding.num_embeddings == vocab_size
        assert model.tagset_size == tagset_size
        # Model now includes START and END states
        assert model.transitions.shape == (tagset_size + 2, tagset_size + 2)
    
    def test_forward_pass_shape(self):
        """Test forward pass output shape."""
        vocab_size = 1000
        tagset_size = 10
        batch_size = 4
        seq_len = 20
        
        model = BiLSTM_CRF(vocab_size, tagset_size)
        
        # Create dummy input
        x = torch.randint(0, vocab_size, (batch_size, seq_len))
        
        # Forward pass
        predictions = model(x)
        
        assert predictions.shape == (batch_size, seq_len)
        assert predictions.dtype == torch.long
    
    def test_neg_log_likelihood(self):
        """Test loss calculation."""
        vocab_size = 1000
        tagset_size = 10
        batch_size = 4
        seq_len = 20
        
        model = BiLSTM_CRF(vocab_size, tagset_size)
        
        # Create dummy input and labels
        x = torch.randint(0, vocab_size, (batch_size, seq_len))
        tags = torch.randint(0, tagset_size, (batch_size, seq_len))
        
        # Add some padding (-100)
        tags[:, -5:] = -100
        
        # Calculate loss
        loss = model.neg_log_likelihood(x, tags)
        
        assert loss.dim() == 0  # Scalar
        assert loss.item() > 0  # Loss should be positive
    
    def test_viterbi_decode(self):
        """Test Viterbi decoding."""
        vocab_size = 100
        tagset_size = 5
        batch_size = 2
        seq_len = 10
        
        model = BiLSTM_CRF(vocab_size, tagset_size)
        
        # Create dummy input
        x = torch.randint(1, vocab_size, (batch_size, seq_len))
        
        # Get predictions
        predictions = model(x)
        
        # Check output
        assert predictions.shape == (batch_size, seq_len)
        assert torch.all(predictions >= 0)
        assert torch.all(predictions < tagset_size)


class TestBertNER:
    def test_model_initialization(self):
        """Test BERT NER model initialization."""
        num_labels = 10
        
        # This will download BERT if not cached, so we'll use a small model
        model = BertNER(num_labels, model_name="bert-base-uncased")
        
        assert model.num_labels == num_labels
        assert model.classifier.out_features == num_labels
    
    def test_forward_pass_without_labels(self):
        """Test forward pass without labels (inference)."""
        num_labels = 10
        batch_size = 2
        seq_len = 15
        
        model = BertNER(num_labels, model_name="bert-base-uncased")
        
        # Create dummy input
        input_ids = torch.randint(0, 1000, (batch_size, seq_len))
        attention_mask = torch.ones(batch_size, seq_len)
        
        # Forward pass
        logits = model(input_ids, attention_mask)
        
        assert logits.shape == (batch_size, seq_len, num_labels)
    
    def test_forward_pass_with_labels(self):
        """Test forward pass with labels (training)."""
        num_labels = 10
        batch_size = 2
        seq_len = 15
        
        model = BertNER(num_labels, model_name="bert-base-uncased")
        
        # Create dummy input
        input_ids = torch.randint(0, 1000, (batch_size, seq_len))
        attention_mask = torch.ones(batch_size, seq_len)
        labels = torch.randint(0, num_labels, (batch_size, seq_len))
        
        # Add some padding
        labels[:, -3:] = -100
        
        # Forward pass
        loss, logits = model(input_ids, attention_mask, labels)
        
        assert loss.dim() == 0  # Scalar
        assert loss.item() > 0
        assert logits.shape == (batch_size, seq_len, num_labels)
    
    def test_predict(self):
        """Test prediction method."""
        num_labels = 10
        batch_size = 2
        seq_len = 15
        
        model = BertNER(num_labels, model_name="bert-base-uncased")
        
        # Create dummy input
        input_ids = torch.randint(0, 1000, (batch_size, seq_len))
        attention_mask = torch.ones(batch_size, seq_len)
        
        # Predict
        predictions = model.predict(input_ids, attention_mask)
        
        assert predictions.shape == (batch_size, seq_len)
        assert torch.all(predictions >= 0)
        assert torch.all(predictions < num_labels)
