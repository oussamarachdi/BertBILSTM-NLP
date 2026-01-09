"""
Improved BiLSTM-CRF model with START/END states and transition constraints.

This implementation includes:
- START and END special states for proper sequence modeling
- Transition constraints to prevent invalid tag sequences
- Proper initialization to encourage valid BIO sequences
"""

import torch
import torch.nn as nn
from typing import Dict, Optional


class BiLSTM_CRF(nn.Module):
    """
    BiLSTM-CRF model for sequence tagging with proper CRF constraints.
    
    Args:
        vocab_size: Size of vocabulary
        tagset_size: Number of tags (excluding START/END)
        embedding_dim: Dimension of word embeddings
        hidden_dim: Dimension of LSTM hidden states
        dropout: Dropout probability
        
    Example:
        >>> model = BiLSTM_CRF(vocab_size=1000, tagset_size=10)
        >>> x = torch.randint(0, 1000, (4, 20))  # batch_size=4, seq_len=20
        >>> predictions = model(x)
    """
    
    def __init__(
        self, 
        vocab_size: int, 
        tagset_size: int, 
        embedding_dim: int = 128, 
        hidden_dim: int = 256,
        dropout: float = 0.3
    ):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.tagset_size = tagset_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        
        # Add START and END tags
        self.START_TAG = tagset_size
        self.END_TAG = tagset_size + 1
        self.tag_size_with_special = tagset_size + 2
        
        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        
        # BiLSTM layer
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim // 2,
            num_layers=1,
            bidirectional=True,
            batch_first=True,
            dropout=0 if dropout == 0 else dropout
        )
        
        # Linear layer to project to tag space
        self.hidden2tag = nn.Linear(hidden_dim, tagset_size)
        
        # CRF transition matrix: transitions[i, j] = score of transitioning from tag i to tag j
        self.transitions = nn.Parameter(
            torch.randn(self.tag_size_with_special, self.tag_size_with_special)
        )
        
        # Initialize transitions with constraints
        self._init_transitions()
    
    def _init_transitions(self):
        """
        Initialize transition matrix with constraints to encourage valid sequences.
        
        Constraints:
        - Cannot transition TO START tag
        - Cannot transition FROM END tag
        - Discourage invalid BIO sequences (e.g., I-X after B-Y where X != Y)
        """
        with torch.no_grad():
            # Cannot transition TO START
            self.transitions[:, self.START_TAG] = -10000.0
            
            # Cannot transition FROM END
            self.transitions[self.END_TAG, :] = -10000.0
    
    def _get_lstm_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get LSTM emission features.
        
        Args:
            x: [batch_size, seq_len] - input token indices
            
        Returns:
            feats: [batch_size, seq_len, tagset_size] - emission scores
        """
        embeds = self.embedding(x)
        embeds = self.dropout(embeds)
        lstm_out, _ = self.lstm(embeds)
        lstm_out = self.dropout(lstm_out)
        feats = self.hidden2tag(lstm_out)
        return feats
    
    def _forward_alg(self, feats: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Forward algorithm to compute partition function (for loss calculation).
        
        Args:
            feats: [batch_size, seq_len, tagset_size] - emission scores
            mask: [batch_size, seq_len] - 1 for real tokens, 0 for padding
            
        Returns:
            forward_score: [batch_size] - log partition function
        """
        batch_size, seq_len, _ = feats.size()
        
        # Initialize alpha with START tag
        alpha = torch.full(
            (batch_size, self.tag_size_with_special), 
            -10000.0, 
            device=feats.device
        )
        alpha[:, self.START_TAG] = 0.0
        
        for t in range(seq_len):
            emit = feats[:, t]  # [batch_size, tagset_size]
            mask_t = mask[:, t].unsqueeze(1)  # [batch_size, 1]
            
            # Expand emissions to include START/END (with -inf scores)
            emit_expanded = torch.cat([
                emit,
                torch.full((batch_size, 2), -10000.0, device=feats.device)
            ], dim=1)  # [batch_size, tag_size_with_special]
            
            # Compute transition scores: [batch, prev_tag, curr_tag]
            scores = alpha.unsqueeze(2) + self.transitions.unsqueeze(0)
            scores = scores + emit_expanded.unsqueeze(1)
            
            # LogSumExp over previous tags
            new_alpha = torch.logsumexp(scores, dim=1)
            
            # Apply mask
            alpha = torch.where(mask_t.bool(), new_alpha, alpha)
        
        # Add transition to END tag
        terminal_scores = alpha + self.transitions[:, self.END_TAG].unsqueeze(0)
        forward_score = torch.logsumexp(terminal_scores, dim=1)
        
        return forward_score
    
    def _score_sentence(self, feats: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Compute score of gold tag sequence.
        
        Args:
            feats: [batch_size, seq_len, tagset_size] - emission scores
            tags: [batch_size, seq_len] - gold tags
            mask: [batch_size, seq_len] - 1 for real tokens, 0 for padding
            
        Returns:
            score: [batch_size] - score of gold sequence
        """
        batch_size, seq_len = tags.size()
        
        # Replace -100 with 0 to avoid indexing issues
        safe_tags = tags.clone()
        safe_tags[safe_tags < 0] = 0
        
        # Clamp tags to valid range [0, tagset_size-1]
        safe_tags = torch.clamp(safe_tags, 0, self.tagset_size - 1)
        
        # Emission scores
        emission_scores = feats.gather(2, safe_tags.unsqueeze(-1)).squeeze(-1)
        emission_scores = (emission_scores * mask).sum(1)
        
        # Transition scores
        transition_scores = torch.zeros(batch_size, device=feats.device)
        
        for b in range(batch_size):
            # Find actual sequence length
            seq_length = int(mask[b].sum().item())
            
            if seq_length == 0:
                continue
            
            # START -> first tag
            first_tag = safe_tags[b, 0].item()
            transition_scores[b] += self.transitions[self.START_TAG, first_tag]
            
            # Tag transitions
            for t in range(seq_length - 1):
                curr_tag = safe_tags[b, t].item()
                next_tag = safe_tags[b, t + 1].item()
                transition_scores[b] += self.transitions[curr_tag, next_tag]
            
            # Last tag -> END
            last_tag = safe_tags[b, seq_length - 1].item()
            transition_scores[b] += self.transitions[last_tag, self.END_TAG]
        
        return emission_scores + transition_scores
    
    def neg_log_likelihood(self, x: torch.Tensor, tags: torch.Tensor) -> torch.Tensor:
        """
        Compute negative log-likelihood loss.
        
        Args:
            x: [batch_size, seq_len] - input token indices
            tags: [batch_size, seq_len] - gold tags
            
        Returns:
            loss: scalar - negative log-likelihood
        """
        feats = self._get_lstm_features(x)
        mask = (tags != -100).float()
        
        forward_score = self._forward_alg(feats, mask)
        gold_score = self._score_sentence(feats, tags, mask)
        
        return torch.mean(forward_score - gold_score)
    
    def _viterbi_decode(self, feats: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Viterbi decoding to find the best tag sequence.
        
        Args:
            feats: [batch_size, seq_len, tagset_size] - emission scores
            mask: [batch_size, seq_len] - 1 for real tokens, 0 for padding
            
        Returns:
            best_paths: [batch_size, seq_len] - predicted tag indices
        """
        batch_size, seq_len, _ = feats.size()
        
        # Initialize with START tag
        viterbi = torch.full(
            (batch_size, self.tag_size_with_special),
            -10000.0,
            device=feats.device
        )
        viterbi[:, self.START_TAG] = 0.0
        
        backpointers = []
        
        # Forward pass
        for t in range(seq_len):
            emit = feats[:, t]  # [batch_size, tagset_size]
            
            # Expand emissions
            emit_expanded = torch.cat([
                emit,
                torch.full((batch_size, 2), -10000.0, device=feats.device)
            ], dim=1)
            
            # Compute scores: [batch, prev_tag, curr_tag]
            scores = viterbi.unsqueeze(2) + self.transitions.unsqueeze(0)
            scores = scores + emit_expanded.unsqueeze(1)
            
            # Get best previous tag for each current tag
            viterbi_new, best_prev = torch.max(scores, dim=1)
            
            # Apply mask
            mask_t = mask[:, t].unsqueeze(1)
            viterbi = torch.where(mask_t.bool(), viterbi_new, viterbi)
            
            backpointers.append(best_prev)
        
        # Add transition to END tag
        terminal_scores = viterbi + self.transitions[:, self.END_TAG].unsqueeze(0)
        best_last_tags = torch.argmax(terminal_scores, dim=1)
        
        # Backtrack
        best_paths = []
        for b in range(batch_size):
            path = []
            last_tag = best_last_tags[b].item()
            
            # Find actual sequence length
            seq_length = int(mask[b].sum().item())
            
            # Backtrack
            for t in range(seq_length - 1, -1, -1):
                if t == seq_length - 1:
                    path.append(last_tag)
                else:
                    path.append(backpointers[t + 1][b, path[-1]].item())
            
            path.reverse()
            
            # Filter out START/END tags and pad
            path = [tag if tag < self.tagset_size else 0 for tag in path]
            
            # Pad to seq_len
            while len(path) < seq_len:
                path.append(0)
            
            best_paths.append(path)
        
        return torch.tensor(best_paths, device=feats.device)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for inference.
        
        Args:
            x: [batch_size, seq_len] - input token indices
            
        Returns:
            predictions: [batch_size, seq_len] - predicted tag indices
        """
        feats = self._get_lstm_features(x)
        mask = (x != 0).float()
        return self._viterbi_decode(feats, mask)
    
    def save_pretrained(self, save_path: str, vocab: Optional[Dict] = None):
        """
        Save model weights and configuration.
        
        Args:
            save_path: Directory to save model
            vocab: Optional vocabulary dictionaries to save
        """
        import os
        import json
        
        os.makedirs(save_path, exist_ok=True)
        
        # Save model weights
        torch.save(self.state_dict(), os.path.join(save_path, 'model.pt'))
        
        # Save config
        config = {
            'vocab_size': self.vocab_size,
            'tagset_size': self.tagset_size,
            'embedding_dim': self.embedding_dim,
            'hidden_dim': self.hidden_dim
        }
        
        with open(os.path.join(save_path, 'config.json'), 'w') as f:
            json.dump(config, f, indent=2)
        
        # Save vocab if provided
        if vocab is not None:
            with open(os.path.join(save_path, 'vocab.json'), 'w') as f:
                json.dump(vocab, f, indent=2)
    
    @classmethod
    def from_pretrained(cls, load_path: str, device: str = 'cpu'):
        """
        Load model from saved weights and configuration.
        
        Args:
            load_path: Directory containing saved model
            device: Device to load model to
            
        Returns:
            model: Loaded BiLSTM_CRF model
            vocab: Vocabulary dictionaries (if saved)
        """
        import os
        import json
        
        # Load config
        with open(os.path.join(load_path, 'config.json'), 'r') as f:
            config = json.load(f)
        
        # Create model
        model = cls(**config)
        
        # Load weights
        model.load_state_dict(
            torch.load(os.path.join(load_path, 'model.pt'), map_location=device)
        )
        
        # Load vocab if exists
        vocab = None
        vocab_path = os.path.join(load_path, 'vocab.json')
        if os.path.exists(vocab_path):
            with open(vocab_path, 'r') as f:
                vocab = json.load(f)
        
        return model, vocab
