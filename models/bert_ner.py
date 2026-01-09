import torch
import torch.nn as nn
from transformers import BertModel, BertConfig

class BertNER(nn.Module):
    def __init__(self, num_labels, model_name="bert-base-uncased", dropout=0.3):
        super(BertNER, self).__init__()
        
        self.num_labels = num_labels
        self.bert = BertModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)
        
    def forward(self, input_ids, attention_mask=None, labels=None):
        """
        Args:
            input_ids: [batch_size, seq_len]
            attention_mask: [batch_size, seq_len]
            labels: [batch_size, seq_len] (optional, for training)
        
        Returns:
            If labels provided: loss, logits
            Else: logits
        """
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        sequence_output = outputs.last_hidden_state  # [batch_size, seq_len, hidden_size]
        sequence_output = self.dropout(sequence_output)
        logits = self.classifier(sequence_output)  # [batch_size, seq_len, num_labels]
        
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            # Flatten for loss calculation
            loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
            return loss, logits
        
        return logits
    
    def predict(self, input_ids, attention_mask=None):
        """
        Predict labels for input sequences.
        Returns: [batch_size, seq_len] with predicted label indices
        """
        logits = self.forward(input_ids, attention_mask)
        predictions = torch.argmax(logits, dim=-1)
        return predictions
