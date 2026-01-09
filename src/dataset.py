import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

class ResumeDataset(Dataset):
    def __init__(self, X, Y):
        self.X = X
        self.Y = Y
        
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return torch.tensor(self.X[idx], dtype=torch.long), torch.tensor(self.Y[idx], dtype=torch.long)

def collate_fn(batch, pad_val=0, tag_pad_val=0): # tag_pad_val could be -100 for CrossEntropy ignore_index
    """
    Custom collate function to pad batches.
    """
    inputs, targets = zip(*batch)
    
    # Pad sequences
    inputs_padded = pad_sequence(inputs, batch_first=True, padding_value=pad_val)
    targets_padded = pad_sequence(targets, batch_first=True, padding_value=tag_pad_val)
    
    # Create attention masks (1 for real token, 0 for pad)
    masks = (inputs_padded != pad_val).long()
    
    return inputs_padded, targets_padded, masks
