from torch.utils.data import Dataset
import torch

class NERDataset(Dataset):
    def __init__(self, docs, vocab, tagmap, max_len=128):
        self.docs = docs
        self.vocab = vocab
        self.tagmap = tagmap
        self.max_len = max_len

    def __len__(self):
        return len(self.docs)

    def pad(self, seq, pad_id):
        if len(seq) >= self.max_len:
            return seq[:self.max_len]
        return seq + [pad_id] * (self.max_len - len(seq))

    def __getitem__(self, idx):
        doc = self.docs[idx]

        tokens = [t for t, _ in doc]
        tags = [l for _, l in doc]

        ids = self.vocab.encode(tokens)
        tag_ids = [self.tagmap.tag2id[t] for t in tags]

        ids = self.pad(ids, pad_id=0)
        tag_ids = self.pad(tag_ids, pad_id=-100)

        return torch.tensor(ids), torch.tensor(tag_ids)
