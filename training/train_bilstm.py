import sys, os
sys.path.append(os.path.abspath("."))


import torch
from torch.utils.data import DataLoader
from src.dataset_loader import NERDataset
from src.dataset import load_conll, Vocabulary, TagMap
from seqeval.metrics import classification_report

from models.bilstm_crf import BiLSTM_CRF
import torch.nn as nn
from tqdm import tqdm

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

train_docs = load_conll("D:\\resume-ner\\data\\splits\\train.conll")
val_docs = load_conll("D:\\resume-ner\\data\\splits\\val.conll")
test_docs = load_conll("D:\\resume-ner\\data\\splits\\test.conll")

vocab = Vocabulary()
vocab.build(train_docs)

tagmap = TagMap()
tagmap.build(train_docs)

train_dataset = NERDataset(train_docs, vocab, tagmap)
val_dataset = NERDataset(val_docs, vocab, tagmap)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32)

print("Vocab size:", len(vocab.token2id))
print("Tags:", tagmap.tag2id)
print("Batches:", len(train_loader))


model = BiLSTM_CRF(
    vocab_size=len(vocab.token2id),
    tagset_size=len(tagmap.tag2id)
).to(DEVICE)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
EPOCHS = 5

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for X, y in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
        X = X.to(DEVICE)
        y = y.to(DEVICE)

        optimizer.zero_grad()
        loss = model.neg_log_likelihood(X, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1} Loss = {total_loss/len(train_loader):.4f}")

model.eval()

def get_predictions(dataloader):
    all_preds = []
    all_tags = []
    
    with torch.no_grad():
        for X, y in dataloader:
            X = X.to(DEVICE)
            y = y.to(DEVICE)

            lengths = (X != 0).sum(dim=1).cpu()

            preds = model(X)

            for p, t, l in zip(preds, y, lengths):
                l = int(l.item())
                all_preds.append([tagmap.id2tag[int(idx)] for idx in p[:l]])
                all_tags.append([tagmap.id2tag[int(idx)] for idx in t[:l]])

    return all_tags, all_preds



true, pred = get_predictions(val_loader)

print("\nClassification Report:\n")
print(classification_report(true, pred))


torch.save({
    "model_state": model.state_dict(),
    "vocab": vocab.token2id,
    "tags": tagmap.tag2id,
    "embedding_dim": 128,
    "hidden_dim": 256
}, "D:\\resume-ner\\outputs\\models\\bilstm_crf_resume_ner.pt")

print("Model Saved!")
