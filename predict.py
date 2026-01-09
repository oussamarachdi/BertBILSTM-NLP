import torch
from src.dataset import Vocabulary, TagMap
from models.bilstm_crf import BiLSTM_CRF

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------- LOAD MODEL ----------
checkpoint = torch.load("D:\\resume-ner\\outputs\\models\\bilstm_crf_resume_ner.pt", map_location=DEVICE)


vocab = Vocabulary()
vocab.token2id = checkpoint["vocab"]

tagmap = TagMap()
tagmap.tag2id = checkpoint["tags"]
tagmap.id2tag = {v:k for k,v in tagmap.tag2id.items()}

emb = checkpoint["embedding_dim"]
hid = checkpoint["hidden_dim"]

model = BiLSTM_CRF(
    vocab_size=len(vocab.token2id),
    tagset_size=len(tagmap.tag2id),
    embedding_dim=emb,
    hidden_dim=hid
).to(DEVICE)


model.load_state_dict(checkpoint["model_state"])
model.eval()

# ---------- INFERENCE FUNCTION ----------
def predict_entities(text):
    tokens = text.split()
    ids = [vocab.token2id.get(t.lower(), vocab.token2id["<UNK>"]) for t in tokens]
    tensor = torch.tensor([ids], dtype=torch.long).to(DEVICE)

    with torch.no_grad():
        preds = model(tensor)[0]

        tags = [tagmap.id2tag[p.item()] for p in preds]

    return list(zip(tokens, tags))


# ---------- TEST ----------
if __name__ == "__main__":
    text = "I worked at Microsoft for 3 years and I know Python and Machine Learning"
    out = predict_entities(text)

    for t, tag in out:
        print(t, tag)
