import os
import torch
from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer, AutoModelForTokenClassification, Trainer
from seqeval.metrics import classification_report
from transformers import DataCollatorForTokenClassification

MODEL_DIR = "D:\\resume-ner\\outputs\\bert\\best_model"
MODEL_NAME = "bert-base-cased"

label_list = ["O", "B-EXPERIENCE", "I-EXPERIENCE",
              "B-EDUCATION", "I-EDUCATION",
              "B-SKILL", "I-SKILL"]

label2id = {l:i for i,l in enumerate(label_list)}
id2label = {i:l for l,i in label2id.items()}

def read_conll(path):
    tokens = []
    tags = []
    all_tokens = []
    all_tags = []

    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()

            if not line:
                if tokens:
                    all_tokens.append(tokens)
                    all_tags.append(tags)
                    tokens = []
                    tags = []
                continue

            parts = line.split()
            if len(parts) < 2:
                continue

            token = parts[0]
            tag = parts[-1]
            tokens.append(token)
            tags.append(tag)

    if tokens:
        all_tokens.append(tokens)
        all_tags.append(tags)

    return {"tokens": all_tokens, "ner_tags": all_tags}


dataset = DatasetDict({
    "test": Dataset.from_dict(read_conll("D:\\resume-ner\\data\\splits\\test.conll"))
})

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

def tokenize_and_align_labels(batch):
    tokenized = tokenizer(
        batch["tokens"],
        truncation=True,
        is_split_into_words=True
    )

    all_labels = []

    for i in range(len(batch["tokens"])):
        word_ids = tokenized.word_ids(batch_index=i)
        labels = []
        for w in word_ids:
            if w is None:
                labels.append(-100)
            else:
                labels.append(label2id[batch["ner_tags"][i][w]])
        all_labels.append(labels)

    tokenized["labels"] = all_labels
    return tokenized


dataset = dataset.map(tokenize_and_align_labels, batched=True)

model = AutoModelForTokenClassification.from_pretrained(
    MODEL_DIR,
    id2label=id2label,
    label2id=label2id
)
data_collator = DataCollatorForTokenClassification(tokenizer)

trainer = Trainer(
    model=model,
    tokenizer=tokenizer,
    data_collator=data_collator
)
predictions, labels, _ = trainer.predict(dataset["test"])

pred_ids = predictions.argmax(-1)

true_tags = []
pred_tags = []

for i, label_row in enumerate(labels):
    true_seq = []
    pred_seq = []

    for j, lab in enumerate(label_row):
        if lab != -100:
            true_seq.append(id2label[int(lab)])
            pred_seq.append(id2label[int(pred_ids[i][j])])

    true_tags.append(true_seq)
    pred_tags.append(pred_seq)

print("\n===== BERT TEST PERFORMANCE =====\n")
print(classification_report(true_tags, pred_tags))
