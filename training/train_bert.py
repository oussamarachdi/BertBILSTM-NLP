import os
import torch
from datasets import load_dataset, ClassLabel
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    TrainingArguments,
    Trainer
)

MODEL_NAME = "bert-base-cased"

label_list = ["O", "B-EXPERIENCE", "I-EXPERIENCE",
              "B-EDUCATION", "I-EDUCATION",
              "B-SKILL", "I-SKILL"]

label2id = {l: i for i, l in enumerate(label_list)}
id2label = {i: l for l, i in label2id.items()}

print(label2id)

from datasets import DatasetDict, Dataset

def read_conll(path):
    tokens = []
    tags = []
    all_tokens = []
    all_tags = []

    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()

            # sentence boundary
            if not line:
                if tokens:
                    all_tokens.append(tokens)
                    all_tags.append(tags)
                    tokens, tags = [], []
                continue

            parts = line.split()

            # if malformed line → skip safely
            if len(parts) < 2:
                continue

            token = parts[0]
            tag = parts[-1]      # last column = tag (safe)
            tokens.append(token)
            tags.append(tag)

    if tokens:
        all_tokens.append(tokens)
        all_tags.append(tags)

    return {"tokens": all_tokens, "ner_tags": all_tags}



dataset = DatasetDict({
    "train": Dataset.from_dict(read_conll("data/splits/train.conll")),
    "validation": Dataset.from_dict(read_conll("data/splits/val.conll")),
    "test": Dataset.from_dict(read_conll("data/splits/test.conll")),
})

print(dataset)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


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
    MODEL_NAME,
    num_labels=len(label_list),
    id2label=id2label,
    label2id=label2id
)

data_collator = DataCollatorForTokenClassification(tokenizer)

args = TrainingArguments(
    output_dir="outputs/bert",
    do_train=True,
    do_eval=True,
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=4,
    weight_decay=0.01,
    logging_steps=50,
    save_strategy="epoch" if hasattr(TrainingArguments, "save_strategy") else None,
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],
    data_collator=data_collator,
    tokenizer=tokenizer
)

trainer.train()

trainer.save_model("outputs/bert/best_model")
tokenizer.save_pretrained("outputs/bert/best_model")
