import torch
from transformers import pipeline

MODEL_DIR = "outputs/bert/best_model"

nlp = pipeline(
    "token-classification",
    model=MODEL_DIR,
    tokenizer=MODEL_DIR,
    aggregation_strategy="simple"  # if old transformers remove this line
)

text = """
Class Quiz – Software & AI Intern
Jul 2024 – Sep 2024
Developed Real-Time Exam Surveillance System
Face recognition | Head pose estimation | Cheat suspicion AI
OCR extraction & real-time sheet tracking (OpenCV + Tesseract)
Summarization + content alignment AI module
"""

results = nlp(text)

for r in results:
    print(f"{r['word']}  -->  {r['entity_group']}")
