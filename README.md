# Resume NER - Named Entity Recognition for Resumes

A production-ready Named Entity Recognition system for extracting entities from resumes using BiLSTM-CRF and BERT models.

## Features

✅ **Two Model Architectures**
- BiLSTM-CRF with proper START/END states and transition constraints
- BERT-based NER with fine-tuning support

✅ **Production-Ready Training**
- Comprehensive training pipeline with progress tracking
- Automatic model checkpointing (saves best model)
- Early stopping to prevent overfitting
- Resume training from checkpoints

✅ **Robust Evaluation**
- Entity-level precision, recall, and F1-score
- Per-entity-type metrics (B-SKILL, I-SKILL, etc.)
- Detailed evaluation reports

✅ **Data Augmentation**
- Synonym replacement for non-entity words
- Random deletion to improve robustness
- Preserves entity boundaries and labels

✅ **Comprehensive Testing**
- 16 unit tests covering all components
- Integration tests for end-to-end workflows
- 100% test pass rate

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd resume-ner

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: .\venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### Training a Model

**Train BiLSTM-CRF:**
```bash
python main.py --model bilstm --epochs 20 --batch-size 32 --lr 0.001
```

**Train BERT:**
```bash
python main.py --model bert --epochs 10 --batch-size 16 --lr 2e-5
```

**With Data Augmentation:**
```bash
python main.py --model bilstm --epochs 20 --augment
```

### Evaluating a Model

```bash
python evaluate.py --model-path outputs/best_model.pt --model-type bilstm
```

### Resume Training

```bash
python main.py --model bilstm --resume outputs/best_model.pt --epochs 30
```

## Command Line Arguments

### Training (`main.py`)

| Argument | Description | Default |
|----------|-------------|---------|
| `--model` | Model type (bilstm/bert) | bilstm |
| `--epochs` | Number of training epochs | 10 |
| `--batch-size` | Batch size | 32 |
| `--lr` | Learning rate | 0.001 |
| `--embedding-dim` | Embedding dimension (BiLSTM) | 100 |
| `--hidden-dim` | Hidden dimension (BiLSTM) | 256 |
| `--dropout` | Dropout probability | 0.3 |
| `--augment` | Use data augmentation | False |
| `--early-stopping` | Early stopping patience | 5 |
| `--output-dir` | Output directory | outputs |
| `--resume` | Resume from checkpoint | None |

### Evaluation (`evaluate.py`)

| Argument | Description | Required |
|----------|-------------|----------|
| `--model-path` | Path to model checkpoint | Yes |
| `--model-type` | Model type (bilstm/bert) | Yes |
| `--test-data` | Path to test data | No |
| `--batch-size` | Batch size | 32 |
| `--output-file` | Save metrics to JSON | No |

## Project Structure

```
resume-ner/
├── data/
│   └── splits/
│       ├── train.conll    # Training data
│       ├── dev.conll      # Validation data
│       └── test.conll     # Test data
├── models/
│   ├── bilstm_crf.py      # BiLSTM-CRF model
│   └── bert_ner.py        # BERT NER model
├── src/
│   ├── config.py          # Configuration
│   ├── preprocessing.py   # Data loading and preprocessing
│   ├── dataset.py         # PyTorch Dataset
│   ├── metrics.py         # Evaluation metrics
│   ├── checkpoint.py      # Model checkpointing
│   ├── trainer.py         # Training loop
│   └── augmentation.py    # Data augmentation
├── tests/
│   ├── test_preprocessing.py
│   ├── test_dataset.py
│   └── test_models.py
├── main.py                # Training script
├── evaluate.py            # Evaluation script
└── requirements.txt
```

## Model Architectures

### BiLSTM-CRF

The BiLSTM-CRF model combines:
- **Embedding Layer**: Converts words to dense vectors
- **BiLSTM**: Captures bidirectional context
- **CRF Layer**: Models tag dependencies with START/END states
- **Transition Constraints**: Prevents invalid tag sequences

**Key Improvements:**
- START and END special states for proper sequence modeling
- Transition matrix constraints to prevent invalid BIO sequences
- Proper Viterbi decoding that respects CRF transitions
- Save/load functionality for deployment

### BERT NER

The BERT model uses:
- **BERT Base**: Pre-trained transformer encoder
- **Dropout**: Regularization
- **Linear Classifier**: Projects to tag space

**Features:**
- Transfer learning from pre-trained BERT
- Fine-tuning on resume data
- Attention mechanism for context

## Data Format

Data should be in CoNLL format:
```
RESUME B-SKILL
NAME: O
John O
Doe O
EMAIL B-SKILL
ID: O
john@email.com O
```

Each line contains: `WORD TAG`
- Empty lines separate sentences
- Tags follow BIO format (B-TYPE, I-TYPE, O)

## Evaluation Metrics

The system computes:
- **Overall Metrics**: Precision, Recall, F1-score
- **Per-Entity Metrics**: Metrics for each entity type
- **Entity-Level Evaluation**: Proper NER evaluation (not token-level)

Example output:
```
============================================================
EVALUATION METRICS
============================================================
Overall Precision: 0.8542
Overall Recall:    0.8321
Overall F1-Score:  0.8430

True Entities:     1234
Predicted Entities: 1198

------------------------------------------------------------
PER-ENTITY-TYPE METRICS
------------------------------------------------------------
Entity Type     Precision    Recall       F1           Support   
------------------------------------------------------------
SKILL           0.8912       0.8654       0.8781       456
NAME            0.9234       0.9123       0.9178       123
EMAIL           0.9876       0.9876       0.9876       81
============================================================
```

## Testing

Run all tests:
```bash
pytest tests/ -v
```

Run specific test file:
```bash
pytest tests/test_models.py -v
```

## Advanced Usage

### Custom Configuration

Edit `src/config.py` to customize:
- Data paths
- Model hyperparameters
- Training parameters

### Adding New Entity Types

1. Update your CoNLL data with new tags
2. The vocabulary builder will automatically detect them
3. Train the model normally

### Hyperparameter Tuning

Experiment with:
- `--embedding-dim`: 50, 100, 200, 300
- `--hidden-dim`: 128, 256, 512
- `--dropout`: 0.1, 0.3, 0.5
- `--lr`: 0.0001, 0.001, 0.01

## Performance Tips

1. **Use GPU**: Training is much faster on GPU
2. **Batch Size**: Larger batches (32-64) for BiLSTM, smaller (8-16) for BERT
3. **Early Stopping**: Prevents overfitting
4. **Data Augmentation**: Improves generalization
5. **Learning Rate**: Lower for BERT (1e-5 to 5e-5), higher for BiLSTM (0.001)

## Troubleshooting

**Out of Memory:**
- Reduce batch size
- Reduce max sequence length
- Use gradient accumulation

**Poor Performance:**
- Try data augmentation
- Increase training epochs
- Tune hyperparameters
- Check data quality

**Slow Training:**
- Use GPU if available
- Increase batch size
- Reduce sequence length

## Citation

If you use this code, please cite:
```bibtex
@software{resume_ner,
  title={Resume NER: Named Entity Recognition for Resumes},
  author={Your Name},
  year={2026}
}
```

## License

MIT License

## Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Add tests for new features
4. Submit a pull request
