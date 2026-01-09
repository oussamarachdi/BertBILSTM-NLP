import os

class Config:
    def __init__(self):
        # Paths
        self.BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.DATA_DIR = os.path.join(self.BASE_DIR, 'data')
        self.TRAIN_DATA = os.path.join(self.DATA_DIR, 'splits', 'train.conll')
        self.TEST_DATA = os.path.join(self.DATA_DIR, 'splits', 'test.conll')
        self.DEV_DATA = os.path.join(self.DATA_DIR, 'splits', 'val.conll')
        
        self.MODEL_DIR = os.path.join(self.BASE_DIR, 'outputs')
        os.makedirs(self.MODEL_DIR, exist_ok=True)

        # Model Hyperparameters
        self.EMBEDDING_DIM = 100
        self.HIDDEN_DIM = 256
        self.DROPOUT = 0.3
        self.NUM_LAYERS = 1
        
        # Training Hyperparameters
        self.BATCH_SIZE = 32
        self.EPOCHS = 10
        self.LEARNING_RATE = 0.001
        self.MAX_LEN = 128
        
        # Special Tokens
        self.PAD_TOKEN = "<PAD>"
        self.UNK_TOKEN = "<UNK>"
        self.PAD_IDX = 0
        self.UNK_IDX = 1
        
        # BERT Specific
        self.BERT_MODEL_NAME = "bert-base-uncased"
