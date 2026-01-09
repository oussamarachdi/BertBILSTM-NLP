import pytest
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.preprocessing import load_conll, build_vocab, preprocess_data

def test_load_conll():
    """Test loading CoNLL format data."""
    # Create a temporary test file
    test_data = """Hello B-SKILL
World O

Test B-NAME
Data I-NAME
"""
    
    # Write to temp file
    test_file = "test_temp.conll"
    with open(test_file, 'w', encoding='utf-8') as f:
        f.write(test_data)
    
    try:
        sentences = load_conll(test_file)
        
        assert len(sentences) == 2
        assert sentences[0] == [('Hello', 'B-SKILL'), ('World', 'O')]
        assert sentences[1] == [('Test', 'B-NAME'), ('Data', 'I-NAME')]
    finally:
        # Cleanup
        if os.path.exists(test_file):
            os.remove(test_file)

def test_build_vocab():
    """Test vocabulary building."""
    sentences = [
        [('Hello', 'B-SKILL'), ('World', 'O')],
        [('Test', 'B-NAME'), ('Data', 'I-NAME')]
    ]
    
    word2idx, tag2idx = build_vocab(sentences)
    
    # Check special tokens
    assert '<PAD>' in word2idx
    assert '<UNK>' in word2idx
    assert word2idx['<PAD>'] == 0
    assert word2idx['<UNK>'] == 1
    
    # Check words are in vocab
    assert 'Hello' in word2idx
    assert 'World' in word2idx
    assert 'Test' in word2idx
    assert 'Data' in word2idx
    
    # Check tags
    assert '<PAD>' in tag2idx
    assert 'B-SKILL' in tag2idx
    assert 'O' in tag2idx
    assert 'B-NAME' in tag2idx
    assert 'I-NAME' in tag2idx

def test_preprocess_data():
    """Test data preprocessing."""
    sentences = [
        [('Hello', 'B-SKILL'), ('World', 'O')],
        [('Test', 'B-NAME')]
    ]
    
    word2idx = {'<PAD>': 0, '<UNK>': 1, 'Hello': 2, 'World': 3, 'Test': 4}
    tag2idx = {'<PAD>': 0, 'B-SKILL': 1, 'O': 2, 'B-NAME': 3}
    
    X, Y = preprocess_data(sentences, word2idx, tag2idx)
    
    assert len(X) == 2
    assert len(Y) == 2
    
    assert X[0] == [2, 3]  # Hello, World
    assert Y[0] == [1, 2]  # B-SKILL, O
    
    assert X[1] == [4]  # Test
    assert Y[1] == [3]  # B-NAME

def test_preprocess_with_unk():
    """Test preprocessing with unknown words."""
    sentences = [
        [('Unknown', 'O'), ('Word', 'O')]
    ]
    
    word2idx = {'<PAD>': 0, '<UNK>': 1, 'Known': 2}
    tag2idx = {'<PAD>': 0, 'O': 1}
    
    X, Y = preprocess_data(sentences, word2idx, tag2idx, unk_idx=1)
    
    # Unknown words should map to UNK index
    assert X[0] == [1, 1]
    assert Y[0] == [1, 1]
