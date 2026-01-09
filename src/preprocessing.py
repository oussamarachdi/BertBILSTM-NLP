from collections import Counter
import os

def load_conll(file_path):
    """
    Reads a CoNLL formatted file.
    Returns a list of sentences, where each sentence is a list of (word, label) tuples.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    sentences = []
    current_sentence = []

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                if current_sentence:
                    sentences.append(current_sentence)
                    current_sentence = []
                continue
            
            parts = line.split()
            if len(parts) >= 2:
                word = parts[0]
                label = parts[-1]
                current_sentence.append((word, label))
    
    # Append last sentence if file doesn't end with newline
    if current_sentence:
        sentences.append(current_sentence)
        
    return sentences

def build_vocab(sentences, min_freq=1, pad_token="<PAD>", unk_token="<UNK>"):
    """
    Builds vocabulary from sentences.
    Returns:
        word2idx: dict mapping word -> index
        tag2idx: dict mapping tag -> index
    """
    word_counts = Counter()
    tags = set()
    
    for sentence in sentences:
        for word, tag in sentence:
            word_counts[word] += 1
            tags.add(tag)
            
    # Word Vocab
    word2idx = {pad_token: 0, unk_token: 1}
    idx = 2
    for word, count in word_counts.items():
        if count >= min_freq:
            word2idx[word] = idx
            idx += 1
            
    # Tag Vocab
    # Ensure O is 0 if possible, or handle padding for tags carefully.
    # Usually we want a PAD tag too for labels in batching.
    tag2idx = {pad_token: 0}
    idx = 1
    for tag in sorted(tags):
        # Avoid overwriting PAD if it exists in data (unlikely for NER labels)
        if tag not in tag2idx:
            tag2idx[tag] = idx
            idx += 1
            
    return word2idx, tag2idx

def preprocess_data(sentences, word2idx, tag2idx, max_len=None, unk_idx=1, pad_idx=0, pad_tag_idx=0):
    """
    Converts sentences (words, tags) to indices.
    Returns: 
        X: list of list of word indices
        Y: list of list of tag indices
    """
    X = []
    Y = []
    
    for sentence in sentences:
        x_seq = []
        y_seq = []
        
        for word, tag in sentence:
            x_seq.append(word2idx.get(word, unk_idx))
            y_seq.append(tag2idx.get(tag, pad_tag_idx)) # Fallback shouldn't happen for valid tags
            
        if max_len:
            if len(x_seq) > max_len:
                x_seq = x_seq[:max_len]
                y_seq = y_seq[:max_len]
            # Padding is usually handled by collate_fn or here. 
            # We'll return raw lists and pad in dataset/collate.
            
        X.append(x_seq)
        Y.append(y_seq)
        
    return X, Y
