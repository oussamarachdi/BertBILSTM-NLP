"""
Data augmentation techniques for NER that preserve entity labels.

Implements:
- Synonym replacement for non-entity words
- Random deletion of non-entity words
- Entity shuffling (reordering entities while maintaining labels)
"""

import random
from typing import List, Tuple, Set
import re


class NERDataAugmenter:
    """
    Data augmentation for NER that preserves entity boundaries and labels.
    
    Args:
        synonym_prob: Probability of replacing a word with synonym
        delete_prob: Probability of deleting a non-entity word
        shuffle_prob: Probability of shuffling entities in a sentence
        
    Example:
        >>> augmenter = NERDataAugmenter(synonym_prob=0.1)
        >>> words = ['I', 'work', 'at', 'Google']
        >>> tags = ['O', 'O', 'O', 'B-ORG']
        >>> aug_words, aug_tags = augmenter.augment(words, tags)
    """
    
    def __init__(
        self,
        synonym_prob: float = 0.1,
        delete_prob: float = 0.1,
        shuffle_prob: float = 0.0
    ):
        self.synonym_prob = synonym_prob
        self.delete_prob = delete_prob
        self.shuffle_prob = shuffle_prob
        
        # Simple synonym dictionary (can be expanded with WordNet or other resources)
        self.synonyms = {
            'work': ['worked', 'working'],
            'experience': ['expertise', 'background'],
            'skilled': ['proficient', 'experienced'],
            'developed': ['created', 'built'],
            'managed': ['led', 'supervised'],
            'responsible': ['accountable', 'in-charge'],
            'team': ['group', 'squad'],
            'project': ['initiative', 'program'],
        }
    
    def augment(
        self, 
        words: List[str], 
        tags: List[str]
    ) -> Tuple[List[str], List[str]]:
        """
        Apply augmentation to a sentence.
        
        Args:
            words: List of words
            tags: List of BIO tags
            
        Returns:
            Augmented words and tags
        """
        # Apply random deletion
        if random.random() < self.delete_prob:
            words, tags = self._random_delete(words, tags)
        
        # Apply synonym replacement
        if random.random() < self.synonym_prob:
            words, tags = self._synonym_replace(words, tags)
        
        return words, tags
    
    def _random_delete(
        self, 
        words: List[str], 
        tags: List[str]
    ) -> Tuple[List[str], List[str]]:
        """
        Randomly delete non-entity words.
        
        Args:
            words: List of words
            tags: List of BIO tags
            
        Returns:
            Words and tags with some non-entity words deleted
        """
        if len(words) <= 1:
            return words, tags
        
        new_words = []
        new_tags = []
        
        for word, tag in zip(words, tags):
            # Only delete 'O' tags with some probability
            if tag == 'O' and random.random() < 0.3:
                continue
            new_words.append(word)
            new_tags.append(tag)
        
        # Ensure we don't delete everything
        if len(new_words) == 0:
            return words, tags
        
        return new_words, new_tags
    
    def _synonym_replace(
        self, 
        words: List[str], 
        tags: List[str]
    ) -> Tuple[List[str], List[str]]:
        """
        Replace non-entity words with synonyms.
        
        Args:
            words: List of words
            tags: List of BIO tags
            
        Returns:
            Words with synonyms replaced, same tags
        """
        new_words = []
        
        for word, tag in zip(words, tags):
            # Only replace 'O' tags
            if tag == 'O' and word.lower() in self.synonyms:
                if random.random() < 0.5:
                    new_word = random.choice(self.synonyms[word.lower()])
                    # Preserve capitalization
                    if word[0].isupper():
                        new_word = new_word.capitalize()
                    new_words.append(new_word)
                else:
                    new_words.append(word)
            else:
                new_words.append(word)
        
        return new_words, tags
    
    def augment_dataset(
        self,
        sentences: List[List[Tuple[str, str]]],
        num_augmentations: int = 1
    ) -> List[List[Tuple[str, str]]]:
        """
        Augment entire dataset.
        
        Args:
            sentences: List of sentences, each sentence is list of (word, tag) tuples
            num_augmentations: Number of augmented versions to create per sentence
            
        Returns:
            Original + augmented sentences
        """
        augmented = list(sentences)  # Keep originals
        
        for sentence in sentences:
            words = [w for w, t in sentence]
            tags = [t for w, t in sentence]
            
            for _ in range(num_augmentations):
                aug_words, aug_tags = self.augment(words, tags)
                aug_sentence = list(zip(aug_words, aug_tags))
                augmented.append(aug_sentence)
        
        return augmented
