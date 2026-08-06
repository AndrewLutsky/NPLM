"""
Datasets that I need...
"""

from collections import Counter
from nltk.corpus import brown
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


class NltkOHEDataset(Dataset):
    """
    Superclass for Nltk dataset corpuses.

    :param corpus: NLTK corpus.
    :param seq_len: Sequence length of items.
    :param words: Sorted set of words from corpus.
    :param word_to_idx: Mapping of words to integer index.
    :param num_seqs: Number of complete, non-overlapping sequences
        available in the corpus.
    """

    def __init__(self, corpus, seq_len, min_freq=3):
        self.corpus = corpus.words()
        self.seq_len = seq_len
        self._unk_token = "UNK"

        counts = Counter(self.corpus)
        frequent_words = sorted(word for word, c in counts.items() if c > min_freq)

        self.words = frequent_words + [self._unk_token]
        self.word_to_idx = {word: idx for idx, word in enumerate(self.words)}
        self.num_seqs = len(self.corpus) - seq_len + 1

    def __len__(self):
        return self.num_seqs

    def __getitem__(self, idx):
        start = idx
        end = start + self.seq_len
        indices = torch.tensor(
            [
                self.word_to_idx.get(word, self.word_to_idx["UNK"])
                for word in self.corpus[start:end]
            ],
            dtype=torch.long,
        )
        return F.one_hot(  # pylint: disable=not-callable
            indices, num_classes=len(self.words)
        ).float()

    def get_corpus(self):
        """
        Getter for corpus.

        :return: Returns the dataset corpus.
        :rtype: nltk.corpus
        """
        return self.corpus

    def get_words(self):
        """
        Getter for sorted set of words in the corpus.

        :return: Returns the set of the words in the corpus.
        :rtype: set
        """
        return self.words

    def get_word_to_idx(self):
        """
        Getter for the integer index mapping.

        :return: Returns the integer index mapping.
        :rtype: dict
        """
        return self.word_to_idx


class BrownOHEDataset(NltkOHEDataset):
    """
    Brown OHE dataset.

    :param seq_len: Fixed length of each sequence, in words.
    """

    def __init__(self, seq_len):
        super().__init__(brown, seq_len)
