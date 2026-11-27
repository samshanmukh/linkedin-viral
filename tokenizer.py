#Built by Pulse - Try it out at https://residualml.com

import re
import json
import torch
from collections import defaultdict

class Tokenizer:
    def __init__(self, vocab_size=10000):
        self.vocab_size = vocab_size
        self.word2idx = {}
        self.idx2word = {}
        self.merges = {} # (p1, p2) -> new_idx
        self.pad_token = "<PAD>"
        self.unk_token = "<UNK>"
        self.pad_id = 0
        self.unk_id = 1
        
        # Initialize special tokens
        self.word2idx[self.pad_token] = self.pad_id
        self.word2idx[self.unk_token] = self.unk_id
        self.idx2word[self.pad_id] = self.pad_token
        self.idx2word[self.unk_id] = self.unk_token

    def tokenize(self, text):
        if not isinstance(text, str):
            text = str(text)
        # Initial split into words / characters or basic subwords
        # For BPE starting point, split into words, then characters with '</w>' suffix
        words = re.findall(r'\b\w+\b|[^\w\s]', text.lower())
        return words

    def get_stats(self, vocab):
        pairs = defaultdict(int)
        for word, freq in vocab.items():
            symbols = word.split()
            for i in range(len(symbols)-1):
                pairs[symbols[i], symbols[i+1]] += freq
        return pairs

    def merge_vocab(self, pair, v_in):
        v_out = {}
        bigram = re.escape(' '.join(pair))
        p = re.compile(r'(?<!\S)' + bigram + r'(?!\S)')
        for word, freq in v_in.items():
            w_out = p.sub(''.join(pair), word)
            v_out[w_out] = freq
        return v_out

    def build_vocab(self, texts):
        # Count word frequencies
        word_counts = defaultdict(int)
        for text in texts:
            words = self.tokenize(text)
            for word in words:
                # represent word as characters separated by spaces, with '</w>' at the end
                chars = ' '.join(list(word)) + ' </w>'
                word_counts[chars] += 1

        # Base character vocabulary
        vocab = word_counts
        current_id = 2
        
        # Add all unique base characters first
        base_chars = set()
        for word in vocab.keys():
            for char in word.split():
                if char != '</w>':
                    base_chars.add(char)
        base_chars.add('</w>')

        for char in sorted(base_chars):
            if char not in self.word2idx and current_id < self.vocab_size:
                self.word2idx[char] = current_id
                self.idx2word[current_id] = char
                current_id += 1

        # Iterative BPE merges
        num_merges = self.vocab_size - current_id
        for i in range(num_merges):
            pairs = self.get_stats(vocab)
            if not pairs:
                break
            best = max(pairs, key=pairs.get)
            vocab = self.merge_vocab(best, vocab)
            
            new_token = ''.join(best)
            self.merges[best] = new_token
            if new_token not in self.word2idx and current_id < self.vocab_size:
                self.word2idx[new_token] = current_id
                self.idx2word[current_id] = new_token
                current_id += 1
            if current_id >= self.vocab_size:
                break

    def _bpe_encode(self, word):
        chars = ' '.join(list(word)) + ' </w>'
        word_tuple = tuple(chars.split())
        while len(word_tuple) > 1:
            pairs = [(word_tuple[i], word_tuple[i+1]) for i in range(len(word_tuple)-1)]
            # find the best pair based on our learned merges or lowest rank
            # Here we check if any pair is in our merges
            min_pair = None
            for p in pairs:
                if p in self.merges:
                    min_pair = p
                    break
            if min_pair is None:
                break
            
            # perform merge
            new_item = ''.join(min_pair)
            i = 0
            new_word_tuple = []
            while i < len(word_tuple):
                if i < len(word_tuple) - 1 and (word_tuple[i], word_tuple[i+1]) == min_pair:
                    new_word_tuple.append(new_item)
                    i += 2
                else:
                    new_word_tuple.append(word_tuple[i])
                    i += 1
            word_tuple = tuple(new_word_tuple)
        return list(word_tuple)

    def encode(self, text, max_len=None):
        words = self.tokenize(text)
        ids = []
        for word in words:
            subwords = self._bpe_encode(word)
            for sw in subwords:
                idx = self.word2idx.get(sw, self.unk_id)
                ids.append(idx)
        
        if max_len is not None:
            if len(ids) < max_len:
                ids = ids + [self.pad_id] * (max_len - len(ids))
            else:
                ids = ids[:max_len]
        return ids

    def decode(self, ids):
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        tokens = []
        for i in ids:
            if i == self.pad_id:
                continue
            token = self.idx2word.get(i, self.unk_token)
            tokens.append(token)
        text = "".join(tokens).replace("</w>", " ").strip()
        return text

    def save(self, filepath):
        data = {
            "vocab_size": self.vocab_size,
            "word2idx": self.word2idx,
            "idx2word": {str(k): v for k, v in self.idx2word.items()},
            "merges": [[list(k), v] for k, v in self.merges.items()]
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load(self, filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.vocab_size = data["vocab_size"]
        self.word2idx = data["word2idx"]
        self.idx2word = {int(k): v for k, v in data["idx2word"].items()}
        self.merges = {tuple(k): v for k, v in data.get("merges", [])}
