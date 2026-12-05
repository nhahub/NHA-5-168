"""
BPE tokenizer built from scratch for the from-scratch Transformer (DEC-15, FR-6A).
Trained on the TRAIN split only, so validation and test stay unseen.

How it works:
    1. Pre-tokenize: lowercase, then split the text into pieces (words, numbers, punctuation,
       masking tokens). A piece that comes after a space starts with the marker "▁", so
       decode() can put the spaces back.
    2. Start from single characters: "▁hello" -> ["▁", "h", "e", "l", "l", "o"].
    3. Train: count every pair of neighbouring symbols (weighted by how often the piece occurs),
       merge the most frequent pair into one new symbol, and repeat until the vocabulary is full.
       Counts are updated only for the pieces that contain the merged pair (incremental), so
       training takes seconds instead of recounting everything after every merge.
    4. Encode: apply the learned merges to each piece, in the order they were learned.

Special tokens ([PAD] [UNK] [CLS] [SEP]) and masking tokens (<tel_num> ...) are never split.

Run from the project root (trains on data/processed/train.parquet and saves the tokenizer):
    python src/bpe_tokenizer.py
"""

import argparse
import json
import logging
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import preprocess                          # noqa: E402

logger = logging.getLogger("bpe_tokenizer")

SPACE_MARKER = "▁"                          # U+2581, marks "a space came before this piece"
PIECE_PATTERN = re.compile(r"<[a-z_]+>|\w+|[^\w\s]")


# ====================================================================== 1. pre-tokenization
def split_into_pieces(text, masking_tokens, lowercase=True):
    """
    Text -> list of pieces. A piece preceded by a space gets SPACE_MARKER in front.
    "Call <tel_num> now." -> ["call", "▁<tel_num>", "▁now", "."]
    """
    if lowercase:
        text = text.lower()
    pieces = []
    for match in PIECE_PATTERN.finditer(text):
        piece = match.group(0)
        if piece.startswith("<") and piece not in masking_tokens and len(piece) > 1:
            # looks like <...> but is not a masking token: split it like normal text
            inner_pieces = []
            for inner in PIECE_PATTERN.finditer(piece[1:-1]):
                inner_pieces.append(inner.group(0))
            parts = ["<"] + inner_pieces + [">"]
        else:
            parts = [piece]

        start = match.start()
        space_before = start > 0 and text[start - 1] == " "
        for position in range(len(parts)):
            part = parts[position]
            if position == 0 and space_before:
                part = SPACE_MARKER + part
            pieces.append(part)
    return pieces


def is_mask_piece(piece, masking_tokens):
    """True for '<tel_num>' and '▁<tel_num>'."""
    if piece.startswith(SPACE_MARKER):
        piece = piece[len(SPACE_MARKER):]
    return piece in masking_tokens


# ====================================================================== 2. training
def count_pieces(texts, masking_tokens, lowercase):
    """How many times each piece occurs in all texts (masking tokens are not counted: never split)."""
    piece_counts = {}
    for text in texts:
        for piece in split_into_pieces(text, masking_tokens, lowercase):
            if is_mask_piece(piece, masking_tokens):
                continue
            if piece in piece_counts:
                piece_counts[piece] = piece_counts[piece] + 1
            else:
                piece_counts[piece] = 1
    return piece_counts


def adjacent_pairs(symbols):
    """['a','b','c'] -> [('a','b'), ('b','c')]"""
    pairs = []
    for position in range(len(symbols) - 1):
        pairs.append((symbols[position], symbols[position + 1]))
    return pairs


def merge_symbols(symbols, pair, merged):
    """Replace every non-overlapping occurrence of pair in symbols by merged, left to right."""
    result = []
    position = 0
    while position < len(symbols):
        if position < len(symbols) - 1 and symbols[position] == pair[0] and symbols[position + 1] == pair[1]:
            result.append(merged)
            position = position + 2
        else:
            result.append(symbols[position])
            position = position + 1
    return result


def best_pair(pair_counts):
    """Most frequent pair; ties broken by the pair itself, so training is deterministic."""
    chosen = None
    chosen_count = 0
    for pair, count in pair_counts.items():
        if count > chosen_count or (count == chosen_count and chosen is not None and pair < chosen):
            chosen = pair
            chosen_count = count
    return chosen, chosen_count


def learn_merges(piece_counts, number_of_merges, min_pair_frequency):
    """
    The BPE training loop, incremental:
        pair_counts[pair] = weighted count of pair over all pieces
        pair_where[pair]  = set of piece indices that contain pair
    After a merge only the pieces in pair_where[best] are re-counted.
    Returns (merges, base_symbols).
    """
    words = []
    frequencies = []
    base_symbols = set()
    for piece in sorted(piece_counts):
        symbols = list(piece)
        words.append(symbols)
        frequencies.append(piece_counts[piece])
        for symbol in symbols:
            base_symbols.add(symbol)

    pair_counts = {}
    pair_where = {}
    for index in range(len(words)):
        for pair in adjacent_pairs(words[index]):
            pair_counts[pair] = pair_counts.get(pair, 0) + frequencies[index]
            if pair not in pair_where:
                pair_where[pair] = set()
            pair_where[pair].add(index)

    merges = []
    while len(merges) < number_of_merges:
        pair, count = best_pair(pair_counts)
        if pair is None or count < min_pair_frequency:
            break
        merged = pair[0] + pair[1]
        merges.append(pair)

        for index in sorted(pair_where[pair]):
            old_symbols = words[index]
            frequency = frequencies[index]

            # take the old pairs of this piece out of the counts
            for old_pair in adjacent_pairs(old_symbols):
                pair_counts[old_pair] = pair_counts[old_pair] - frequency
                if pair_counts[old_pair] == 0:
                    del pair_counts[old_pair]
            for old_pair in set(adjacent_pairs(old_symbols)):
                if old_pair in pair_where:
                    pair_where[old_pair].discard(index)

            # merge, then put the new pairs of this piece in
            new_symbols = merge_symbols(old_symbols, pair, merged)
            words[index] = new_symbols
            for new_pair in adjacent_pairs(new_symbols):
                pair_counts[new_pair] = pair_counts.get(new_pair, 0) + frequency
                if new_pair not in pair_where:
                    pair_where[new_pair] = set()
                pair_where[new_pair].add(index)

        pair_where.pop(pair, None)
        pair_counts.pop(pair, None)

    return merges, sorted(base_symbols)


# ====================================================================== 3. the tokenizer
class BPETokenizer:
    """Holds the vocabulary and merges; encodes text to ids and decodes ids back to text."""

    def __init__(self, vocab, merges, special_tokens, masking_tokens, lowercase=True):
        self.vocab = list(vocab)                                   # id -> token
        self.token_to_id = {}
        for token_id in range(len(self.vocab)):
            self.token_to_id[self.vocab[token_id]] = token_id
        self.merges = [tuple(pair) for pair in merges]
        self.merge_rank = {}
        for rank in range(len(self.merges)):
            self.merge_rank[self.merges[rank]] = rank
        self.special_tokens = list(special_tokens)
        self.masking_tokens = list(masking_tokens)
        self.lowercase = lowercase
        self.pad_id = self.token_to_id[special_tokens[0]]
        self.unk_id = self.token_to_id[special_tokens[1]]
        self._piece_cache = {}

    # ---------------------------------------------------------- training
    @classmethod
    def train(cls, texts, vocab_size, special_tokens, masking_tokens, min_pair_frequency=2, lowercase=True):
        """Learn merges from texts until the vocabulary has vocab_size tokens (or no pair is frequent enough)."""
        piece_counts = count_pieces(texts, masking_tokens, lowercase)
        _, base_symbols = learn_merges(piece_counts, 0, min_pair_frequency)

        vocab = list(special_tokens)
        for mask in masking_tokens:
            vocab.append(mask)
            vocab.append(SPACE_MARKER + mask)
        for symbol in base_symbols:
            if symbol not in vocab:
                vocab.append(symbol)

        number_of_merges = max(0, vocab_size - len(vocab))
        merges, _ = learn_merges(piece_counts, number_of_merges, min_pair_frequency)
        for pair in merges:
            vocab.append(pair[0] + pair[1])
        return cls(vocab, merges, special_tokens, masking_tokens, lowercase)

    # ---------------------------------------------------------- encode / decode
    def encode_piece(self, piece):
        """One piece -> list of tokens, applying merges in the order they were learned."""
        if piece in self._piece_cache:
            return self._piece_cache[piece]
        if is_mask_piece(piece, self.masking_tokens):
            tokens = [piece]
        else:
            symbols = list(piece)
            while len(symbols) > 1:
                lowest_rank = None
                lowest_pair = None
                for pair in adjacent_pairs(symbols):
                    rank = self.merge_rank.get(pair)
                    if rank is not None and (lowest_rank is None or rank < lowest_rank):
                        lowest_rank = rank
                        lowest_pair = pair
                if lowest_pair is None:
                    break
                symbols = merge_symbols(symbols, lowest_pair, lowest_pair[0] + lowest_pair[1])
            tokens = symbols
        self._piece_cache[piece] = tokens
        return tokens

    def tokenize(self, text):
        """Text -> list of token strings."""
        tokens = []
        for piece in split_into_pieces(text, self.masking_tokens, self.lowercase):
            for token in self.encode_piece(piece):
                tokens.append(token)
        return tokens

    def encode(self, text):
        """Text -> list of ids. A character never seen in training becomes [UNK]."""
        ids = []
        for token in self.tokenize(text):
            ids.append(self.token_to_id.get(token, self.unk_id))
        return ids

    def decode(self, ids):
        """Ids -> text (padding is skipped)."""
        parts = []
        for token_id in ids:
            if token_id == self.pad_id:
                continue
            parts.append(self.vocab[token_id])
        return "".join(parts).replace(SPACE_MARKER, " ")

    # ---------------------------------------------------------- save / load
    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "lowercase": self.lowercase,
            "special_tokens": self.special_tokens,
            "masking_tokens": self.masking_tokens,
            "vocab": self.vocab,
            "merges": [list(pair) for pair in self.merges],
        }
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["vocab"], data["merges"], data["special_tokens"], data["masking_tokens"], data["lowercase"])


# ====================================================================== 4. report (how good is the tokenizer?)
def tokenizer_report(tokenizer, texts, max_length):
    """Lengths in tokens, share of texts longer than max_length, and [UNK] rate."""
    lengths = []
    unknown = 0
    total = 0
    for text in texts:
        ids = tokenizer.encode(text)
        lengths.append(len(ids))
        for token_id in ids:
            total = total + 1
            if token_id == tokenizer.unk_id:
                unknown = unknown + 1
    lengths.sort()
    longer = 0
    for length in lengths:
        if length > max_length:
            longer = longer + 1
    return {
        "texts": len(lengths),
        "mean_tokens": round(sum(lengths) / len(lengths), 1),
        "p95_tokens": lengths[int(0.95 * (len(lengths) - 1))],
        "max_tokens": lengths[-1],
        "share_longer_than_max_length": round(longer / len(lengths), 4),
        "unk_rate": round(unknown / total, 6),
    }


# ====================================================================== main
def main():
    parser = argparse.ArgumentParser(description="Train the BPE tokenizer on the train split.")
    parser.add_argument("--config", default=None)
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    import pandas as pd
    import time

    project_root = preprocess.find_project_root()
    config = preprocess.load_config(arguments.config or project_root / "config.yaml")
    settings = config["scratch_transformer"]
    token_settings = settings["tokenizer"]
    data_config = config["data"]
    processed = project_root / data_config["processed_dir"]

    train_texts = list(pd.read_parquet(processed / data_config["output"]["files"]["train"])["text"])
    validation_texts = list(pd.read_parquet(processed / data_config["output"]["files"]["validation"])["text"])

    started = time.time()
    tokenizer = BPETokenizer.train(train_texts, token_settings["vocab_size"], token_settings["special_tokens"],
                                   token_settings["masking_tokens"], token_settings["min_pair_frequency"],
                                   token_settings["lowercase"])
    logger.info("trained on %d train texts in %.1f s: vocab %d, merges %d",
                len(train_texts), time.time() - started, len(tokenizer.vocab), len(tokenizer.merges))

    output_path = project_root / settings["models_dir"] / token_settings["file"]
    tokenizer.save(output_path)
    logger.info("saved %s", output_path)

    max_length = settings["model"]["max_length"]
    for name, texts in [("train", train_texts), ("validation", validation_texts)]:
        logger.info("%-10s %s", name, tokenizer_report(tokenizer, texts, max_length))

    example = validation_texts[0][:120]
    logger.info("example: %s", example)
    logger.info("tokens : %s", tokenizer.tokenize(example))


if __name__ == "__main__":
    main()
