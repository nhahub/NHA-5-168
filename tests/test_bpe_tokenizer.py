"""
Tests for src/bpe_tokenizer.py. Small texts, run in about a second.
Run from the project root:  pytest tests/test_bpe_tokenizer.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import bpe_tokenizer as bpe  # noqa: E402

SPECIALS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]"]
MASKS = ["<tel_num>", "<acc_num>", "<name>", "<email>"]
TEXTS = [
    "My printer is not printing. Please call <tel_num> today.",
    "The printer stopped printing after the update.",
    "Invoice charged twice, please refund. Account <acc_num>.",
    "Please refund the duplicate invoice payment.",
    "Server outage: the server is down since the update.",
]


def train_small(vocab_size=120):
    return bpe.BPETokenizer.train(TEXTS, vocab_size, SPECIALS, MASKS, min_pair_frequency=2)


# ------------------------------------------------------------------ 1. pre-tokenization
def test_pieces_keep_masks_whole_and_mark_spaces():
    pieces = bpe.split_into_pieces("Call <tel_num> now.", MASKS)
    assert pieces == ["call", "▁<tel_num>", "▁now", "."]


def test_unknown_angle_tag_is_split_like_text():
    pieces = bpe.split_into_pieces("see <b> here", MASKS)
    assert pieces == ["see", "▁<", "b", ">", "▁here"]


# ------------------------------------------------------------------ 2. round trip
def test_decode_of_encode_gives_the_lowercased_text_back():
    tokenizer = train_small()
    for text in TEXTS:
        assert tokenizer.decode(tokenizer.encode(text)) == text.lower()


def test_masks_and_specials_are_single_tokens_with_fixed_ids():
    tokenizer = train_small()
    assert tokenizer.vocab[:4] == SPECIALS
    assert tokenizer.pad_id == 0 and tokenizer.unk_id == 1
    assert "▁<tel_num>" in tokenizer.tokenize("call <tel_num> now")
    ids = tokenizer.encode("<acc_num>")
    assert len(ids) == 1 and tokenizer.vocab[ids[0]] == "<acc_num>"


def test_frequent_words_become_one_token():
    tokenizer = train_small(vocab_size=200)
    # in TEXTS "printer" always follows a space, so the learned token is "▁printer"
    assert tokenizer.tokenize("the printer")[-1] == "▁printer"


def test_unseen_character_becomes_unk():
    tokenizer = train_small()
    ids = tokenizer.encode("printer ✓")
    assert tokenizer.unk_id in ids


def test_decode_skips_padding():
    tokenizer = train_small()
    ids = tokenizer.encode("refund") + [tokenizer.pad_id, tokenizer.pad_id]
    assert tokenizer.decode(ids) == "refund"


# ------------------------------------------------------------------ 3. incremental training = naive training
def naive_merges(piece_counts, number_of_merges, min_pair_frequency):
    """Reference BPE: recount every pair from scratch after every merge (slow but obviously right)."""
    words = {piece: list(piece) for piece in piece_counts}
    merges = []
    while len(merges) < number_of_merges:
        counts = {}
        for piece, symbols in words.items():
            for pair in bpe.adjacent_pairs(symbols):
                counts[pair] = counts.get(pair, 0) + piece_counts[piece]
        pair, count = bpe.best_pair(counts)
        if pair is None or count < min_pair_frequency:
            break
        merges.append(pair)
        for piece in words:
            words[piece] = bpe.merge_symbols(words[piece], pair, pair[0] + pair[1])
    return merges


def test_incremental_training_learns_exactly_the_naive_merges():
    piece_counts = bpe.count_pieces(TEXTS * 3, MASKS, lowercase=True)
    fast, _ = bpe.learn_merges(piece_counts, 80, 2)
    slow = naive_merges(piece_counts, 80, 2)
    assert fast == slow


def test_training_is_deterministic():
    assert train_small().vocab == train_small().vocab


# ------------------------------------------------------------------ 4. save / load
def test_save_and_load_give_the_same_tokenizer(tmp_path):
    tokenizer = train_small()
    tokenizer.save(tmp_path / "tokenizer.json")
    loaded = bpe.BPETokenizer.load(tmp_path / "tokenizer.json")
    for text in TEXTS:
        assert loaded.encode(text) == tokenizer.encode(text)
