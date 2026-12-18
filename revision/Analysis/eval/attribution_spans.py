"""Offsets for attribution on the original, unmodified tokenizer input.

Coordinates are half open. A token spanning a tag and content counts once
if it overlaps content beyond whitespace. Scores refer to whole tokens.
The edit intervention uses its own frozen candidate extractor.
"""
import re
from functools import lru_cache

from rdkit import Chem, rdBase

_CANDIDATE = re.compile(r"[A-Za-z0-9@+\-\[\]()=#/\\%.]{6,}")


def char_to_tok(offsets, lo, hi, text=None):
    if lo < 0 or hi <= lo:
        return []
    return [i for i, (a, b) in enumerate(offsets)
            if b > a and b > lo and a < hi
            and ((a >= lo and b <= hi) or text is None
                 or text[max(lo, a):min(hi, b)].strip())]


@lru_cache(maxsize=50000)
def canonical(s):
    if not s or any(c.isspace() for c in s):
        return None
    with rdBase.BlockLogs():
        try:
            mol = Chem.MolFromSmiles(s)
            return Chem.MolToSmiles(mol, isomericSmiles=True) if mol else None
        except (RuntimeError, ValueError):
            return None


def smiles_spans(full, lo, hi):
    """Try intact candidates first. Strip only sentence punctuation and
    one balanced pair enclosing the entire candidate. Keep component dots.
    """
    for match in _CANDIDATE.finditer(full, lo, hi):
        start, end = match.span()
        candidate = full[start:end]
        if not canonical(candidate):
            candidate = candidate.rstrip(".")
            end = start + len(candidate)
            if candidate.startswith("(") and candidate.endswith(")"):
                depth = 0
                for i, c in enumerate(candidate):
                    depth += (c == "(") - (c == ")")
                    if depth == 0:
                        break
                if i == len(candidate)-1 and depth == 0:
                    start += 1
                    end -= 1
                    candidate = full[start:end].rstrip(".")
                    end = start + len(candidate)
        if len(candidate) >= 6 and canonical(candidate):
            yield start, end, candidate


def smiles_tok_in(offs, full, lo, hi):
    tok, found = set(), []
    for start, end, s in smiles_spans(full, lo, hi):
        found.append(s)
        tok.update(char_to_tok(offs, start, end, full))
    return tok, found


def fg_tok_in(offs, full, lo, hi, synonyms):
    # Preserve the vocabulary and case-insensitive substring matching.
    # Lowercase the ASCII vocabulary without expanding Unicode offsets.
    low = full.translate(_LOWER)
    tok = set()
    for name in synonyms:
        if not name:
            continue
        key = name.translate(_LOWER)
        pos = low.find(key, lo, hi)
        while pos >= 0:
            tok.update(char_to_tok(offs, pos, pos + len(key), full))
            pos = low.find(key, pos + 1, hi)
    return tok


_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")


def response_bounds(text, prompt_len=0):
    """Return trace and answer offsets using only generated delimiters.

    Ignore ordinary tags quoted inside an ether-0 response. Find a complete
    answer after the reasoning closes, never a literal in the prompt.
    """
    tags = (("<|think_start|>", "<|think_end|>", "<|answer_start|>", "<|answer_end|>")
            if "<|think_start|>" in text[prompt_len:]
            else ("<think>", "</think>", "<answer>", "</answer>"))
    start, end, ans, finish = tags
    left = text.find(start, prompt_len)
    if left < 0:
        return None
    left += len(start)
    right = text.find(end, left)
    if right <= left:
        return None
    b = text.rfind(finish, right + len(end))
    a = text.rfind(ans, right + len(end), b) if b >= 0 else -1
    if a < 0 or not text[a+len(ans):b].strip():
        return None
    return left, right, a + len(ans), b
