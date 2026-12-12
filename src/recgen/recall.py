"""Host-only verbatim recall and suffix drafting over a single token stream."""

from __future__ import annotations

from array import array
from collections.abc import Iterable
from itertools import islice

import torch


class ExactMemoryStore:
    """Append-only int32 archive with exact unigram, bigram and trigram postings.

    Identifiers can be queried by token sequence or explicitly tagged with
    their source offset (tokenizers need not agree on identifier boundaries).
    Returned spans are copies. No accelerator tensor is retained.
    """

    def __init__(self, tokens: Iterable[int] = ()):
        self._data = array("i")
        self._index: dict[tuple[int, ...], array] = {}
        self._names: dict[str, list[tuple[int, int]]] = {}
        self.append(tokens)

    def __len__(self):
        return len(self._data)

    @property
    def tokens(self) -> torch.Tensor:
        if not self._data:
            return torch.empty(0, dtype=torch.int32, device="cpu")
        return torch.frombuffer(self._data, dtype=torch.int32).clone()

    def append(self, tokens: Iterable[int]) -> None:
        if isinstance(tokens, torch.Tensor):
            tokens = tokens.detach().reshape(-1).tolist()
        start = len(self)
        self._data.extend(array("i", tokens))
        # Include n-grams straddling a prefill slab or generation boundary.
        for end in range(start + 1, len(self) + 1):
            for size in range(1, min(3, end) + 1):
                key = tuple(self._data[end - size:end])
                posting = self._index.get(key)
                if posting is None:
                    posting = self._index[key] = array("I")
                posting.append(end - size)

    def tag_identifier(self, name: str, start: int, end: int) -> None:
        if not 0 <= start < end <= len(self):
            raise ValueError("identifier outside archive")
        self._names.setdefault(name, []).append((start, end))

    def _matches(self, query):
        if isinstance(query, str):
            yield from reversed(self._names.get(query, ()))
            return
        if isinstance(query, torch.Tensor):
            query = query.reshape(-1).tolist()
        key = tuple(query)
        if not key:
            return
        n = min(len(key), 3)
        # Anchor on the rarest n-gram, then verify every token verbatim.
        posts, shift = min(
            ((self._index.get(key[i:i+n], ()), i) for i in range(len(key) - n + 1)),
            key=lambda pair: len(pair[0]),
        )
        for pos in reversed(posts):
            start = pos - shift
            if start >= 0 and tuple(self._data[start:start+len(key)]) == key:
                yield start, start + len(key)

    def retrieve(self, query, top_k: int = 4, span_size: int = 16) -> list[torch.Tensor]:
        """Most recent exact hits, including the query and surrounding context."""
        if top_k < 0 or span_size <= 0:
            raise ValueError("invalid retrieval bounds")
        spans = []
        for start, end in islice(self._matches(query), top_k):
            width = max(end - start, span_size)
            lo = max(0, min(len(self) - width, start - (width - (end - start)) // 2))
            spans.append(torch.tensor(self._data[lo:lo+width], dtype=torch.int32, device="cpu"))
        return spans

    def suffix_draft(self, length: int = 8, max_match: int = 8) -> tuple[list[int], int]:
        """Find the longest matching suffix with a complete historical continuation.

        The reversed suffix tree is implicit: a trigram selects its leaves,
        then matching left contexts distinguish longer branches.
        """
        if length < 1 or max_match < 3:
            raise ValueError("invalid suffix draft bounds")
        end = len(self)
        best, continuation = 2, []
        for i in reversed(self._index.get(tuple(self._data[-3:]), ())):
            pos = i + 3
            if pos + length > end:
                continue
            size = 3
            while size < min(pos, max_match) and self._data[pos-size-1] == self._data[end-size-1]:
                size += 1
            if size > best:
                best = size
                continuation = self._data[pos:pos+length].tolist()
                if best == max_match:
                    break
        return continuation, best if continuation else 0
