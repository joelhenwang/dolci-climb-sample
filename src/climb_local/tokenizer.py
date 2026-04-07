from __future__ import annotations

from functools import lru_cache

import tiktoken


@lru_cache(maxsize=1)
def get_gpt2_encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding("gpt2")
