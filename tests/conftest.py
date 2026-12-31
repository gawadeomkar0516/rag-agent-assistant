import re
import zlib

import numpy as np
import pytest


def fake_embed(texts):
    """Deterministic bag-of-words hashing embedder (no model download needed)."""
    out = np.zeros((len(texts), 256), dtype="float32")
    for i, t in enumerate(texts):
        for w in re.findall(r"\w+", t.lower()):
            out[i, zlib.crc32(w.encode()) % 256] += 1
    return out


@pytest.fixture
def embed():
    return fake_embed
