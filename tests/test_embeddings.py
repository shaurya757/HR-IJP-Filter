"""Real-model test. Gated: downloads ~130 MB on first run.

    RUN_EMBED_TESTS=1 uv run pytest tests/test_embeddings.py -v
"""

import os

import pytest

pytestmark = pytest.mark.skipif(
    not os.environ.get("RUN_EMBED_TESTS"), reason="set RUN_EMBED_TESTS=1"
)


def test_embed_returns_dims_vectors_deterministically():
    from src.hr_ijp_filter.embeddings import DIMS, embed

    v1, v2 = embed(["led hr transformation projects", "kubernetes platform work"])
    assert len(v1) == DIMS and len(v2) == DIMS
    assert v1 != v2
    assert embed(["led hr transformation projects"])[0] == pytest.approx(v1)


def test_similar_texts_are_closer_than_dissimilar():
    from src.hr_ijp_filter.embeddings import embed

    def cos(a, b):
        num = sum(x * y for x, y in zip(a, b))
        den = (sum(x * x for x in a) ** 0.5) * (sum(y * y for y in b) ** 0.5)
        return num / den

    hr1, hr2, tech = embed(
        ["managed employee relations and payroll",
         "handled HR operations and people processes",
         "optimized GPU kernels in CUDA"]
    )
    assert cos(hr1, hr2) > cos(hr1, tech)
