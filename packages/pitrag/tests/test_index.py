import pytest

from pitrag import index


def test_build_requires_explicit_db():
    with pytest.raises(TypeError):
        index.build(None, None, None)
