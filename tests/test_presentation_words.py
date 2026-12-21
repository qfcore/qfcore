"""Integer word arithmetic must not inherit fixed-width NumPy overflow."""
import warnings

import numpy as np
import pytest

from qfcore import (GroupPresentation, cyclic_reduce, free_reduce, inverse,
                    presentation_space, substitute)


@pytest.mark.parametrize("letter", [
    np.uint8(2), np.uint64(2), np.uint64(2**64 - 1),
    np.int8(-128), np.int64(-(2**63)), np.int64(-2), 2, -(2**75),
])
def test_signed_word_arithmetic_has_python_integer_semantics(letter):
    i = int(letter)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert inverse((letter,)) == (-i,)
        assert inverse(inverse((letter,))) == (i,)
        assert free_reduce((letter, -i)) == ()
        assert cyclic_reduce((letter, 3, -i)) == (3,)
        assert substitute((-1,), 1, (letter,), 1) == (-i,)
        assert substitute((-i,), letter, (3,), 1) == (-3,)
        assert substitute((letter,), 1, (), 1) == (i,)
        for word in (inverse((letter,)), substitute((1,), 1, (letter,), 1)):
            assert type(word[0]) is int


@pytest.mark.parametrize("bad,error", [
    (0, ValueError), (np.uint8(0), ValueError),
    (True, TypeError), (False, TypeError), (np.bool_(True), TypeError),
    (1.9, TypeError), (np.float64(1), TypeError), ("1", TypeError),
])
def test_word_helpers_reject_invalid_letters_in_every_position(bad, error):
    for operation in (free_reduce, inverse, cyclic_reduce):
        with pytest.raises(error, match="generator"):
            operation((bad, -1))
    with pytest.raises(error, match="generator"):
        substitute((bad,), 1, (2,), 5)
    with pytest.raises(error, match="generator"):
        substitute((1,), bad, (2,), 5)
    with pytest.raises(error, match="generator"):
        substitute((-1,), 1, (bad,), 5)


def test_unsigned_composition_does_not_change_homology():
    for letter in (np.uint8(2), 2):
        word = (2, *inverse((letter,)))
        q, _, edges, face = presentation_space(word, rank=254)
        assert tuple(q.cell(face).word) == (edges[1]+1, -edges[1]-1)
        assert q.boundary(face, signed=True) == ()
        assert q.homology().betti == (1, 254, 1)


def test_repeated_substitution_of_iterators_and_bounds():
    assert inverse(iter((1, -2))) == (2, -1)
    assert substitute(iter((-1, 1)), 1, iter((2, -3)), 4) == ()
    assert substitute((1,), 1, (), 0) == ()
    with pytest.raises(RuntimeError, match="word-length limit"):
        substitute((1,), 1, (2, 3), 1)
    with pytest.raises(TypeError, match="max_length"):
        substitute((1,), 1, (), True)
    with pytest.raises(ValueError, match="max_length"):
        substitute((), 1, (), -1)


def test_simplification_keeps_valid_integer_relations():
    group = GroupPresentation(0, (11, 12), ((np.uint8(1), np.int8(-2)),), (), (3,))
    assert group.simplify()["eliminations"] == ((1, (2,), (1, -2)),)
    with pytest.raises(ValueError, match="generator"):
        GroupPresentation(0, (11, 12), ((3,),), (), (3,)).simplify()
