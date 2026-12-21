"""Finite presentations, not a general fundamental-group recognition engine."""
from dataclasses import dataclass
from numbers import Integral


def _integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f'{name} must be an integer')
    # Convert before negation or comparisons with unsigned and minimum-width
    # signed scalars. Negating a fixed-width scalar can change the generator.
    return int(value)


def _letter(value):
    x = _integer(value, 'generator')
    if not x:
        raise ValueError('zero is not a generator')
    return x


def free_reduce(word):
    out = []
    for x in word:
        x = _letter(x)
        if out and out[-1] == -x:
            out.pop()
        else:
            out.append(x)
    return tuple(out)


def inverse(word):
    return tuple(-_letter(x) for x in word)[::-1]


def cyclic_reduce(word):
    w = free_reduce(word)
    i, j = 0, len(w)
    while j - i >= 2 and w[i] == -w[j - 1]:
        i += 1
        j -= 1
    return w[i:j]


def substitute(word, generator, replacement, max_length):
    generator = _letter(generator)
    max_length = _integer(max_length, 'max_length')
    if max_length < 0:
        raise ValueError('max_length must be nonnegative')
    replacement = tuple(_letter(x) for x in replacement)
    backward = tuple(-x for x in reversed(replacement))
    out = []
    for x in map(_letter, word):
        part = replacement if x == generator else backward if x == -generator else (x,)
        if len(out) + len(part) > max_length:
            raise RuntimeError('Tietze word-length limit reached')
        for y in part:
            if out and out[-1] == -y:
                out.pop()
            else:
                out.append(y)
    return tuple(out)


@dataclass(frozen=True)
class GroupPresentation:
    root: int
    edge_generators: tuple
    relators: tuple
    tree_edges: tuple
    relator_cells: tuple

    def simplify(self, *, max_word_length=100000, max_eliminations=10000):
        """Tietze eliminations of generators that occur once in a relator.

        Returns original generator indices, relators and a replayable elimination
        log. The result need not be minimal or canonical.
        """
        max_word_length = _integer(max_word_length, 'max_word_length')
        max_eliminations = _integer(max_eliminations, 'max_eliminations')
        if max_word_length < 1 or max_eliminations < 0:
            raise ValueError('invalid simplification limit')
        generators = list(range(1, len(self.edge_generators) + 1))
        relations = []
        for word in self.relators:
            letters = tuple(_letter(x) for x in word)
            if any(abs(x) > len(generators) for x in letters):
                raise ValueError('relator references an unknown generator')
            reduced = cyclic_reduce(letters)
            if reduced:
                relations.append(reduced)
        log = []
        while len(log) < max_eliminations:
            candidates = []
            for i, w in enumerate(relations):
                for g in sorted(set(map(abs, w))):
                    if sum(abs(x) == g for x in w) == 1:
                        candidates.append((len(w), i, g))
            if not candidates:
                break
            _, i, g = min(candidates)
            word = relations[i]
            j = next(j for j, x in enumerate(word) if abs(x) == g)
            rotated = word[j:] + word[:j]
            replacement = inverse(rotated[1:]) if rotated[0] > 0 else rotated[1:]
            new = [cyclic_reduce(substitute(w, g, replacement, max_word_length))
                   for k, w in enumerate(relations) if k != i]
            relations = [w for w in new if w]
            generators.remove(g)
            log.append((g, replacement, word))
        return {'generators': tuple(generators), 'relators': tuple(relations),
                'eliminations': tuple(log), 'complete_single_occurrence_pass':
                not any(sum(abs(x) == g for x in w) == 1
                        for w in relations for g in set(map(abs, w)))}
