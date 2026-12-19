"""Closed-star locality measurement used in the preprint (Section on local application).

For Vietoris--Rips complexes on uniform points of the flat torus (mean degree 8,
dimension cap 3), compare three storage-unit counts of the componentwise
collapse K/_SC A:

  full QF-tree      : d+1 units per surviving simplex, one per component
  closed star       : d+1 units per closed-star record plus, depending on the
                      accounting model, the untouched simplices only (ideal),
                      the untouched-plus-frontier subcomplex (compact, what
                      LocalQuotient.compact() holds) or the whole source
                      (retained, what LocalQuotient holds)
  cone model        : one unit per simplex of K + cone(A)

The collapsed subcomplex is induced on (a) the points of a ball of radius rho
on the flat torus, (b) a uniformly random vertex subset. Every pair is checked
with ``LocalQuotient.verify`` against the full construction before it is counted,
and the compact presentation is checked to reproduce the Betti numbers.

    python tools/star_locality.py [--n 5000] [--seeds 5] [--out star_locality.json]
"""
from __future__ import annotations
import argparse
import collections
import json
import numpy as np
from qfcore import FlagComplex


def measure(n: int, seeds: int):
    rows = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        pts = rng.random((n, 2))
        radius = float(np.sqrt(8 / (np.pi * n)))
        K = FlagComplex.from_points(pts, radius, max_dim=3, torus=True)
        centre = rng.random(2)

        def record(family, A, param):
            L = K.local_quotient(A)
            if not L.verify():
                raise AssertionError('local presentation disagrees with the full quotient')
            if L.compact().betti_numbers() != K.quotient(A, word_index=False).betti_numbers():
                raise AssertionError('compact presentation disagrees with the full quotient')
            u, f, s, c = L.counts
            rows.append(dict(seed=seed, family=family, param=param, K=len(K), alpha=c / len(K),
                             untouched=u, frontier=f, star=s, collapsed=c, components=A.n_components,
                             local_ideal=L.storage_units('ideal'), local_compact=L.storage_units('compact'),
                             local_retained=L.storage_units('retained'), full=K.storage_units(A),
                             cone=len(K) + A.num_simplices() + A.n_components))

        for rho in (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5):
            d = pts - centre
            d -= np.round(d)
            record('ball', K.induced_subcomplex(np.flatnonzero((d ** 2).sum(1) <= rho ** 2)), rho)
        for frac in (0.01, 0.05, 0.1, 0.2, 0.3, 0.5):
            record('random', K.induced_subcomplex(rng.choice(n, int(frac * n), replace=False)), frac)
    return rows


def summarize(rows):
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r['family'], r['param'])].append(r)
    print('family  param  alpha   shell/|K|  ideal/cone  compact/cone  retained/cone  full/cone')
    for (family, param), v in groups.items():
        med = lambda f: float(np.median([f(x) for x in v]))
        print(f"{family:7s} {param:5.2f} {med(lambda x: x['alpha']):6.3f} "
              f"{med(lambda x: (x['frontier'] + x['star']) / x['K']):9.3f} "
              f"{med(lambda x: x['local_ideal'] / x['cone']):10.3f} {med(lambda x: x['local_compact'] / x['cone']):12.3f} "
              f"{med(lambda x: x['local_retained'] / x['cone']):13.3f} {med(lambda x: x['full'] / x['cone']):9.3f}")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--n', type=int, default=5000)
    p.add_argument('--seeds', type=int, default=5)
    p.add_argument('--out', default='star_locality.json')
    args = p.parse_args()
    rows = measure(args.n, args.seeds)
    json.dump(rows, open(args.out, 'w'), indent=1)
    summarize(rows)
