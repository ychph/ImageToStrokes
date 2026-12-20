"""Trace raster ink as editable round-brush splines on a 4x canvas."""

from itertools import combinations

import numpy as np
from stroke_field import skeleton


def trace(mask, join=True):
    ys, xs = np.nonzero(skeleton(mask))
    pixels = set(zip(xs.tolist(), ys.tolist()))
    graph = {}
    for x, y in sorted(pixels):
        graph[x, y] = [
            (x + i, y + j)
            for i in (-1, 0, 1)
            for j in (-1, 0, 1)
            if (x + i, y + j) in pixels
            and (i or j)
            and not (i and j and ((x + i, y) in pixels or (x, y + j) in pixels))
        ]
    yield from follow(graph, join)


def follow(graph, join):
    links = {}
    for p, ns in graph.items():
        if len(ns) == 2:
            a, b = ns
            links[p, a] = b
            links[p, b] = a
        elif len(ns) > 2 and join:
            tangents = {}
            for a in ns:
                prev, q = p, a
                for _ in range(5):
                    if len(graph[q]) != 2:
                        break
                    prev, q = q, next(k for k in graph[q] if k != prev)
                v = np.subtract(q, p)
                tangents[a] = v / max(1, np.linalg.norm(v))
            for cost, a, b in sorted(
                (tangents[a] @ tangents[b], a, b) for a, b in combinations(ns, 2)
            ):
                if cost < -0.78 and (p, a) not in links and (p, b) not in links:
                    links[p, a] = b
                    links[p, b] = a
    seen = set()
    edges = [(p, q) for p in graph for q in graph[p]]
    for p, q in sorted(edges, key=lambda e: e in links):
        if (p, q) in seen:
            continue
        path = [p]
        while q is not None and (p, q) not in seen:
            seen.update([(p, q), (q, p)])
            path.append(q)
            p, q = q, links.get((q, p))
        yield np.array(path, float)
