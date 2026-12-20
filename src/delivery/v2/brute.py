"""Independent reference: real subsets, actual vertices, net payoffs.
No production solver or legacy regret functions are imported.
"""
from itertools import combinations, product
from math import fsum


def enumerate_scores(ids, groups, bands, b, c, low, high, terminal):
    actions = [s for k in range(min(len(ids), c, b)+1)
               for s in combinations(sorted(ids), k)]
    labels = list(dict.fromkeys(groups))
    names = dict(zip(ids, groups, strict=True))
    values = dict(zip(groups, bands, strict=True))
    worst = {s: [-float('inf')]*2 for s in actions}
    witness = {}
    for vertex in product(*(sorted(set(values[g])) for g in labels)):
        gain = dict(zip(labels, vertex))
        for end, prices in enumerate((low, high)):
            net = {s: fsum(gain[names[j]] for j in s)-fsum(prices[:len(s)]) for s in actions}
            for s in actions:
                for q in actions:
                    loss = net[q]-net[s]
                    if loss > worst[s][end]:
                        worst[s][end] = loss
                    key = (-loss, len(q), q, end)
                    if s not in witness or key < witness[s]:
                        witness[s] = key
    scores = {s:max(pair) for s,pair in worst.items()}
    best = min(scores.values())
    opt = sorted(s for s in actions if scores[s] == best)
    choice = min(opt, key=lambda s:(-len(s) if terminal else len(s),s))
    return worst, witness, best, opt, choice
