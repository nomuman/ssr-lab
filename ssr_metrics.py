from collections import Counter
from math import isfinite
from statistics import correlation


def average_ranks(values):
    if not all(isfinite(x) for x in values):
        raise ValueError("Scores must be finite")
    ranks = {}
    start = 1
    for value, count in sorted(Counter(values).items()):
        ranks[value] = start + (count - 1) / 2
        start += count
    return [ranks[x] for x in values]


def spearman(scores, ratings):
    if len(scores) != len(ratings):
        raise ValueError("Expected one rating per score")
    x, y = average_ranks(scores), average_ranks(ratings)
    if len(set(x)) < 2 or len(set(y)) < 2:
        return None
    return correlation(x, y)
