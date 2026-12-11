"""Selection policies for the connected-pattern search."""
from collections import defaultdict, deque
import numpy as np


def region(key, grid, bins):
    row = sum(i // grid for i, _ in key) / len(key)
    col = sum(i % grid for i, _ in key) / len(key)
    return int(row * bins / grid), int(col * bins / grid)


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a or b else 1.0


def balanced(states, settings):
    groups = defaultdict(deque)
    for state in states:
        key = state[0]
        bucket = region(key, settings.grid_size, settings.spatial_bins)
        groups[bucket].append(state)
    while groups:
        for bucket in list(groups):
            yield groups[bucket].popleft()
            if not groups[bucket]:
                del groups[bucket]


def diverse(states, width, limit):
    selected = []
    for state in states:
        if all(jaccard(state[0], old[0]) <= limit for old in selected):
            selected.append(state)
            if len(selected) == width:
                return selected
    return selected


def select_frontier(states, settings, rng):
    width = settings.beam_width
    if width is None or len(states) <= width:
        return states
    mode = settings.search_strategy
    if mode == 'global_beam':
        return states[:width]
    if mode == 'spatial_beam':
        from itertools import islice
        return list(islice(balanced(states, settings), width))
    if mode == 'diversity_beam':
        return diverse(states, width, settings.beam_jaccard)
    if mode == 'random_restart':
        return [states[i] for i in rng.choice(len(states), width, replace=False)]
    # Hybrid: exploit, distribute across regions, then explore randomly.
    from itertools import islice
    chosen = states[:max(1, width // 3)]
    seen = {s[0] for s in chosen}
    for state in islice((s for s in balanced(states, settings) if s[0] not in seen), width // 3):
        chosen.append(state)
        seen.add(state[0])
    remaining = [s for s in states if s[0] not in seen]
    chosen.extend(remaining[i] for i in rng.choice(len(remaining), width-len(chosen), replace=False))
    return chosen
