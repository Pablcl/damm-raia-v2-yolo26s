"""Project the existing verification ledger onto this frame's trusted boxes."""

from collections import Counter


def frame_markers(stock, expected, observations):
    # Dict iteration preserves confirmation order, including after a removal/re-entry.
    used = Counter()
    markers = []
    for box_id, (sku, _) in stock.items():
        used[sku] += 1
        if box_id not in observations:
            continue
        limit = expected.get(sku, 0)
        status = "correct" if used[sku] <= limit else "excess" if limit else "unexpected"
        markers.append(dict(box_id=box_id, sku=sku, status=status, box=observations[box_id]))
    return markers

