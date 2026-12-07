import torch


def corroborate(primary, secondary, threshold=0.5):
    """Promote only matching, weak primary boxes supported at a second scale.
    Keep primary confident boxes unchanged; never add secondary-only instances.
    Inputs are independent untracked XYXY/conf/class predictions.
    """
    rows = primary.clone()
    if not len(rows) or not len(secondary):
        return rows
    strong = rows[rows[:, 4] >= threshold]

    def overlaps(box, candidates):
        if not len(candidates):
            return torch.empty(0, device=box.device)
        inter = (
            (
                torch.minimum(box[2:4], candidates[:, 2:4])
                - torch.maximum(box[:2], candidates[:, :2])
            )
            .clamp(min=0)
            .prod(1)
        )
        a = (box[2:4] - box[:2]).prod()
        b = (candidates[:, 2:4] - candidates[:, :2]).prod(1)
        return inter / (a + b - inter).clamp(min=1e-9)

    used = set()
    for i in torch.argsort(rows[:, 4], descending=True).tolist():
        row = rows[i]
        if row[4] >= threshold:
            continue
        if len(strong) and (overlaps(row, strong) >= 0.5).any():
            continue
        scores = overlaps(row, secondary)
        candidates = [
            j
            for j in range(len(secondary))
            if j not in used
            and secondary[j, 5] == row[5]
            and scores[j] >= 0.5
            and secondary[j, 4] >= threshold
        ]
        if not candidates:
            continue
        j = max(candidates, key=lambda j: float(scores[j]))
        score = (row[4] * secondary[j, 4]).sqrt()
        if score < threshold:
            continue
        rows[i, :4] = secondary[j, :4]
        rows[i, 4] = score
        used.add(j)
    return rows
