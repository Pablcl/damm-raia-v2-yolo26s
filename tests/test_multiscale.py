import torch
from app.multiscale import corroborate


def boxes(*rows):
    return torch.tensor(rows, dtype=torch.float32).reshape(-1, 6)


def test_secondary_only_boxes_cannot_create_detections():
    assert len(corroborate(boxes(), boxes([0, 0, 10, 10, 0.9, 0]))) == 0


def test_weak_box_requires_agreement_in_location_class_and_score():
    primary = boxes([0, 0, 10, 10, 0.36, 0])
    for secondary in (
        boxes([0, 0, 10, 10, 0.9, 1]),
        boxes([20, 20, 30, 30, 0.9, 0]),
        boxes([0, 0, 10, 10, 0.55, 0]),
    ):
        assert torch.equal(corroborate(primary, secondary), primary)
    fused = corroborate(primary, boxes([0, 0, 10, 10, 0.81, 0]))
    assert abs(fused[0, 4].item() - 0.54) < 1e-6
    assert torch.equal(primary, boxes([0, 0, 10, 10, 0.36, 0]))


def test_confident_primary_is_unchanged_and_blocks_duplicate_boost():
    primary = boxes([0, 0, 10, 10, 0.9, 0], [0, 0, 10, 10, 0.4, 1])
    assert torch.equal(corroborate(primary, boxes([0, 0, 10, 10, 0.9, 1])), primary)


def test_secondary_cannot_promote_two_overlapping_candidates():
    primary = boxes([0, 0, 10, 10, 0.4, 0], [1, 0, 11, 10, 0.36, 0])
    fused = corroborate(primary, boxes([0, 0, 10, 10, 0.9, 0]))
    assert sum(fused[:, 4] >= 0.5) == 1
