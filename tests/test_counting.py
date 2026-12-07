from app.counting import EventCounter, Detection

ROI = [(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)]
INSIDE = (0.4, 0.4, 0.5, 0.5)
OUTSIDE = (0.85, 0.4, 0.95, 0.5)


def counter():
    return EventCounter(
        ROI,
        {
            "confirm_frames": 3,
            "confirm_seconds": 0.2,
            "exit_frames": 3,
            "exit_seconds": 0.2,
        },
    )


def feed(c, box=INSIDE, track=1, start=0, n=5, sku="SKU-001"):
    events = []
    for i in range(n):
        events += c.update(
            [Detection(track, sku, 0.95, box)], round(start + i * 0.1, 4)
        )
    return events


def test_stable_deposit_only_once():
    c = counter()
    events = feed(c, n=100)
    assert sum(e["kind"] == "placed" for e in events) == 1


def test_ambiguous_shelf_tracks_stay_quiet_and_can_later_enter():
    c = counter()
    c.update([Detection(1, "SKU-001", .95, (.83, .4, .89, .5)),
              Detection(2, "SKU-001", .95, (.90, .4, .96, .5))], 0)
    assert feed(c, (.86, .4, .92, .5), track=3, start=.1) == []
    assert c.boxes[c.aliases[3]].state == "outside"
    assert not c.closing_events(.5)
    events = feed(c, track=3, start=.6)
    assert [(e["kind"], e["evidence"]) for e in events] == [
        ("placed", "entry_then_settled")
    ]


def test_ambiguous_outside_track_still_alerts_if_counted_box_could_be_leaving():
    c = counter()
    edge = (.74, .4, .84, .5)
    feed(c, edge)
    c.update([Detection(1, "SKU-001", .95, edge),
              Detection(2, "SKU-001", .95, (.85, .4, .91, .5))], .5)
    events = feed(c, (.81, .4, .89, .5), track=3, start=.6, n=1)
    assert [e["kind"] for e in events] == ["uncertain"]
    assert c.boxes[1].counted


def test_transient_entry_not_counted():
    c = counter()
    events = feed(c, n=1)
    events += feed(c, OUTSIDE, start=0.1)
    assert not any(e["kind"] == "placed" for e in events)


def test_repositioning_does_not_change_inventory():
    c = counter()
    events = feed(c)
    events += feed(c, (0.6, 0.4, 0.7, 0.5), start=0.5)
    assert [e["kind"] for e in events] == ["placed"]


def test_temporary_occlusion_does_not_remove():
    c = counter()
    events = feed(c)
    events += c.update([], 0.5)
    events += feed(c, start=0.6)
    assert [e["kind"] for e in events] == ["placed"]


def test_long_occlusion_review_without_removal():
    c = counter()
    feed(c)
    events = c.update([], 3)
    assert [e["kind"] for e in events] == ["uncertain"]
    assert c.boxes[1].counted


def test_tracker_id_change_reconciled():
    c = counter()
    events = feed(c)
    events += feed(c, track=42, start=0.5)
    assert [e["kind"] for e in events] == ["placed"]
    assert len(c.boxes) == 1


def test_shifted_partial_reappearance_preserves_inventory_identity():
    c = counter()
    full = (0.38, 0.21, 0.60, 0.58)
    events = feed(c, full)
    events += feed(c, (0.47, 0.21, 0.64, 0.58), start=0.5, n=1)
    events += c.update([], 0.6)
    events += feed(c, (0.39, 0.21, 0.47, 0.58), track=6, start=0.7, n=2)
    events += feed(c, full, track=6, start=0.9)
    assert [e["kind"] for e in events] == ["placed"]
    assert c.aliases == {6: 1}
    assert list(c.visible_confirmed) == [1]


def test_independent_approach_can_confirm_overlapping_same_product_stack():
    c = counter()
    bottom = (0.35, 0.40, 0.60, 0.72)
    top = (0.35, 0.28, 0.60, 0.64)
    events = feed(c, bottom)
    events += c.update(
        [Detection(1, "SKU-001", 0.95, bottom), Detection(2, "SKU-001", 0.95, OUTSIDE)],
        0.5,
    )
    events += feed(c, top, track=2, start=0.6)
    assert [e["box_id"] for e in events if e["kind"] == "placed"] == [1, 2]


def test_ambiguous_reappearance_requests_review_once_and_never_adds_stock():
    c = counter()
    left = (0.30, 0.40, 0.50, 0.65)
    right = (0.46, 0.40, 0.66, 0.65)
    events = []
    for i in range(5):
        events += c.update(
            [Detection(1, "SKU-001", 0.95, left), Detection(2, "SKU-001", 0.95, right)],
            i / 10,
        )
    events += feed(c, (0.42, 0.40, 0.54, 0.65), track=3, start=0.6, n=50)
    assert [e["box_id"] for e in events if e["kind"] == "placed"] == [1, 2]
    assert sum(e["kind"] == "uncertain" and e["box_id"] == 3 for e in events) == 1


def test_observed_exit_removes_once():
    c = counter()
    events = feed(c)
    events += feed(c, OUTSIDE, start=0.5, n=10)
    assert [e["kind"] for e in events] == ["placed", "removed"]


def test_missing_detections_do_not_confirm_exit():
    c = counter()
    feed(c)
    events = feed(c, OUTSIDE, start=0.5, n=2)
    events += c.update([], 0.8)
    assert not any(e["kind"] == "removed" for e in events)


def test_visible_outward_clipping_confirms_exit_before_full_timeout():
    c = counter()
    feed(c)
    events = []
    for t, box in (
        (0.50, (0.82, 0.4, 0.92, 0.5)),
        (0.56, (0.88, 0.4, 0.98, 0.5)),
        (0.62, (0.94, 0.4, 1.0, 0.5)),
    ):
        events += c.update([Detection(1, "SKU-001", 0.95, box)], t)
    assert [e["kind"] for e in events] == ["removed"]


def test_static_image_edge_does_not_confirm_early_exit():
    c = counter()
    feed(c)
    for t in (0.50, 0.56, 0.62):
        events = c.update([Detection(1, "SKU-001", 0.95, (0.9, 0.4, 1, 0.5))], t)
        assert not events
    assert c.closing_events(0.62)[0]["reason_code"] == "missing"


def test_cross_class_tracker_switch_preserves_both_physical_identities():
    c = counter()
    events = feed(c)
    arriving = (0.43, 0.50, 0.53, 0.60)
    c.update([Detection(1, "SKU-001", .95, INSIDE),
              Detection(2, "SKU-003", .95, OUTSIDE)], .5)
    c.update([Detection(1, "SKU-001", .95, INSIDE),
              Detection(2, "SKU-003", .95, arriving)], .6)
    for t in (.7, .8, .9, 1.0):
        events += c.update([Detection(1, "SKU-003", .95, arriving),
                            Detection(3, "SKU-001", .95, INSIDE)], t)
    assert [(e["kind"], e["sku"]) for e in events] == [
        ("placed", "SKU-001"), ("placed", "SKU-003"),
    ]


def test_closing_flags_unexplained_disappearance_before_occlusion_timeout():
    c = counter()
    feed(c)
    assert c.update([], .5) == []
    assert [e["box_id"] for e in c.closing_events(.5)] == [1]


def test_two_simultaneous_tracks_count_separately():
    c = counter()
    events = []
    for i in range(8):
        events += c.update(
            [
                Detection(1, "SKU-001", 0.9, INSIDE),
                Detection(2, "SKU-001", 0.9, (0.6, 0.6, 0.7, 0.7)),
            ],
            i * 0.1,
        )
    assert sum(e["kind"] == "placed" for e in events) == 2


def test_low_confidence_does_not_count():
    c = counter()
    for i in range(10):
        assert not c.update([Detection(1, "SKU-001", 0.2, INSIDE)], i * 0.1)


def test_class_flicker_does_not_change_deposited_sku():
    c = counter()
    feed(c)
    feed(c, sku="SKU-002", start=0.5, n=20)
    assert c.boxes[1].sku == "SKU-001"


def test_large_bbox_overlap_accepts_stack_above_contact():
    c = counter()
    assert c.in_load_zone((0.3, 0.05, 0.5, 0.4))


def test_removed_box_can_be_deposited_again():
    c = counter()
    events = feed(c)
    events += feed(c, OUTSIDE, start=0.5, n=5)
    events += feed(c, INSIDE, start=1, n=5)
    assert [e["kind"] for e in events] == ["placed", "removed", "placed"]


def test_brief_detection_gap_preserves_confirmation_but_never_counts_missing():
    c = counter()
    assert not feed(c, n=2)
    assert not c.update([], 0.15)
    events = c.update([Detection(1, "SKU-001", 0.95, INSIDE)], 0.2)
    assert [e["kind"] for e in events] == ["placed"]
    assert not c.update([], 0.25)


def test_long_detection_gap_requires_fresh_confirmation():
    c = counter()
    feed(c, n=2)
    assert not c.update([], 0.4)
    assert not c.update([Detection(1, "SKU-001", 0.95, INSIDE)], 0.5)
    assert not c.boxes[1].counted
    assert any(e["kind"] == "placed" for e in feed(c, start=0.6, n=3))


def test_later_deposited_box_explains_occlusion_without_removing_stock():
    c = counter()
    feed(c, n=5)
    # A distinct box settles over the upper portion of the first box.
    upper = (0.4, 0.35, 0.5, 0.45)
    events = []
    for i in range(5):
        events += c.update(
            [
                Detection(1, "SKU-001", 0.95, INSIDE),
                Detection(2, "SKU-002", 0.95, upper),
            ],
            0.5 + i * 0.1,
        )
    events += c.update([Detection(2, "SKU-002", 0.95, upper)], 3.0)
    assert any(e["kind"] == "covered" for e in events)
    assert not any(e["kind"] in ("uncertain", "removed") for e in events)
    assert c.boxes[1].counted and c.boxes[1].state == "covered"
    returned = c.update(
        [Detection(1, "SKU-001", 0.95, INSIDE), Detection(2, "SKU-002", 0.95, upper)],
        3.1,
    )
    assert not any(e["kind"] == "placed" for e in returned)


def test_box_underneath_does_not_explain_missing_newer_box():
    c = counter()
    feed(c, n=5)
    upper = (0.4, 0.35, 0.5, 0.45)
    for i in range(5):
        c.update(
            [
                Detection(1, "SKU-001", 0.95, INSIDE),
                Detection(2, "SKU-002", 0.95, upper),
            ],
            0.5 + i * 0.1,
        )
    events = c.update([Detection(1, "SKU-001", 0.95, INSIDE)], 3.0)
    assert any(e["kind"] == "uncertain" and e["box_id"] == 2 for e in events)


def test_moving_unconfirmed_box_cannot_explain_missing_deposit():
    c = counter()
    feed(c, n=5)
    events = c.update([Detection(2, "SKU-002", 0.95, INSIDE)], 3.0)
    assert any(e["kind"] == "uncertain" for e in events)


def test_confirmed_box_reappears_after_long_gap_without_duplicate_count():
    c = counter()
    events = feed(c, n=5)
    events += c.update([], 3.0)
    events += feed(c, track=42, start=3.1, n=5)
    assert sum(e["kind"] == "placed" for e in events) == 1
    assert not any(e["kind"] == "removed" for e in events)
    assert any(e["kind"] == "uncovered" for e in events)


def test_new_same_product_entering_elsewhere_is_another_placement():
    c = counter()
    events = feed(c, n=5)
    other = (0.6, 0.55, 0.7, 0.65)
    for i in range(5):
        events += c.update(
            [
                Detection(1, "SKU-001", 0.95, INSIDE),
                Detection(2, "SKU-001", 0.95, other),
            ],
            0.5 + i * 0.1,
        )
    assert sum(e["kind"] == "placed" for e in events) == 2
    assert len([b for b in c.boxes.values() if b.counted]) == 2


def test_short_visit_inside_zone_then_exit_is_not_a_deposit():
    c = counter()
    events = feed(c, OUTSIDE, n=4)
    events += feed(c, INSIDE, start=0.4, n=1)
    events += feed(c, OUTSIDE, start=0.5, n=5)
    assert not any(e["kind"] in ("placed", "removed") for e in events)


def test_partial_bbox_does_not_erase_stored_placement_extent():
    c = counter()
    feed(c, n=5)
    partial = (0.4, 0.46, 0.5, 0.5)
    c.update([Detection(1, "SKU-001", 0.95, partial)], 0.5)
    assert c.boxes[1].deposited_box == INSIDE


def test_duplicate_tracker_boxes_do_not_create_two_placements():
    c = counter()
    events = []
    for i in range(20):
        events += c.update(
            [
                Detection(1, "SKU-001", 0.95, INSIDE),
                Detection(2, "SKU-001", 0.9, (0.401, 0.4, 0.501, 0.5)),
            ],
            i * 0.1,
        )
    assert sum(e["kind"] == "placed" for e in events) == 1


def test_observed_reposition_updates_pose_without_new_placement():
    c = counter()
    events = feed(c, n=5)
    moved = (0.6, 0.55, 0.7, 0.65)
    events += feed(c, moved, start=0.5, n=8)
    assert sum(e["kind"] == "placed" for e in events) == 1
    assert c.boxes[1].deposited_box == moved


def test_weak_approach_can_explain_trajectory_but_cannot_count():
    c = counter()
    assert not c.update([Detection(1, "SKU-001", 0.2, OUTSIDE)], 0)
    events = feed(c, start=0.1, n=5)
    assert [e for e in events if e["kind"] == "placed"][0][
        "evidence"
    ] == "entry_then_settled"


def test_initial_stock_is_explicit_and_not_claimed_as_observed_entry():
    c = counter()
    events = feed(c, n=5)
    assert [e for e in events if e["kind"] == "placed"][0][
        "evidence"
    ] == "stationary_in_zone"


def test_top_occlusion_during_confirmation_keeps_supported_box_stable():
    c = counter()
    events = []
    # The upper edge moves down as another object hides it; the base stays put.
    for i, top in enumerate([0.30, 0.34, 0.38, 0.42, 0.46]):
        events += c.update(
            [Detection(1, "SKU-001", 0.95, (0.4, top, 0.5, 0.6))],
            round(i * 0.1, 4),
        )
    assert sum(e["kind"] == "placed" for e in events) == 1


def test_vertically_moving_base_cannot_confirm_placement():
    c = counter()
    events = []
    for i in range(8):
        offset = i * 0.035
        events += c.update(
            [Detection(1, "SKU-001", 0.95, (0.4, 0.25 + offset, 0.5, 0.35 + offset))],
            round(i * 0.1, 4),
        )
    assert not any(e["kind"] == "placed" for e in events)
