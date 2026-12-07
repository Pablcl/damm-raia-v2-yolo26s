"""Conservative temporal event counter. Coordinates are normalized to video size.

Disappearance never removes stock. Spatial reconciliation is a heuristic, not ReID.
Ambiguous identity changes suppress new counts and emit review events.
"""

from collections import Counter, deque
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import cv2
import numpy as np

DEFAULTS = json.loads((Path(__file__).parent / "config/counting.json").read_text())


@dataclass
class Detection:
    track_id: int
    sku: str
    confidence: float
    box: tuple[float, float, float, float]
    color_sku: str | None = None


@dataclass
class BoxState:
    uid: int
    tracker_id: int | None
    box: tuple
    last_seen: float
    observations: deque = field(default_factory=deque)
    sku: str = ""
    state: str = "approaching"
    counted: bool = False
    stable_frames: int = 0
    stable_since: float = 0
    exit_frames: int = 0
    exit_since: float = 0
    anchor: tuple = (0, 0)
    warned: bool = False
    placed_at: float = -1.0
    covered_by: int | None = None
    seen_outside: bool = False
    observed_motion: bool = False
    deposited_box: tuple | None = None
    concurrent_ids: set[int] = field(default_factory=set)
    identity_review_sent: bool = False


def center(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def support_point(box):
    """Visible bottom center: partial coverage of the top must not imply motion."""
    return ((box[0] + box[2]) / 2, box[3])


def clipped_outward(previous, current):
    """A laterally clipped box is still moving out when its inner edge advances."""
    return (
        current[2] >= .995 and current[0] > previous[0] + .005
        or current[0] <= .005 and current[2] < previous[2] - .005
    )


class EventCounter:
    def __init__(self, roi, config=None):
        self.roi = np.asarray(roi, np.float32)
        self.config = DEFAULTS | (config or {})
        self.boxes: dict[int, BoxState] = {}
        self.aliases: dict[int, int] = {}
        self.next_id = 1
        self.last_time = -1.0
        self.track_paths = {}
        self.visible_confirmed = {}

    def in_load_zone(self, box):
        x1, y1, x2, y2 = box
        footprint = np.asarray([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32)
        area = max((x2 - x1) * (y2 - y1), 1e-9)
        overlap, _ = cv2.intersectConvexConvex(self.roi, footprint)
        # Bottom center models the support/contact point; overlap admits elevated stacks.
        contact = cv2.pointPolygonTest(self.roi, ((x1 + x2) / 2, y2), False) >= 0
        return contact or overlap / area >= self.config["roi_overlap"]

    def covering_box(self, obj, timestamp):
        """Explain a disappearance only using a later deposited, currently seen box.

        Coverage is measured in the image plane, not inferred physical geometry.
        Unknown disappearance still requests review; inventory is never removed.
        """
        x1, y1, x2, y2 = obj.deposited_box or obj.box
        area = max((x2 - x1) * (y2 - y1), 1e-9)
        options = []
        for other in self.boxes.values():
            if (
                other.uid == obj.uid
                or not other.counted
                or other.state == "removed"
                or other.placed_at <= obj.placed_at
                or other.last_seen != timestamp
            ):
                continue
            a, b, c, d = other.deposited_box or other.box
            covered = (
                max(0, min(x2, c) - max(x1, a)) * max(0, min(y2, d) - max(y1, b)) / area
            )
            if covered >= self.config["coverage_ratio"]:
                options.append((covered, other.uid))
        return max(options) if options else None

    def reappearance_candidates(self, pending, det, timestamp, present_ids, used):
        if pending.seen_outside:
            return []

        x1, y1, x2, y2 = det.box
        area = (x2 - x1) * (y2 - y1)
        candidates = []
        for box in self.boxes.values():
            if (
                not box.counted
                or box.deposited_box is None
                or box.sku != det.sku
                or box.state not in ("deposited", "covered", "occluded")
                or box.uid in used
                or box.tracker_id in present_ids
                or box.uid in pending.concurrent_ids
                or timestamp - box.last_seen > self.config["reconcile_seconds"]
            ):
                continue
            a, b, c, d = box.deposited_box
            intersection = max(0, min(x2, c) - max(x1, a)) * max(0, min(y2, d) - max(y1, b))
            if intersection / max(min(area, (c - a) * (d - b)), 1e-9) >= 0.65:
                candidates.append(box)
        return candidates

    def recover_cross_class_switch(self, detections, present_ids, timestamp):
        """Recover an incoming box when ByteTrack reuses an older box's ID."""
        for det in detections:
            previous = self.boxes.get(self.aliases.get(det.track_id))
            if (
                previous is None or not previous.counted or previous.state == "removed"
                or previous.sku == det.sku or not self.in_load_zone(det.box)
            ):
                continue
            point = center(det.box)
            distance_limit = min(
                self.config["reconcile_distance"],
                math.dist(center(previous.deposited_box or previous.box), point),
            )
            matches = [
                box for box in self.boxes.values()
                if not box.counted and box.seen_outside and box.sku == det.sku
                and box.tracker_id not in present_ids
                and timestamp - box.last_seen <= self.config["confirmation_gap_seconds"]
                and math.dist(center(box.box), point) < distance_limit
            ]
            if len(matches) == 1:
                incoming = matches[0]
                self.aliases.pop(incoming.tracker_id, None)
                self.aliases[det.track_id] = incoming.uid
                incoming.tracker_id = det.track_id
                previous.tracker_id = None

    def update(self, detections: list[Detection], timestamp: float):
        if timestamp <= self.last_time:
            raise ValueError("Los fotogramas deben llegar con tiempo creciente.")
        self.last_time = timestamp
        self.visible_confirmed = {}
        cfg = self.config
        events = []
        # Duplicate same-class tracker boxes are not independent placements.
        # Prefer an established identity; retain distinct stacked boxes.
        deduplicated = []
        for det in sorted(
            detections,
            key=lambda d: (d.track_id in self.aliases, d.confidence),
            reverse=True,
        ):
            duplicate = False
            for other in deduplicated:
                if other.sku != det.sku:
                    continue
                a, b = det.box, other.box
                inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
                    0, min(a[3], b[3]) - max(a[1], b[1])
                )
                union = (
                    (a[2] - a[0]) * (a[3] - a[1])
                    + (b[2] - b[0]) * (b[3] - b[1])
                    - inter
                )
                if inter / max(union, 1e-9) >= 0.85:
                    duplicate = True
                    break
            if not duplicate:
                deduplicated.append(det)
        detections = deduplicated
        # Track the approach even when its weak observations cannot count a box.
        for det in detections:
            if det.confidence < 0.1:
                continue
            path = self.track_paths.setdefault(det.track_id, deque(maxlen=48))
            path.append(
                (timestamp, center(det.box), self.in_load_zone(det.box), det.sku)
            )
        self.track_paths = {
            k: v
            for k, v in self.track_paths.items()
            if timestamp - v[-1][0] <= cfg["reconcile_seconds"]
        }
        valid = [d for d in detections if d.confidence >= cfg["min_confidence"]]
        present_ids = {d.track_id for d in valid}
        self.recover_cross_class_switch(valid, present_ids, timestamp)
        used = set()
        for det in valid:
            inside = self.in_load_zone(det.box)
            uid = self.aliases.get(det.track_id)
            obj = self.boxes.get(uid)
            if obj is not None and obj.uid in used:
                continue
            if obj is not None and obj.state == "removed":
                if not inside:
                    continue
                # A removed box can be put back; reuse its physical identity but
                # require a fresh full placement confirmation.
                obj.counted = False
                obj.state = "pending"
                obj.stable_frames = 0
                obj.stable_since = timestamp
                obj.anchor = support_point(det.box)
                obj.exit_frames = 0
                obj.warned = False
                obj.covered_by = None
            if obj is None:
                candidates = [
                    b
                    for b in self.boxes.values()
                    if b.uid not in used
                    and b.tracker_id not in present_ids
                    and b.state != "removed"
                    and (b.sku == det.sku or not b.sku)
                    and timestamp - b.last_seen <= cfg["reconcile_seconds"]
                    and math.dist(center(b.box), center(det.box))
                    < cfg["reconcile_distance"]
                ]
                # A counted, long-hidden nearby object can also be the same box: review.
                stale = [
                    b
                    for b in self.boxes.values()
                    if b.counted
                    and b.state != "removed"
                    and b.tracker_id not in present_ids
                    and b.uid not in used
                    and b.sku == det.sku
                    and math.dist(center(b.box), center(det.box))
                    < cfg["reconcile_distance"]
                ]
                if len(candidates) == 1:
                    obj = candidates[0]
                    self.aliases.pop(obj.tracker_id, None)
                    obj.tracker_id = det.track_id
                    self.aliases[det.track_id] = obj.uid
                elif stale or (
                    len(candidates) > 1 and (inside or any(b.counted for b in candidates))
                ):
                    events.append(
                        dict(
                            kind="uncertain",
                            sku=det.sku,
                            box_id=f"track-{det.track_id}",
                            time=timestamp,
                            reason="Cambio de identidad ambiguo; conteo suspendido para esta detección.",
                        )
                    )
                    continue
                else:
                    # Several uncounted shelf tracks can match the new ID. Keep
                    # its approach history without raising an inventory alert.
                    obj = BoxState(
                        self.next_id,
                        det.track_id,
                        det.box,
                        timestamp,
                        stable_since=timestamp,
                        anchor=support_point(det.box),
                    )
                    path = [
                        p
                        for p in self.track_paths.get(det.track_id, [])
                        if p[3] == det.sku
                    ]
                    obj.seen_outside = any(not p[2] for p in path)
                    obj.observed_motion = any(
                        math.dist(p[1], center(det.box)) > cfg["stability_distance"]
                        for p in path
                    )
                    self.boxes[obj.uid] = obj
                    self.aliases[det.track_id] = obj.uid
                    self.next_id += 1
            if not obj.counted:
                obj.concurrent_ids.update(
                    b.uid
                    for b in self.boxes.values()
                    if b.counted and b.sku == det.sku and b.tracker_id in present_ids
                )
                if inside and obj.state == "pending":
                    candidates = self.reappearance_candidates(obj, det, timestamp, present_ids, used)
                    if len(candidates) == 1:
                        previous = candidates[0]
                        self.aliases.pop(previous.tracker_id, None)
                        self.aliases[det.track_id] = previous.uid
                        previous.tracker_id = det.track_id
                        del self.boxes[obj.uid]
                        obj = previous
                    elif candidates or (obj.identity_review_sent and not obj.seen_outside):
                        if not obj.identity_review_sent:
                            events.append(dict(
                                kind="uncertain",
                                sku=det.sku,
                                box_id=obj.uid,
                                time=timestamp,
                                reason="Reaparición compatible con varias cajas ya contadas.",
                            ))
                            obj.identity_review_sent = True
                        obj.stable_frames = 0
                        obj.stable_since = timestamp
                        obj.last_seen = timestamp
                        continue
            used.add(obj.uid)
            gap = timestamp - obj.last_seen
            support = 1.15 if det.color_sku == det.sku else 1.0
            obj.observations.append((timestamp, det.sku, det.confidence * support))
            while (
                obj.observations
                and timestamp - obj.observations[0][0] > cfg["class_vote_seconds"]
            ):
                obj.observations.popleft()
            votes = Counter()
            for _, sku, vote in obj.observations:
                votes[sku] += vote
            voted, weight = votes.most_common(1)[0]
            consistent = weight / sum(votes.values()) >= cfg["class_vote_ratio"]
            if not obj.counted:
                obj.sku = voted
            elif voted != obj.sku and not obj.warned:
                events.append(
                    dict(
                        kind="uncertain",
                        sku=obj.sku,
                        box_id=obj.uid,
                        time=timestamp,
                        reason="Clasificación de producto inconsistente.",
                    )
                )
                obj.warned = True
            obj.seen_outside |= not inside
            if (
                obj.counted
                and obj.state in ("covered", "occluded")
                and det.sku == obj.sku
                and (obj.covered_by is not None or obj.warned)
            ):
                events.append(
                    dict(
                        kind="uncovered",
                        sku=obj.sku,
                        box_id=obj.uid,
                        time=timestamp,
                        message="La caja vuelve a verse; sigue contada una sola vez.",
                    )
                )
                obj.covered_by = None
                obj.warned = False
            if gap > cfg["confirmation_gap_seconds"]:
                obj.stable_frames = 0
                obj.stable_since = timestamp
                obj.exit_frames = 0
            if inside:
                obj.exit_frames = 0
                if math.dist(obj.anchor, support_point(det.box)) > cfg["stability_distance"]:
                    obj.observed_motion = True
                    obj.anchor = support_point(det.box)
                    obj.stable_frames = 0
                    obj.stable_since = timestamp
                obj.stable_frames += 1
                if obj.counted:
                    obj.state = "deposited"
                    # After an observed repositioning, retain the new settled pose.
                    # Merely seeing a smaller exposed fragment must not erase the
                    # known extent of a box now partly covered by another one.
                    if (
                        obj.deposited_box is not None
                        and obj.stable_frames >= cfg["confirm_frames"]
                        and timestamp - obj.stable_since >= cfg["confirm_seconds"]
                        and math.dist(center(obj.deposited_box), center(det.box))
                        > cfg["reconcile_distance"]
                    ):
                        obj.deposited_box = det.box
                else:
                    obj.state = "pending"
                    if (
                        consistent
                        and obj.stable_frames >= cfg["confirm_frames"]
                        and timestamp - obj.stable_since >= cfg["confirm_seconds"]
                    ):
                        obj.counted = True
                        obj.placed_at = timestamp
                        obj.deposited_box = det.box
                        obj.state = "deposited"
                        events.append(
                            dict(
                                kind="placed",
                                evidence="entry_then_settled"
                                if obj.seen_outside or obj.observed_motion
                                else "stationary_in_zone",
                                sku=obj.sku,
                                box_id=obj.uid,
                                time=timestamp,
                            )
                        )
            else:
                obj.stable_frames = 0
                obj.stable_since = timestamp
                obj.anchor = support_point(det.box)
                if obj.counted:
                    if not obj.exit_frames:
                        obj.exit_since = timestamp
                    obj.exit_frames += 1
                    obj.state = "moving"
                    duration = timestamp - obj.exit_since
                    observed_edge_exit = (
                        duration >= cfg["exit_seconds"] / 2
                        and clipped_outward(obj.box, det.box)
                    )
                    if (
                        obj.exit_frames >= cfg["exit_frames"]
                        and (duration >= cfg["exit_seconds"] or observed_edge_exit)
                    ):
                        obj.state = "removed"
                        events.append(
                            dict(
                                kind="removed",
                                sku=obj.sku,
                                box_id=obj.uid,
                                time=timestamp,
                            )
                        )
                else:
                    obj.state = "outside"
            obj.last_seen = timestamp
            obj.box = det.box
            if obj.state == "deposited" and consistent and voted == det.sku == obj.sku:
                self.visible_confirmed[obj.uid] = det.box
        for obj in self.boxes.values():
            if obj.uid not in used and obj.state != "removed":
                obj.exit_frames = (
                    0  # Missing frames cannot confirm a continuous outward trajectory.
                )
                if timestamp - obj.last_seen > cfg["confirmation_gap_seconds"]:
                    obj.stable_frames = 0
                    obj.stable_since = timestamp
                if obj.counted:
                    cover = self.covering_box(obj, timestamp)
                    if cover:
                        _, covering_uid = cover
                        if obj.covered_by != covering_uid:
                            events.append(
                                dict(
                                    kind="covered",
                                    sku=obj.sku,
                                    box_id=obj.uid,
                                    time=timestamp,
                                    covering_box_id=covering_uid,
                                    coverage=round(cover[0], 3),
                                    message="Otra caja tapa esta caja ya colocada; se mantiene contada.",
                                )
                            )
                        obj.covered_by = covering_uid
                        obj.state = "covered"
                    else:
                        obj.state = "occluded"
                        if (
                            timestamp - obj.last_seen > cfg["occlusion_seconds"]
                            and not obj.warned
                        ):
                            obj.warned = True
                            events.append(
                                dict(
                                    kind="uncertain",
                                    sku=obj.sku,
                                    box_id=obj.uid,
                                    time=timestamp,
                                    reason_code="missing",
                                    reason="La caja ha dejado de verse y no se puede explicar con otra caja delante. Se mantiene contada.",
                                )
                            )

        return events

    def closing_events(self, timestamp):
        """Flag unresolved departures even when the video ends before the timeout."""
        return [
            dict(kind="uncertain", sku=box.sku, box_id=box.uid, time=timestamp,
                 reason_code="missing",
                 reason="La caja dejó de verse o seguía saliendo al cerrar el pedido.")
            for box in self.boxes.values()
            if box.counted and box.state in ("occluded", "moving")
        ]
