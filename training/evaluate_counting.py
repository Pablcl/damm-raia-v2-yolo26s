"""Match known video events by kind, SKU and time. No detection metrics fabricated."""

import argparse
from collections import Counter
import json
from pathlib import Path


def evaluate(truth, predicted, tolerance=1.0):
    truth_events = truth["events"]
    pred_events = [e for e in predicted["events"] if e["kind"] in ("placed", "removed")]
    used = set()
    missed = []
    matched = 0
    for expected in truth_events:
        options = [
            (abs(e["time"] - expected["time"]), i)
            for i, e in enumerate(pred_events)
            if i not in used
            and e["kind"] == expected["kind"]
            and e["sku"] == expected["sku"]
            and abs(e["time"] - expected["time"]) <= tolerance
        ]
        if options:
            _, index = min(options)
            used.add(index)
            matched += 1
        else:
            missed.append(expected)
    extra = [e for i, e in enumerate(pred_events) if i not in used]
    double = sum(
        any(
            e["kind"] == t["kind"]
            and e["sku"] == t["sku"]
            and abs(e["time"] - t["time"]) <= tolerance
            for t in truth_events
        )
        for e in extra
    )

    def inventory(events):
        total = Counter()
        for e in events:
            total[e["sku"]] += 1 if e["kind"] == "placed" else -1
        return total

    expected_inv, actual_inv = inventory(truth_events), inventory(pred_events)
    errors = {
        sku: actual_inv[sku] - expected_inv[sku]
        for sku in expected_inv.keys() | actual_inv.keys()
    }
    true_alerts = truth.get("alerts", [])
    pred_alerts = predicted.get("alerts", [])
    used_alerts = set()
    false_alerts = 0
    for actual in pred_alerts:
        options = [
            i
            for i, t in enumerate(true_alerts)
            if i not in used_alerts
            and actual["kind"] == t["kind"]
            and actual.get("sku") == t.get("sku")
            and abs(actual["time"] - t["time"]) <= tolerance
        ]
        if options:
            used_alerts.add(options[0])
        else:
            false_alerts += 1
    return dict(
        matched_events=matched,
        missed_placements=sum(e["kind"] == "placed" for e in missed),
        missed_removals=sum(e["kind"] == "removed" for e in missed),
        extra_events=len(extra),
        possible_double_counts=double,
        final_count_error_by_sku=errors,
        total_absolute_count_error=sum(abs(n) for n in errors.values()),
        false_alerts=false_alerts,
        missed_alerts=len(true_alerts) - len(used_alerts),
        tolerance_seconds=tolerance,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--truth", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--tolerance", type=float, default=1)
    args = p.parse_args()
    print(
        json.dumps(
            evaluate(
                json.loads(args.truth.read_text(encoding="utf-8")),
                json.loads(args.report.read_text(encoding="utf-8")),
                args.tolerance,
            ),
            indent=2,
        )
    )
