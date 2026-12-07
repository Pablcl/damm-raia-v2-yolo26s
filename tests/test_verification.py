import pytest
from app.orders import Order
from app.verification import Verification


def order(items=None):
    return Order.model_validate(
        {
            "order_id": "TEST",
            "items": items
            or [
                {
                    "sequence": 1,
                    "picking_location": "A1",
                    "sku": "SKU-001",
                    "product": "DAMM",
                    "quantity": 3,
                },
                {
                    "sequence": 2,
                    "picking_location": "A2",
                    "sku": "SKU-002",
                    "product": "TURIA",
                    "quantity": 2,
                },
            ],
        }
    )


def event(v, kind, sku="SKU-001", box=1, time=1):
    v.apply(dict(kind=kind, sku=sku, box_id=box, time=time))


def active(v, kind):
    return [a for a in v.alerts if a["kind"] == kind and a["status"] == "activa"]


def test_correct_order():
    v = Verification(order())
    for i in range(3):
        event(v, "placed", box=i)
    v.confirm(4)
    for i in range(2):
        event(v, "placed", "SKU-002", box=i + 10)
    v.confirm(7)
    v.finish(8)
    assert v.snapshot()["result"] == "Correcto"


def test_wrong_product_and_correction():
    v = Verification(order())
    event(v, "placed", "SKU-002")
    assert active(v, "wrong_product")
    event(v, "removed", "SKU-002")
    assert not active(v, "wrong_product")
    assert any(a["status"] == "resuelta" for a in v.alerts)


def test_excess_and_removal_resolves():
    v = Verification(order())
    for i in range(4):
        event(v, "placed", box=i)
    assert active(v, "excess")
    event(v, "removed", box=3)
    assert not active(v, "excess")
    assert v.snapshot()["total_detected"] == 3


def test_pending_is_not_shortage_until_confirmation():
    v = Verification(order())
    event(v, "placed")
    assert not active(v, "shortage")
    assert v.snapshot()["rows"][0]["status"] == "En proceso"
    v.confirm(2)
    assert active(v, "shortage")


def test_removal_recorded():
    v = Verification(order())
    event(v, "placed")
    event(v, "removed")
    assert v.snapshot()["removed"] == 1
    assert v.snapshot()["total_detected"] == 0


def test_duplicate_physical_box_not_counted_twice():
    v = Verification(order())
    event(v, "placed")
    event(v, "placed")
    assert v.snapshot()["total_detected"] == 1


def test_same_sku_on_multiple_lines():
    items = [
        {
            "sequence": i,
            "picking_location": f"A{i}",
            "sku": "SKU-001",
            "product": "DAMM",
            "quantity": 1,
        }
        for i in (1, 2)
    ]
    v = Verification(order(items))
    event(v, "placed", box=1)
    v.confirm(2)
    assert v.snapshot()["rows"][1]["detected"] == 0
    event(v, "placed", box=2)
    assert [r["detected"] for r in v.snapshot()["rows"]] == [1, 1]
    event(v, "removed", box=1)
    assert [r["detected"] for r in v.snapshot()["rows"]] == [0, 1]


def test_line_excess_even_if_total_sku_not_exceeded():
    items = [
        {
            "sequence": i,
            "picking_location": f"A{i}",
            "sku": "SKU-001",
            "product": "DAMM",
            "quantity": 1,
        }
        for i in (1, 2)
    ]
    v = Verification(order(items))
    event(v, "placed", box=1)
    event(v, "placed", box=2)
    assert active(v, "excess")


def test_final_discrepancies():
    v = Verification(order())
    v.finish(1)
    assert active(v, "shortage") and v.snapshot()["result"] == "Incorrecto"


def test_uncertainty_requires_review():
    v = Verification(order())
    event(v, "uncertain")
    v.finish(2)
    assert v.snapshot()["result"] == "Pendiente de revisión"
    v.review(v.alerts[0]["id"], 3)
    assert not active(v, "uncertain")


def test_automatic_advance_is_explicitly_inferred():
    v = Verification(order(), auto_advance=True)
    for i in range(3):
        event(v, "placed", box=i)
    assert v.current == 1
    assert "inferido" in v.events[-1]["message"]


def test_alert_deduplication():
    v = Verification(order())
    for i in range(5):
        event(v, "placed", box=i)
    assert len([a for a in active(v, "excess") if a["key"] == "excess:SKU-001"]) == 1


def test_unknown_sku_rejected_and_order_not_reordered():
    data = order().model_dump()
    data["items"][0]["sku"] = "UNKNOWN"
    with pytest.raises(ValueError):
        Order.model_validate(data)
    data = order().model_dump()
    data["items"].reverse()
    with pytest.raises(ValueError):
        Order.model_validate(data)


def test_quantity_validation_accepts_interleaved_products_without_confirmation():
    from pathlib import Path

    sample = Order.model_validate_json(
        (Path(__file__).parents[1] / "examples/order.json").read_text()
    )
    v = Verification(sample, check_sequence=False)
    for i, sku in enumerate(["SKU-001", "SKU-002", "SKU-003"] * 2):
        event(v, "placed", sku, box=i, time=i)
    v.finish(7)
    snap = v.snapshot()
    assert snap["result"] == "Correcto"
    assert [r["detected"] for r in snap["rows"]] == [2, 2, 2]
    assert snap["error_alerts"] == 0
    assert not v.confirmed


def test_quantity_shortage_is_one_alert_and_rows_match_inventory():
    v = Verification(order(), check_sequence=False)
    event(v, "placed", "SKU-002", box=1)
    v.finish(2)
    snap = v.snapshot()
    assert [r["detected"] for r in snap["rows"]] == [0, 1]
    assert len(active(v, "shortage")) == 2  # One per SKU, no duplicated line shortages.
    assert not active(v, "wrong_product")


def test_quantity_mode_preserves_unknown_excess_removal_and_review():
    v = Verification(order(), check_sequence=False)
    for i in range(4):
        event(v, "placed", box=i)
    assert active(v, "excess")
    event(v, "removed", box=3)
    assert not active(v, "excess")
    event(v, "placed", "SKU-003", box=10)
    assert active(v, "unexpected_product")
    event(v, "uncertain", box=0)
    snap = v.snapshot()
    assert snap["error_alerts"] == 1
    assert snap["review_alerts"] >= 1


def test_quantity_mode_repeated_sku_does_not_duplicate_stock():
    items = [
        dict(
            sequence=i,
            picking_location=f"A{i}",
            sku="SKU-001",
            product="DAMM",
            quantity=1,
        )
        for i in (1, 2)
    ]
    v = Verification(order(items), check_sequence=False)
    event(v, "placed", box=1)
    assert [r["detected"] for r in v.snapshot()["rows"]] == [1, 0]
    event(v, "placed", box=2)
    v.finish(3)
    assert [r["detected"] for r in v.snapshot()["rows"]] == [1, 1]
    assert v.snapshot()["result"] == "Correcto"


def test_explained_cover_is_not_an_error_and_reappearance_resolves_missing_only():
    v = Verification(order(), check_sequence=False)
    event(v, "placed", box=1)
    v.apply(dict(kind="covered", sku="SKU-001", box_id=1, time=2, covering_box_id=2))
    assert v.snapshot()["review_alerts"] == 0
    v.apply(
        dict(kind="uncertain", reason_code="missing", sku="SKU-001", box_id=1, time=3)
    )
    v.apply(
        dict(
            kind="uncertain",
            reason_code="class_conflict",
            sku="SKU-001",
            box_id=1,
            time=3,
        )
    )
    v.apply(dict(kind="uncovered", sku="SKU-001", box_id=1, time=4))
    assert v.snapshot()["review_alerts"] == 1
    assert [a for a in v.alerts if a["status"] == "activa"][0]["key"].endswith(
        "class_conflict"
    )
    assert v.snapshot()["total_detected"] == 1
