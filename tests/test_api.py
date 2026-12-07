import io
import json
import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.orders import parse_order
from test_verification import order

client = TestClient(app)


def test_order_upload_and_bad_format():
    response = client.post(
        "/api/orders",
        files={
            "file": ("order.json", json.dumps(order().model_dump()), "application/json")
        },
    )
    assert response.status_code == 200
    assert response.json()["items"][0]["sequence"] == 1
    assert (
        client.post(
            "/api/orders", files={"file": ("order.pdf", b"invalid")}
        ).status_code
        == 422
    )


def test_real_start_requires_video_and_model():
    response = client.post(
        "/api/sessions",
        json={"order": order().model_dump(), "roi": [[0, 0], [1, 0], [1, 1], [0, 1]]},
    )
    assert response.status_code == 422


def test_invalid_roi_rejected():
    response = client.post(
        "/api/sessions",
        json={
            "order": order().model_dump(),
            "mode": "simulation",
            "roi": [[0, 0], [1, 1], [1, 0], [0, 1]],
        },
    )
    assert response.status_code == 422


def test_csv_and_xlsx_parse_same_order():
    from openpyxl import Workbook

    data = b"sequence,picking_location,sku,product,quantity\n1,A1,SKU-001,DAMM,3\n"
    csv_order = parse_order(data, "test.csv")
    book = Workbook()
    sheet = book.active
    sheet.append(["sequence", "picking_location", "sku", "product", "quantity"])
    sheet.append([1, "A1", "SKU-001", "DAMM", 3])
    buffer = io.BytesIO()
    book.save(buffer)
    assert parse_order(buffer.getvalue(), "test.xlsx") == csv_order


def test_bad_video_rejected():
    response = client.post("/api/videos", files={"file": ("bad.mp4", b"not a video")})
    assert response.status_code == 422
