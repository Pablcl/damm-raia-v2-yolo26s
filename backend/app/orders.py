"""One validated order representation for every supported input format."""

import csv
import io
import json
from pathlib import Path
from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parents[2]
CATALOG = json.loads((Path(__file__).parent / "config/products.json").read_text())
PRODUCTS = {p["sku"]: p for p in CATALOG}


class OrderItem(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    sequence: int = Field(gt=0, strict=True)
    picking_location: str = Field(min_length=1, max_length=100)
    sku: str = Field(min_length=1)
    product: str = Field(min_length=1)
    quantity: int = Field(gt=0, le=10000, strict=True)


class Order(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order_id: str = Field(min_length=1, max_length=150)
    items: list[OrderItem] = Field(min_length=1, max_length=1000)

    @model_validator(mode="after")
    def check_items(self):
        sequence = [i.sequence for i in self.items]
        if sequence != sorted(set(sequence)):
            raise ValueError(
                "Las secuencias deben ser únicas y crecientes; no se reordena el pedido."
            )
        for item in self.items:
            if item.sku not in PRODUCTS:
                raise ValueError(
                    f"SKU desconocido: {item.sku}. Actualiza config/products.json."
                )
            if PRODUCTS[item.sku]["product"].casefold() != item.product.casefold():
                raise ValueError(f"Producto incompatible con el SKU {item.sku}.")
        return self


def parse_order(data: bytes, filename: str) -> Order:
    suffix = Path(filename).suffix.lower()
    if suffix == ".json":
        return Order.model_validate_json(data)
    if suffix == ".xlsx":
        from openpyxl import load_workbook

        book = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
        rows = list(book.active.values)
        book.close()
        if not rows:
            raise ValueError("Excel vacío.")
        records = [
            dict(zip(rows[0], row))
            for row in rows[1:]
            if any(v is not None for v in row)
        ]
    elif suffix in (".csv", ".txt"):
        text = data.decode("utf-8-sig")
        dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t")
        records = list(csv.DictReader(io.StringIO(text), dialect=dialect))
    else:
        raise ValueError(
            "Formato admitido: JSON, CSV, XLSX o TXT delimitado. PDF no admitido."
        )
    for row in records:
        for key in ("sequence", "quantity"):
            value = row.get(key)
            if isinstance(value, bool) or str(value).strip() != str(int(value)):
                raise ValueError(f"{key} debe ser un entero positivo.")
            row[key] = int(value)
    return Order.model_validate({"order_id": Path(filename).stem, "items": records})
