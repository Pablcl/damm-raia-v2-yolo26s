"""Event ledger independent of detector and video; future voice events call confirm()."""

from collections import Counter
from .orders import Order, PRODUCTS


class Verification:
    def __init__(self, order: Order, auto_advance=False, check_sequence=True):
        self.order = order
        self.auto_advance = auto_advance
        self.check_sequence = check_sequence
        self.current = 0
        self.confirmed = set()
        self.stock = {}  # Physical box -> (SKU, assigned picking line).
        self.events = []
        self.alerts = []
        self.finalized = False
        self.reviewed = set()
        self.expected = Counter()
        for item in order.items:
            self.expected[item.sku] += item.quantity

    def alert(
        self, key, kind, message, time, sku="", line=None, expected=None, detected=None
    ):
        existing = next(
            (a for a in self.alerts if a["key"] == key and a["status"] == "activa"),
            None,
        )
        if existing:
            existing["detected"] = detected
            existing["message"] = message
            return
        item = (
            self.order.items[line]
            if line is not None and line < len(self.order.items)
            else None
        )
        self.alerts.append(
            dict(
                id=len(self.alerts) + 1,
                key=key,
                kind=kind,
                message=message,
                time=time,
                sku=sku,
                product=PRODUCTS.get(sku, {}).get("product", sku),
                picking_location=item.picking_location if item else None,
                line_index=line,
                expected=expected,
                detected=detected,
                status="activa",
            )
        )

    def resolve(self, key, time):
        for alert in self.alerts:
            if alert["key"] == key and alert["status"] == "activa":
                alert.update(status="resuelta", resolved_at=time)
                self.events.append(
                    dict(kind="alert_resolved", time=time, message=alert["message"])
                )

    def apply(self, event):
        event = dict(event)
        kind, sku, box, time = (event.get(k) for k in ("kind", "sku", "box_id", "time"))
        if kind == "placed":
            if box in self.stock:
                return
            line = (
                self.current
                if self.check_sequence and self.current < len(self.order.items)
                else None
            )
            self.stock[box] = (sku, line)
            if line is not None and sku != self.order.items[line].sku:
                self.alert(
                    f"wrong:{box}",
                    "wrong_product",
                    f"Referencia incorrecta: {PRODUCTS.get(sku, {}).get('product', sku)}; se esperaba {self.order.items[line].product}.",
                    time,
                    sku,
                    line,
                    self.order.items[line].quantity,
                    1,
                )
            if sku not in self.expected:
                self.alert(
                    f"unknown:{sku}",
                    "unexpected_product",
                    "Producto no incluido en el pedido.",
                    time,
                    sku,
                )
        elif kind == "removed":
            if box not in self.stock:
                self.alert(
                    f"removal:{box}",
                    "uncertain",
                    "Retirada sin colocación confirmada.",
                    time,
                    sku,
                )
            else:
                sku, _ = self.stock.pop(box)
                event["sku"] = sku
                self.resolve(f"wrong:{box}", time)
                self.alert(
                    f"removed:{box}",
                    "removal",
                    "Caja retirada del palé; revisar la corrección.",
                    time,
                    sku,
                )
        elif kind == "uncovered":
            self.resolve(f"uncertain:{box}:missing", time)
        elif kind == "uncertain":
            self.alert(
                f"uncertain:{box}:{event.get('reason_code', 'unknown')}",
                "uncertain",
                event.get("reason", "Se requiere revisión."),
                time,
                sku,
            )
        self.events.append(event)
        self.reconcile(time)
        if (
            self.check_sequence
            and self.auto_advance
            and kind == "placed"
            and self.current < len(self.order.items)
        ):
            item = self.order.items[self.current]
            if self.line_quantity(self.current) >= item.quantity:
                self.confirm(time, inferred=True)

    def line_quantity(self, index):
        item = self.order.items[index]
        if not self.check_sequence:
            total = sum(sku == item.sku for sku, _ in self.stock.values())
            earlier = sum(
                i.quantity for i in self.order.items[:index] if i.sku == item.sku
            )
            remaining = max(0, total - earlier)
            return (
                min(item.quantity, remaining)
                if any(i.sku == item.sku for i in self.order.items[index + 1 :])
                else remaining
            )
        return sum(
            sku == item.sku and line == index for sku, line in self.stock.values()
        )

    def reconcile(self, time):
        inv = Counter(sku for sku, _ in self.stock.values())
        for sku, expected in self.expected.items():
            if inv[sku] > expected:
                self.alert(
                    f"excess:{sku}",
                    "excess",
                    f"Exceso acumulado: {inv[sku]} de {expected} cajas.",
                    time,
                    sku,
                    expected=expected,
                    detected=inv[sku],
                )
            else:
                self.resolve(f"excess:{sku}", time)
            if self.finalized and inv[sku] < expected:
                self.alert(
                    f"final:{sku}",
                    "shortage",
                    "Cantidad insuficiente al finalizar el pedido.",
                    time,
                    sku,
                    expected=expected,
                    detected=inv[sku],
                )
            else:
                self.resolve(f"final:{sku}", time)
        for sku in set(s for s, _ in self.stock.values()) | {
            a["sku"] for a in self.alerts
        }:
            if not inv[sku]:
                self.resolve(f"unknown:{sku}", time)
        for index, item in enumerate(self.order.items) if self.check_sequence else []:
            quantity = self.line_quantity(index)
            if quantity > item.quantity:
                self.alert(
                    f"line-excess:{index}",
                    "excess",
                    f"Exceso en recogida {item.sequence}: {quantity} de {item.quantity}.",
                    time,
                    item.sku,
                    index,
                    item.quantity,
                    quantity,
                )
            else:
                self.resolve(f"line-excess:{index}", time)
            if (index in self.confirmed or self.finalized) and quantity < item.quantity:
                self.alert(
                    f"short:{index}",
                    "shortage",
                    f"Cantidad insuficiente en recogida {item.sequence}.",
                    time,
                    item.sku,
                    index,
                    item.quantity,
                    quantity,
                )
            else:
                self.resolve(f"short:{index}", time)
        # Retirada is an informational historical event; resolve once total stock is restored.
        for alert in self.alerts:
            if alert["kind"] == "removal" and inv[alert["sku"]] == self.expected.get(
                alert["sku"], -1
            ):
                self.resolve(alert["key"], time)

    def confirm(self, time, inferred=False):
        if (
            not self.check_sequence
            or self.finalized
            or self.current >= len(self.order.items)
        ):
            return
        self.confirmed.add(self.current)
        self.events.append(
            dict(
                kind="picking_confirmed",
                time=time,
                line=self.current,
                message="Avance automático inferido"
                if inferred
                else "Recogida confirmada manualmente",
            )
        )
        self.current += 1
        self.reconcile(time)

    def finish(self, time):
        if self.finalized:
            return
        self.finalized = True
        self.reconcile(time)
        self.events.append(
            dict(kind="finished", time=time, message="Verificación finalizada")
        )

    def review(self, alert_id, time):
        alert = next(a for a in self.alerts if a["id"] == alert_id)
        if alert["kind"] not in ("uncertain", "removal"):
            raise ValueError(
                "Las discrepancias de cantidades se resuelven corrigiendo el inventario."
            )
        self.resolve(alert["key"], time)
        self.events.append(
            dict(
                kind="reviewed",
                time=time,
                message=f"Revisión manual de alerta {alert_id}; inventario sin modificar.",
            )
        )

    def snapshot(self):
        inv = Counter(sku for sku, _ in self.stock.values())
        rows = []
        for index, item in enumerate(self.order.items):
            q = self.line_quantity(index)
            status = (
                "Exceso"
                if q > item.quantity
                else "Correcto"
                if q == item.quantity
                else (
                    "Cantidad insuficiente"
                    if index in self.confirmed or self.finalized
                    else "En proceso"
                    if q
                    else "Pendiente"
                )
            )
            if any(
                a["kind"] == "wrong_product"
                and a.get("line_index") == index
                and a["status"] == "activa"
                for a in self.alerts
            ):
                status = "Referencia incorrecta"
            if any(
                a["kind"] == "uncertain"
                and a["sku"] == item.sku
                and a["status"] == "activa"
                for a in self.alerts
            ):
                status = "Requiere revisión"
            rows.append(
                item.model_dump()
                | dict(detected=q, difference=q - item.quantity, status=status)
            )
        active = [a for a in self.alerts if a["status"] == "activa"]
        differences = any(inv[s] != n for s, n in self.expected.items()) or any(
            s not in self.expected for s in inv
        )
        review = any(a["kind"] == "uncertain" for a in active)
        status = (
            "Pendiente de revisión"
            if review
            else (
                "Incorrecto"
                if differences or any(a["kind"] not in ("removal",) for a in active)
                else "Correcto"
            )
            if self.finalized
            else "En preparación"
        )
        correct = sum(min(inv[s], n) for s, n in self.expected.items())
        return dict(
            order=self.order.model_dump(),
            current=self.current,
            check_sequence=self.check_sequence,
            rows=rows,
            inventory=dict(inv),
            expected=dict(self.expected),
            alerts=self.alerts,
            events=self.events,
            total_expected=sum(self.expected.values()),
            total_detected=len(self.stock),
            preparation_progress=correct / sum(self.expected.values()),
            completed_products=sum(inv[s] == n for s, n in self.expected.items()),
            pending_products=sum(inv[s] < n for s, n in self.expected.items()),
            placed=sum(e["kind"] == "placed" for e in self.events),
            removed=sum(e["kind"] == "removed" for e in self.events),
            error_alerts=sum(a["kind"] not in ("uncertain", "removal") for a in active),
            review_alerts=sum(a["kind"] in ("uncertain", "removal") for a in active),
            active_alerts=len(active),
            resolved_alerts=len(self.alerts) - len(active),
            finalized=self.finalized,
            result=status,
            quantity_result=(
                "Cantidades correctas" if not differences else "Cantidades incorrectas"
            )
            if self.finalized
            else "Contando cajas",
        )
