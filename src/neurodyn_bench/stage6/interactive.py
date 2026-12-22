"""Two paid active probes, then a single isolated solve on the sealed evidence."""
import json
from pathlib import Path

from ..stage2.bundle import LIMIT, digest
from ..stage2.evaluate import _record
from ..stage2.sandbox import Sandbox, image_id
from .scoring import _check_interview, _test_gateway, _valid_declaration


def begin(path: Path, identity: str) -> None:
    """Bind an unused active case to the public run commitment before any probe."""
    gateway = _test_gateway(path)
    _check_interview(gateway, identity)
    ledger = gateway.ledger
    with ledger.transaction() as conn:
        if (conn.execute("SELECT 1 FROM events").fetchone()
                or conn.execute("SELECT 1 FROM fixed WHERE submission IS NOT NULL").fetchone()):
            raise ValueError("instance already used")
        ledger.record(conn, "interview", detail=identity)


def _pending(gateway, conn):
    rows = conn.execute("SELECT result, charged, protocol, detail FROM events ORDER BY seq").fetchall()
    if not rows or rows[0][:3] != ("interview", 0, ""):
        raise ValueError("missing interview")
    identity = json.loads(rows[0][3])
    _check_interview(gateway, identity)
    bought = gateway.ledger.paid(conn)
    if (rows[1:] != [("charged", 1, key, "null") for key in bought]
            or not set(bought) <= set(gateway.spec["menu"])
            or conn.execute("SELECT 1 FROM fixed WHERE submission IS NOT NULL").fetchone()):
        raise ValueError("interview already consumed or invalid")
    return identity, bought


def buy(path: Path, key: str) -> dict:
    """The gateway alone validates, charges and returns each requested reading."""
    gateway = _test_gateway(path)
    with gateway.ledger.transaction() as conn:
        _, bought = _pending(gateway, conn)
        if len(bought) >= gateway.budget["units"]:
            raise ValueError("exhausted")
    return gateway.query(key)


def execute(path: Path, source: str, image: str) -> str:
    """Freeze one submission. Reconstruct paid inputs only from the trusted ledger."""
    gateway = _test_gateway(path)
    ledger = gateway.ledger
    if not isinstance(source, str) or len(source.encode()) > LIMIT:
        raise ValueError("invalid submission")
    with ledger.transaction() as conn:
        identity, bought = _pending(gateway, conn)
        if len(bought) != 2 or frozenset(bought) not in gateway.allowed_pairs:
            raise ValueError("complete active pair required")
        if image_id(image) != image:
            raise ValueError("worker image changed")
        ledger.record(conn, "started", detail=digest(source))

    purchases = [{"protocol": k, "reading": gateway.spec["menu"][k]["reading"]} for k in bought]
    box = Sandbox(gateway.budget["solve_s"], image=image)
    try:
        decision, = box.call(source, "solve", [{"public": gateway.files, "purchases": purchases}])
        if not _valid_declaration(decision):
            raise ValueError("invalid declaration")
        submission = dict(interview=identity, source=source, decision=decision, image=box.image,
                          starter_hash=digest(gateway.files["starter_model.py"]))
        return digest(ledger.freeze(submission, expected=bought))
    finally:
        _record(gateway, "solve", box)
