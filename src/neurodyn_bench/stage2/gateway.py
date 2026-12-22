"""Evaluator-owned SQLite ledger. Only the host can open the database."""
from contextlib import contextmanager
from itertools import combinations
import json
from pathlib import Path
import sqlite3
import time

from .bundle import digest, encode, load


def _allowed_pairs(files, menu):
    """Validate the optional crossed contract before creating or charging a ledger."""
    task = json.loads(files["task.yaml"])
    raw = files["simulator_config.yaml"]
    contract = task.get("evidence_contract")
    crossed = contract in ("crossed", "pv_crossed")
    if not crossed and "paid_pair_policy" not in raw and "allowed_pairs" not in raw:
        return None
    config = json.loads(raw)
    if not crossed or not isinstance(config, dict):
        raise ValueError("inconsistent pair policy")
    if not menu:
        if "paid_pair_policy" in config or "allowed_pairs" in config:
            raise ValueError("unexpected direct pair policy")
        return None
    channels = ("E", "PV", "SOM")
    labels = {k + sign for k in channels for sign in ("+", "-")}
    expected = {frozenset((a, b)) for a, b in combinations(labels, 2) if a[:-1] != b[:-1]}
    policy = "distinct_channels"
    if contract == "pv_crossed":
        expected = {p for p in expected if p.intersection({"PV+", "PV-"})}
        policy = "pv_distinct"
    pairs = config.get("allowed_pairs")
    if (set(menu) != labels or config.get("paid_pair_policy") != policy
            or not isinstance(pairs, list) or len(pairs) != len(expected)
            or not all(isinstance(p, list) and len(p) == 2
                       and all(isinstance(k, str) for k in p) for p in pairs)
            or {frozenset(p) for p in pairs} != expected):
        raise ValueError("invalid distinct-channel pair policy")
    steps = config.get("steps")
    for k in labels:
        step = [0., 0., 0.]
        step[channels.index(k[:-1])] = .12 if k.endswith("+") else -.12
        if (not isinstance(steps, dict) or steps.get(k) != step
                or menu[k]["input"].get("protocol", {}).get("step") != step):
            raise ValueError("pair policy stimulus mismatch")
    return frozenset(expected)


class BudgetLedger:
    def __init__(self, db, units, identity):
        self.db = db
        self.units = units
        with self.transaction() as c:
            c.execute("CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY, "
                      "time_ns INTEGER, result TEXT, protocol TEXT, charged INTEGER, detail TEXT)")
            c.execute("CREATE TABLE IF NOT EXISTS fixed(id INTEGER PRIMARY KEY CHECK(id=1), "
                      "identity TEXT, submission TEXT)")
            c.execute("INSERT OR IGNORE INTO fixed VALUES(1,?,NULL)", (identity,))
            if c.execute("SELECT identity FROM fixed").fetchone()[0] != identity:
                raise ValueError("case identity changed")

    @contextmanager
    def transaction(self):
        conn = sqlite3.connect(self.db, timeout=15)
        try:
            with conn:
                conn.execute("BEGIN IMMEDIATE")
                yield conn
        finally:
            conn.close()

    @staticmethod
    def record(c, result, protocol="", charge=0, detail=None):
        c.execute("INSERT INTO events VALUES(NULL,?,?,?,?,?)",
                  (time.time_ns(), result, protocol, charge, encode(detail)))

    @staticmethod
    def paid(c):
        return [r[0] for r in c.execute("SELECT protocol FROM events WHERE charged=1 ORDER BY seq")]

    def audit(self):
        with self.transaction() as c:
            c.row_factory = sqlite3.Row
            return [dict(r) for r in c.execute("SELECT * FROM events ORDER BY seq")]

    def freeze(self, submission, expected=None):
        with self.transaction() as c:
            if c.execute("SELECT submission FROM fixed").fetchone()[0] is not None:
                raise ValueError("already frozen")
            bought = self.paid(c)
            if expected is not None and bought != expected:
                raise ValueError("inconsistent query history")
            frozen = {**submission, "purchased": bought}
            c.execute("UPDATE fixed SET submission=?", (encode(frozen),))
            self.record(c, "frozen", detail=digest(frozen))
            return frozen

    def frozen(self):
        with self.transaction() as c:
            raw = c.execute("SELECT submission FROM fixed").fetchone()[0]
            if raw is None:
                raise ValueError("nothing frozen")
            frozen = json.loads(raw)
            record = c.execute("SELECT detail FROM events WHERE result='frozen'").fetchone()
            if (record is None or json.loads(record[0]) != digest(frozen)
                    or frozen["purchased"] != self.paid(c)):
                raise ValueError("frozen record mismatch")
            return frozen


class SimulatorGateway:
    """One unit for each distinct allowed protocol. Ids only, never user-set fees."""
    def __init__(self, path):
        self.files, self.spec = load(path)
        self.budget = json.loads(self.files["budget.yaml"])
        self.allowed_pairs = _allowed_pairs(self.files, self.spec["menu"])
        self.ledger = BudgetLedger(Path(path) / "private" / "audit.sqlite",
                                   self.budget["units"], digest([Path(path).name, self.files, self.spec]))

    def query(self, protocol):
        menu = self.spec["menu"]
        with self.ledger.transaction() as c:
            bought = self.ledger.paid(c)
            if c.execute("SELECT submission FROM fixed").fetchone()[0] is not None:
                status = "closed"
            elif type(protocol) is not str or protocol not in menu:
                status = "invalid"
            elif protocol in bought:
                status = "duplicate"
            elif len(bought) >= self.ledger.units:
                status = "exhausted"
            elif (bought and self.allowed_pairs is not None
                  and frozenset((bought[0], protocol)) not in self.allowed_pairs):
                status = "same_channel" if bought[0][:-1] == protocol[:-1] else "pv_required"
            else:
                status = "charged"
            self.ledger.record(c, status, protocol if type(protocol) is str and len(protocol) <= 32
                               else "<invalid>", int(status == "charged"))
        if status != "charged":
            raise ValueError(status)
        return {"protocol": protocol, "reading": menu[protocol]["reading"]}
