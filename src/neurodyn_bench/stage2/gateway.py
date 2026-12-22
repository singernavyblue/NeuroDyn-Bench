"""Evaluator-owned SQLite ledger. Only the host can open the database."""
from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
import time

from .bundle import digest, encode, load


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
            else:
                status = "charged"
            self.ledger.record(c, status, protocol if type(protocol) is str and len(protocol) <= 32
                               else "<invalid>", int(status == "charged"))
        if status != "charged":
            raise ValueError(status)
        return {"protocol": protocol, "reading": menu[protocol]["reading"]}
