import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
# keep tests away from the real fraud_monitor.db (importing app.py opens the default store)
import tempfile  # noqa: E402
os.environ["FRAUD_DB"] = str(Path(tempfile.mkdtemp(prefix="fraudtest_")) / "import.db")

EAT = timezone(timedelta(hours=3), "EAT")   # Africa/Kampala, UTC+3 all year


def local(y, mo, d, h=12, mi=0, s=0):
    return datetime(y, mo, d, h, mi, s, tzinfo=EAT)


@pytest.fixture
def make_payment():
    from rules import Payment

    def _make(amount=20000.0, at=None, payer="0772000001", business="shop", **kw):
        return Payment(business_id=business, amount=amount, timestamp=at or local(2026, 12, 1), payer_id=payer, **kw)
    return _make


@pytest.fixture
def store(tmp_path):
    from storage import Store
    return Store(tmp_path / "test.db")
