"""SMS pre-fill parser. Names and numbers below are made up."""
import pytest

from sms_parse import parse_sms


@pytest.fixture
def client(tmp_path, monkeypatch):
    import app as app_module
    from storage import Store
    monkeypatch.setattr(app_module, "STORE", Store(tmp_path / "sms.db"))
    app_module.app.config["TESTING"] = True
    return app_module.app.test_client()

MTN_SENT = ("Y'ello. You have sent UGX 3,000 to 256771234567, JANE DOE. Fee:UGX 100.00.  "
            "Transaction ID:41111111111. Your Mobile Money balance is now UGX 99.26."
            "Thank you for using MTN Mobile Money.")


def test_mtn_sent_message():
    r = parse_sms(MTN_SENT)
    assert r["direction"] == "sent"
    assert r["amount"] == 3000 and r["fee"] == 100 and r["balance_in_sms"] == 99.26
    assert r["reference"] == "41111111111"
    assert r["provider"] == "MTN MoMo"
    assert r["phone"] == "0771234567" and r["name"] == "JANE DOE"
    assert any("sent" in w for w in r["warnings"])


def test_generic_received_message():
    r = parse_sms("You have received UGX 25,000 from JOHN SMITH (0752000111) on 2026-12-01 08:15. "
                  "Transaction ID: AB12345678. New balance: UGX 175,000. Airtel Money")
    assert r["direction"] == "received"
    assert r["amount"] == 25000 and r["balance_in_sms"] == 175000
    assert r["phone"] == "0752000111" and r["name"] == "JOHN SMITH"
    assert r["reference"] == "AB12345678" and r["provider"] == "Airtel Money"
    assert r["timestamp"] == "2026-12-01T08:15"
    assert r["warnings"] == []


def test_amount_is_not_the_fee_or_balance():
    r = parse_sms("Balance UGX 50,000. You have received UGX 1,500 from 0700000001. Fee UGX 0.")
    assert r["amount"] == 1500


def test_day_first_date_and_unknown_direction():
    r = parse_sms("UGX 800 0772000222 12/11/2026 23:40")
    assert r["direction"] == "unknown" and r["amount"] == 800
    assert r["timestamp"] == "2026-11-12T23:40"
    assert any("received or sent" in w for w in r["warnings"])


def test_empty_and_garbage():
    assert parse_sms("")["warnings"]
    r = parse_sms("hello there")
    assert r["amount"] is None and r["phone"] is None


def test_api_parse_sms_stores_nothing(client):
    before = client.get("/api/summary?business=smsbiz").get_json()["payments"]
    r = client.post("/api/parse-sms", json={"text": MTN_SENT})
    assert r.status_code == 200 and r.get_json()["amount"] == 3000
    assert client.get("/api/summary?business=smsbiz").get_json()["payments"] == before
