"""API smoke tests through Flask's test client, on a temporary database."""
import io

import pytest


@pytest.fixture
def client(tmp_path, monkeypatch):
    import app as app_module
    from storage import Store
    monkeypatch.setattr(app_module, "STORE", Store(tmp_path / "api.db"))
    app_module.app.config["TESTING"] = True
    return app_module.app.test_client()


def test_health(client):
    j = client.get("/api/health").get_json()
    assert j["ok"] and j["provider_gateway"] == "stub" and j["model_label"] == "experimental model"


def test_payment_flag_check_outcome_export(client):
    r = client.post("/api/payments", json={"business": "shop", "amount": 500, "payer_id": "0772000001",
                                           "timestamp": "2026-12-01 23:30", "reference": "MP1",
                                           "balance_before": 1000, "balance_after": 1400})
    assert r.status_code == 201
    p = r.get_json()
    assert p["tier"] == "High risk" and p["status"] == "Pending confirmation"
    fired = [x["id"] for x in p["rules"] if x["fired"]]
    assert fired == ["R1", "R4", "R5"]
    assert p["ml_probability"] is not None

    checks = client.post(f"/api/flags/{p['flag_id']}/checks").get_json()["checks"]
    assert checks[0]["is_stub"] is True

    bad = client.post(f"/api/flags/{p['flag_id']}/outcome",
                      json={"outcome": "Confirmed genuine", "confirmed_by": "Owner", "evidence": ["sms"]})
    assert bad.status_code == 400 and "SMS or screenshot alone" in bad.get_json()["error"]
    ok = client.post(f"/api/flags/{p['flag_id']}/outcome",
                     json={"outcome": "Confirmed fraud", "confirmed_by": "Owner", "evidence": ["float_reconciled"],
                           "note": "balance short"})
    assert ok.status_code == 200 and ok.get_json()["outcome"] == "Confirmed fraud"

    listing = client.get("/api/payments?business=shop&flagged=1&status=Closed").get_json()["payments"]
    assert len(listing) == 1
    csv_text = client.get("/api/export/outcomes.csv?business=shop").get_data(as_text=True)
    assert "Confirmed fraud" in csv_text.splitlines()[1]


def test_validation_errors(client):
    assert client.post("/api/payments", json={"amount": 100}).status_code == 400
    assert client.post("/api/payments", json={"amount": -1, "payer_id": "x"}).status_code == 400
    assert client.put("/api/settings", json={"business": "shop", "overrides": {"nope": 1}}).status_code == 400
    assert client.get("/api/payments?from=12/01/2026").status_code == 400


def test_settings_round_trip(client):
    r = client.put("/api/settings", json={"business": "shop", "overrides": {"small_amount_limit_ugx": 5000,
                                                                              "burst_min_payments": 5}})
    assert r.get_json()["overrides"] == {"small_amount_limit_ugx": 5000.0}     # defaults not stored
    j = client.get("/api/settings?business=shop").get_json()
    assert j["effective"]["small_amount_limit_ugx"] == 5000
    assert client.get("/api/settings?business=other").get_json()["effective"]["small_amount_limit_ugx"] == 1000


def test_csv_import_endpoint(client):
    data = {"business": "shop", "file": (io.BytesIO(b"time,amount,payer\n2026-12-01 10:00,500,X\n"), "p.csv")}
    j = client.post("/api/payments/import", data=data, content_type="multipart/form-data").get_json()
    assert j["imported"] == 1 and j["tiers"] == {"Legitimate": 1}
