"""End-to-end clinical workflow: code -> review queue -> physician decision -> audit -> reconciliation.

This module gets its own database (module-scoped fixtures), so mutations here do not
leak into other test files.
"""

from __future__ import annotations

import json
import sqlite3

import pytest

SUBJ = "RZ-SIM-001-SITE01-0001"


def _open_item(client, api, auth, **filters):
    q = "&".join(f"{k}={v}" for k, v in {"status": "OPEN", "page_size": 100, **filters}.items())
    items = client.get(api + f"/review-queue?{q}", headers=auth("SAFETY_PHYSICIAN")).json()["data"]["items"]
    assert items, "expected open review items"
    return items


def test_demo_flow_ambiguous_ae_override_is_audited(client, api, auth):
    phys = auth("SAFETY_PHYSICIAN", user="dr-demo")
    coded = client.post(api + "/ae/code", headers=phys, json={"items": [
        {"verbatim": "N/V", "ae_seq": "DEMO-1", "usubjid": SUBJ}]}).json()["data"]["results"][0]
    assert coded["review_status"] == "AMBIGUOUS" and coded["review_queue_id"]
    item_id = coded["review_queue_id"]

    # Ambiguous item cannot be "confirmed" (no single top-1); must be overridden.
    r = client.post(api + f"/review-queue/{item_id}/confirm", headers=phys, json={})
    assert r.status_code == 422 and r.json()["error"]["code"] == "CONFIRM_REQUIRES_TERM"

    # Override requires a reason and a real dictionary term.
    assert client.post(api + f"/review-queue/{item_id}/override", headers=phys,
                       json={"term_id": "CIL-GI-001"}).status_code == 422
    assert client.post(api + f"/review-queue/{item_id}/override", headers=phys,
                       json={"term_id": "CIL-NOPE-999", "reason": "typo"}).status_code == 422

    r = client.post(api + f"/review-queue/{item_id}/override", headers=phys,
                    json={"term_id": "CIL-GI-001", "reason": "Investigator confirmed nausea only"})
    assert r.status_code == 200
    item = r.json()["data"]["item"]
    assert item["status"] == "OVERRIDDEN" and item["final_code"]["term_id"] == "CIL-GI-001"
    assert item["resolved_by"] == "dr-demo"

    # Second decision on the same item conflicts.
    again = client.post(api + f"/review-queue/{item_id}/override", headers=phys,
                        json={"term_id": "CIL-GI-002", "reason": "change of mind"})
    assert again.status_code == 409

    audit = client.get(api + "/audit-log?action=AE_CODE_OVERRIDDEN", headers=phys).json()["data"]["items"]
    rec = audit[0]
    assert rec["actor"] == "dr-demo" and rec["actor_role"] == "SAFETY_PHYSICIAN"
    assert rec["old_value"]["final_status"] == "PENDING_REVIEW"
    assert rec["new_value"] == {"final_status": "OVERRIDDEN", "final_term_id": "CIL-GI-001"}
    assert rec["reason"] == "Investigator confirmed nausea only"
    assert rec["ts_utc"] and rec["request_id"]


def test_recoding_does_not_overwrite_physician_decision(client, api, auth):
    phys = auth("SAFETY_PHYSICIAN")
    res = client.post(api + "/ae/code", headers=phys, json={"items": [
        {"verbatim": "N/V", "ae_seq": "DEMO-1", "usubjid": SUBJ}]}).json()["data"]["results"][0]
    assert res["persisted"] is False and res["persistence_note"]


def test_confirm_top1_updates_summary_bucket(client, api, auth):
    phys = auth("SAFETY_PHYSICIAN")
    item = next(i for i in _open_item(client, api, auth, reason="REVIEW_REQUIRED") if i["model"]["top_1_term_id"])
    before = client.get(api + "/summary/ae-by-grade?page_size=100", headers=phys).json()["data"]["items"]
    pending_before = next(i["total"] for i in before if i["term_id"] is None)

    r = client.post(api + f"/review-queue/{item['id']}/confirm", headers=phys, json={"reason": "agree"})
    assert r.status_code == 200 and r.json()["data"]["item"]["status"] == "CONFIRMED"

    after = client.get(api + "/summary/ae-by-grade?page_size=100", headers=phys).json()["data"]["items"]
    pending_after = next((i["total"] for i in after if i["term_id"] is None), 0)
    assert pending_after == pending_before - 1


def test_confirming_pending_code_resolves_reconciliation(client, api, auth, settings):
    """A lab waiting on an unconfirmed AE code becomes MATCHED once the physician confirms it."""
    conn = sqlite3.connect(settings.database_path)
    conn.row_factory = sqlite3.Row
    row = conn.execute(
        "SELECT * FROM reconciliation_results WHERE status='PENDING_AE_CONFIRMATION' LIMIT 1").fetchone()
    if row is None:
        conn.close()
        pytest.skip("no pending-confirmation reconciliation rows in this dataset")
    ae_seq = json.loads(row["matched_ae_seqs"])[0]
    qid = conn.execute("SELECT id FROM review_queue WHERE usubjid=? AND ae_seq=?",
                       (row["usubjid"], ae_seq)).fetchone()["id"]
    conn.close()

    r = client.post(api + f"/review-queue/{qid}/override", headers=auth("SAFETY_PHYSICIAN"),
                    json={"term_id": row["target_term_id"], "reason": "lab-confirmed cytopenia"})
    assert r.status_code == 200
    changes = {c["lb_seq"]: c for c in r.json()["data"]["reconciliation_changes"]}
    assert changes[row["lbseq"]]["to"] == "MATCHED"


def test_data_manager_reads_queue_but_cannot_decide(client, api, auth):
    item = _open_item(client, api, auth)[0]
    dm = auth("DATA_MANAGER")
    assert client.get(api + f"/review-queue/{item['id']}", headers=dm).status_code == 200
    assert client.post(api + f"/review-queue/{item['id']}/confirm", headers=dm, json={}).status_code == 403


def test_unknown_review_item_404(client, api, auth):
    r = client.post(api + "/review-queue/987654/confirm", headers=auth("SAFETY_PHYSICIAN"), json={})
    assert r.status_code == 404


def test_audit_log_is_append_only_at_database_level(settings):
    conn = sqlite3.connect(settings.database_path)
    try:
        assert conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0] > 0
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            conn.execute("UPDATE audit_log SET actor='mallory'")
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            conn.execute("DELETE FROM audit_log")
    finally:
        conn.close()


def test_logs_are_json_without_subject_ids(client, api, auth, capsys):
    client.get(api + f"/subjects/{SUBJ}/timeline", headers=auth("SAFETY_PHYSICIAN"),
               params={}, )
    client.post(api + "/ae/code", headers=auth("SAFETY_PHYSICIAN"),
                json={"items": [{"verbatim": "headache", "ae_seq": "LOG-1", "usubjid": SUBJ}]})
    out = capsys.readouterr().out
    lines = [line for line in out.splitlines() if line.strip()]
    assert lines, "expected structured log lines on stdout"
    for line in lines:
        rec = json.loads(line)  # every line is JSON
        assert "request_id" in rec
    assert SUBJ not in out
    assert "headache" not in out
    assert any(json.loads(line).get("route") == "/api/v1/ai/cil-safety/subjects/{usubjid}/timeline" for line in lines)


def test_reconciliation_status_changes_are_audited(client, api, auth):
    """GxP: a decision that flips a lab's reconciliation status leaves an audit trail per lab."""
    items = client.get(api + "/audit-log?action=RECONCILIATION_STATUS_CHANGED&page_size=100",
                       headers=auth("SAFETY_PHYSICIAN")).json()["data"]["items"]
    if not items:
        pytest.skip("no reconciliation status changed in this dataset")
    rec = items[0]
    assert rec["entity_type"] == "reconciliation_result"
    assert rec["old_value"]["status"] != rec["new_value"]["status"]
    assert rec["actor_role"] == "SAFETY_PHYSICIAN" and rec["reason"].startswith("Recomputed after")


def test_uvicorn_startup_lines_are_json():
    """Real uvicorn process: every stdout/stderr line, including startup banners, is JSON."""
    import os
    import signal
    import subprocess
    import sys
    import time
    from pathlib import Path

    service_dir = Path(__file__).resolve().parents[1]
    env = {**os.environ, "LOAD_DATA_ON_STARTUP": "false",
           "DATABASE_PATH": str(service_dir / "var" / "logtest.db")}
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--port", "8765", "--no-access-log"],
        cwd=service_dir, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        time.sleep(9)  # model load + startup
    finally:
        proc.send_signal(signal.SIGINT)
        out, _ = proc.communicate(timeout=20)
        for suffix in ("", "-wal", "-shm"):
            Path(env["DATABASE_PATH"] + suffix).unlink(missing_ok=True)
    lines = [line for line in out.splitlines() if line.strip()]
    assert any("Application startup complete" in line for line in lines), out
    assert all(line.startswith("{") and json.loads(line) for line in lines), out
