"""Black-box verification of every workflow against a RUNNING service (default: Docker on :8001).

    docker compose up -d --build cil-safety
    (cd services/cil-safety && ../../.venv/bin/python scripts/seed.py --skip-generate)  # only if data/ missing
    .venv/bin/python services/cil-safety/scripts/verify_live.py            # BASE_URL=... to override

Needs local data/synthetic + data/ground_truth from the SAME seed as the service (seed 42),
JWT_SECRET matching the service, and the docker CLI for the DB/log checks. Mutates the
target DB (codes AEs, makes review decisions): run against a demo/rehearsal instance,
then `docker compose down -v` to reset. Exit code 1 if any check fails.

Independent oracles (written from the brief, NOT importing service/ML code):
  - lab unit conversion + CTCAE grading from the brief's table
  - reconciliation gaps from ground-truth AE labels + the brief's +/-7 day rule
"""
import csv, json, subprocess, sys, time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import httpx
import jwt

import os

REPO = Path(__file__).resolve().parents[3]
B = os.getenv("BASE_URL", "http://localhost:8001") + "/api/v1/ai/cil-safety"
SECRET = os.getenv("JWT_SECRET", "dev-only-cil-safety-secret-change-me-0123456789")
c = httpx.Client(timeout=30)
results = []


def check(area, name, cond, detail=""):
    results.append((area, name, bool(cond), detail))
    print(f"{'PASS' if cond else 'FAIL'} [{area}] {name}" + (f" -- {detail}" if detail and not cond else ""))


def tok(role, sub="verify-user", exp_min=30, secret=SECRET, **extra):
    claims = {"sub": sub, "role": role, "exp": datetime.now(timezone.utc) + timedelta(minutes=exp_min), **extra}
    return jwt.encode(claims, secret, algorithm="HS256")


def H(role, **kw):
    return {"Authorization": f"Bearer {tok(role, **kw)}"}


def env_ok(r, success):
    b = r.json()
    return (set(b) == {"success", "data", "error", "meta"} and b["success"] is success
            and set(b["meta"]) == {"request_id", "model_version", "latency_ms"}
            and (b["error"] is None if success else {"code", "message"} <= set(b["error"]))
            and "Traceback" not in r.text)


ROLES = ["SAFETY_PHYSICIAN", "CLINICAL_SCIENTIST", "DATA_MANAGER", "CLINOPS"]
SUBJ = "RZ-SIM-001-SITE01-0001"

# ------------------------------------------------------------------ 1 health / openapi / envelope
r = c.get(B + "/health", headers={"X-Request-ID": "verify-001"})
check("health", "200 + ok + counts", r.status_code == 200 and r.json()["data"]["status"] == "ok"
      and r.json()["data"]["database"]["row_counts"]["subjects"] == 120)
check("envelope", "X-Request-ID echoed in header and meta",
      r.headers.get("x-request-id") == "verify-001" and r.json()["meta"]["request_id"] == "verify-001")
r2 = c.get(B + "/health", headers={"X-Request-ID": "has spaces;drop table"})
check("envelope", "unsafe X-Request-ID replaced", r2.headers["x-request-id"] != "has spaces;drop table"
      and r2.json()["meta"]["request_id"] == r2.headers["x-request-id"])
check("envelope", "generated request id when absent", len(c.get(B + "/health").headers.get("x-request-id", "")) >= 32)
spec = c.get("http://localhost:8001/openapi.json").json()
paths = {p.replace("/api/v1/ai/cil-safety", "") for p in spec["paths"]}
check("openapi", "all 5 brief endpoints + health present",
      {"/health", "/ae/code", "/labs/grade", "/subjects/{usubjid}/timeline", "/summary/ae-by-grade",
       "/data-quality/flags"} <= paths, str(paths))
check("openapi", "BearerJWT scheme, health unsecured",
      "BearerJWT" in spec["components"]["securitySchemes"]
      and "security" not in spec["paths"]["/api/v1/ai/cil-safety/health"]["get"])
r = c.get(B + "/does-not-exist")
check("envelope", "unknown route -> 404 envelope", r.status_code == 404 and env_ok(r, False))
r = c.delete(B + "/health")
check("envelope", "wrong method -> 405 envelope", r.status_code == 405 and env_ok(r, False))

# ------------------------------------------------------------------ 2 authentication
for label, headers in {
    "missing": {}, "garbage": {"Authorization": "Bearer abc.def.ghi"}, "basic scheme": {"Authorization": "Basic xyz"},
    "wrong secret": H("SAFETY_PHYSICIAN", secret="another-secret-0123456789-abcdefghij"),
    "expired": H("SAFETY_PHYSICIAN", exp_min=-1),
    "alg none": {"Authorization": "Bearer " + jwt.encode({"sub": "x", "role": "SAFETY_PHYSICIAN",
                 "exp": datetime.now(timezone.utc) + timedelta(minutes=5)}, key=None, algorithm="none")},
}.items():
    r = c.get(B + "/summary/ae-by-grade", headers=headers)
    check("auth", f"{label} token -> 401", r.status_code == 401 and env_ok(r, False)
          and r.headers.get("www-authenticate") == "Bearer", f"got {r.status_code}")
no_role = jwt.encode({"sub": "x", "exp": datetime.now(timezone.utc) + timedelta(minutes=5)}, SECRET, "HS256")
check("auth", "token without role -> 401",
      c.get(B + "/summary/ae-by-grade", headers={"Authorization": f"Bearer {no_role}"}).status_code == 401)
check("auth", "unknown role ADMIN -> 403", c.get(B + "/summary/ae-by-grade", headers=H("ADMIN")).status_code == 403)
check("auth", "lowercase role -> 403",
      c.get(B + "/summary/ae-by-grade", headers=H("safety_physician")).status_code == 403)

# ------------------------------------------------------------------ 3 role matrix (every role x endpoint)
AE1 = {"items": [{"verbatim": "nausea", "ae_seq": "RBAC-1", "usubjid": SUBJ}]}
LAB1 = {"items": [{"analyte": "PLATELETS", "original_value": 100, "original_unit": "10^9/L", "lln": 150}]}
ENDPOINTS = {
    "ae_code": ("POST", "/ae/code", AE1), "labs_grade": ("POST", "/labs/grade", LAB1),
    "timeline": ("GET", f"/subjects/{SUBJ}/timeline", None), "summary": ("GET", "/summary/ae-by-grade", None),
    "flags": ("GET", "/data-quality/flags", None), "review_list": ("GET", "/review-queue", None),
    "review_item": ("GET", "/review-queue/1", None),
    "confirm": ("POST", "/review-queue/999999/confirm", {}),
    "override": ("POST", "/review-queue/999999/override", {"term_id": "CIL-AE-001", "reason": "rbac"}),
    "audit": ("GET", "/audit-log", None),
}
ALLOWED = {"SAFETY_PHYSICIAN": set(ENDPOINTS), "CLINICAL_SCIENTIST": {"timeline", "summary"},
           "DATA_MANAGER": {"flags", "review_list", "review_item", "audit"}, "CLINOPS": {"summary"}}
bad = []
for role in ROLES:
    for name, (m, p, body) in ENDPOINTS.items():
        r = c.request(m, B + p, json=body, headers=H(role))
        ok = (r.status_code not in (401, 403)) if name in ALLOWED[role] else (r.status_code == 403 and env_ok(r, False))
        if not ok:
            bad.append(f"{role}:{name}={r.status_code}")
check("rbac", "40 role x endpoint cells match matrix", not bad, ", ".join(bad))
r = c.get(B + "/summary/ae-by-grade?term=Nausea", headers=H("CLINOPS"))
check("rbac", "CLINOPS term filter -> 403", r.status_code == 403)
d = c.get(B + "/summary/ae-by-grade", headers=H("CLINOPS")).json()["data"]
check("rbac", "CLINOPS sees only site-level rows", d["view"] == "site_counts"
      and all(set(i) == {"site", "grade_1", "grade_2", "grade_3", "grade_4", "total", "subjects_with_ae"}
              for i in d["items"]) and len(d["items"]) == 4)
check("rbac", "CLINOPS site totals = full totals",
      d["totals"]["total"] == c.get(B + "/summary/ae-by-grade", headers=H("SAFETY_PHYSICIAN")).json()["data"]["totals"]["total"])

# ------------------------------------------------------------------ 4 AE coding
P = H("SAFETY_PHYSICIAN", sub="dr-verify")
cases = [("thrombocytopaenia", "CIL-AE-001"), ("low plts", "CIL-AE-001"), ("Neutropenia", "CIL-AE-002"),
         ("anaemia", "CIL-AE-004"), ("NAUSEA", "CIL-GI-001"), ("  Fatigue  ", None)]
r = c.post(B + "/ae/code", headers=P, json={"items": [
    {"verbatim": v, "ae_seq": f"V-{i}", "usubjid": SUBJ} for i, (v, _) in enumerate(cases)]})
res = r.json()["data"]["results"]
check("ae_code", "batch 200, envelope, model_version", r.status_code == 200 and env_ok(r, True)
      and r.json()["meta"]["model_version"] == "CIL-AE-HYBRID-v0.4-DEMO")
for (v, exp), out in zip(cases, res):
    if exp:
        check("ae_code", f"'{v.strip()}' top-1 in top-3 = {exp}",
              exp in [t["term_id"] for t in out["top_candidates"]], f"got {[t['term_id'] for t in out['top_candidates']]}")
check("ae_code", "every result has <=3 ranked candidates with confidence",
      all(1 <= len(o["top_candidates"]) <= 3 or o["review_status"] != "AUTO_CODED" for o in res)
      and all(0 <= o["top_1_confidence"] <= 1 for o in res))
amb = c.post(B + "/ae/code", headers=P, json={"items": [{"verbatim": "N/V", "ae_seq": "V-AMB", "usubjid": SUBJ}]}).json()["data"]["results"][0]
check("ae_code", "'N/V' -> AMBIGUOUS, queued, no top-1", amb["review_status"] == "AMBIGUOUS"
      and amb["top_1_term_id"] is None and amb["review_queue_id"])
neg = c.post(B + "/ae/code", headers=P, json={"items": [
    {"verbatim": "no nausea", "ae_seq": "V-NEG", "usubjid": SUBJ},
    {"verbatim": "asdfgh qwerty", "ae_seq": "V-OOD", "usubjid": SUBJ},
    {"verbatim": "possible rash?", "ae_seq": "V-UNC", "usubjid": SUBJ}]}).json()["data"]["results"]
check("ae_code", "negated / nonsense / uncertain verbatims not auto-coded",
      all(o["review_status"] != "AUTO_CODED" for o in neg), str([(o["verbatim"], o["review_status"]) for o in neg]))
thr = 0.90
big = c.post(B + "/ae/code", headers=P, json={"items": [
    {"verbatim": v, "ae_seq": f"LC-{i}", "usubjid": SUBJ} for i, v in enumerate(
        ["felt unwell", "tummy upset", "low hb", "anc low", "plt drop", "sore mouth", "pins and needles",
         "short of breath", "tired", "hair loss", "rash", "diarrhoea", "constipation", "headache", "dizzy",
         "vomitting", "fever", "cough", "back pain", "itchy"])]}).json()["data"]["results"]
low_auto = [o for o in big if o["review_status"] == "AUTO_CODED" and o["top_1_confidence"] < thr]
check("ae_code", "0 low-confidence terms auto-coded (20-verbatim sweep)", not low_auto, str(low_auto))
queued = [o for o in big if o["review_status"] != "AUTO_CODED"]
check("ae_code", "every non-auto result is in the review queue", all(o["review_queue_id"] for o in queued))
for label, body in {
    "empty items": {"items": []}, "no body": None, "blank verbatim": {"items": [{"verbatim": "", "ae_seq": "1", "usubjid": SUBJ}]},
    "whitespace verbatim": {"items": [{"verbatim": "   ", "ae_seq": "1", "usubjid": SUBJ}]},
    "1001-char verbatim": {"items": [{"verbatim": "x" * 1001, "ae_seq": "1", "usubjid": SUBJ}]},
    "missing usubjid": {"items": [{"verbatim": "rash", "ae_seq": "1"}]},
    "extra field": {"items": [{"verbatim": "rash", "ae_seq": "1", "usubjid": SUBJ, "grade": 3}]},
    "101 items": {"items": [{"verbatim": "rash", "ae_seq": str(i), "usubjid": SUBJ} for i in range(101)]},
    "wrong type": {"items": "rash"},
}.items():
    r = c.post(B + "/ae/code", headers=P, json=body) if body is not None else c.post(B + "/ae/code", headers=P)
    check("ae_code", f"{label} -> 422 envelope", r.status_code == 422 and env_ok(r, False), f"got {r.status_code}")
r = c.post(B + "/ae/code", headers={**P, "Content-Type": "application/json"}, content=b"{not json")
check("ae_code", "malformed JSON -> 422 envelope", r.status_code == 422 and env_ok(r, False), f"got {r.status_code}")
secret = "patient private narrative " * 50
r = c.post(B + "/ae/code", headers=P, json={"items": [{"verbatim": secret, "ae_seq": "1", "usubjid": SUBJ}]})
check("ae_code", "422 does not echo submitted text", "private narrative" not in r.text)

# ------------------------------------------------------------------ 5 lab grading vs independent oracle
CONV = {"10^9/L": 1, "10^3/µL": 1, "10^3/uL": 1, "/µL": 0.001, "/uL": 0.001, "g/dL": 1, "g/L": 0.1}
TABLE = {"PLATELETS": (75, 50, 25), "NEUTROPHILS": (1.5, 1.0, 0.5), "LYMPHOCYTES": (0.8, 0.5, 0.2),
         "HAEMOGLOBIN": (10.0, 8.0, None)}


def oracle_grade(analyte, value, unit, lln):
    f = CONV[unit]; v, l = value * f, lln * f
    if v >= l:
        return 0
    g1, g2, g3 = TABLE[analyte]
    if v >= g1: return 1
    if v >= g2: return 2
    if g3 is None or v >= g3: return 3
    return 4


boundary = []
for analyte, (g1, g2, g3) in TABLE.items():
    lln = {"PLATELETS": 150, "NEUTROPHILS": 1.8, "LYMPHOCYTES": 1.0, "HAEMOGLOBIN": 12.0}[analyte]
    base = "g/dL" if analyte == "HAEMOGLOBIN" else "10^9/L"
    pts = [lln, lln - 0.01, g1, g1 - 0.01, g2, g2 - 0.01] + ([g3, g3 - 0.01] if g3 else [5.0, 7.99])
    for v in pts:
        boundary.append((analyte, round(v, 4), base, lln))
    if analyte == "HAEMOGLOBIN":
        boundary += [(analyte, 75.0, "g/L", 120.0), (analyte, 100.0, "g/L", 120.0), (analyte, 79.9, "g/L", 120.0)]
    else:
        boundary += [(analyte, round(g2 * 1000, 2), "/µL", lln * 1000), (analyte, round((g3 - 0.01) * 1000, 2), "/µL", lln * 1000),
                     (analyte, g1, "10^3/µL", lln)]
items = [{"analyte": a, "original_value": v, "original_unit": u, "lln": l} for a, v, u, l in boundary]
wrong = []
for chunk in (items[:50], items[50:]):
    if not chunk:
        continue
    r = c.post(B + "/labs/grade", headers=P, json={"items": chunk})
    assert r.status_code == 200, r.text
    for it, out in zip(chunk, r.json()["data"]["results"]):
        exp = oracle_grade(it["analyte"], it["original_value"], it["original_unit"], it["lln"])
        if out["grade"] != exp:
            wrong.append(f"{it['analyte']} {it['original_value']}{it['original_unit']} exp {exp} got {out['grade']}")
check("labs", f"{len(items)} boundary/unit cases match brief's CTCAE table", not wrong, "; ".join(wrong[:8]))
special = c.post(B + "/labs/grade", headers=P, json={"items": [
    {"analyte": "CREATININE", "original_value": 300, "original_unit": "µmol/L"},
    {"analyte": "PLATELETS", "original_value": 40, "original_unit": "mmol/L", "lln": 150}]})
sp = special.json()
check("labs", "creatinine PENDING (-2), not invented", special.status_code == 200 and sp["data"]["results"][0]["grade"] == -2)
check("labs", "unsupported unit rejected as UNKNOWN (-1)", special.status_code == 200 and sp["data"]["results"][1]["grade"] == -1)
r = c.post(B + "/labs/grade", headers=P, json={"items": [
    {"analyte": "PLATELETS", "original_value": 100, "original_unit": "10^9/L", "lln": 150},
    {"analyte": "PLATELETS", "original_value": 40, "original_unit": "10^9/L", "lln": -5}]})
check("labs", "invalid LLN -> 422 naming items[1]", r.status_code == 422 and "items[1]" in r.json()["error"]["message"])
for label, body in {"unknown analyte": {"items": [{"analyte": "GLUCOSE", "original_value": 5, "original_unit": "mmol/L"}]},
                    "negative value": {"items": [{"analyte": "PLATELETS", "original_value": -1, "original_unit": "10^9/L", "lln": 150}]},
                    "string value": {"items": [{"analyte": "PLATELETS", "original_value": "low", "original_unit": "10^9/L"}]},
                    "empty": {"items": []}}.items():
    r = c.post(B + "/labs/grade", headers=P, json=body)
    check("labs", f"{label} -> 422", r.status_code == 422 and env_ok(r, False), f"got {r.status_code}")

# ------------------------------------------------------------------ 6 timeline
SC = H("CLINICAL_SCIENTIST")
ex = list(csv.DictReader(open(REPO / "data/synthetic/ex.csv")))
ae_rows = list(csv.DictReader(open(REPO / "data/synthetic/ae.csv")))
lb_rows = list(csv.DictReader(open(REPO / "data/synthetic/lb.csv")))
dm = list(csv.DictReader(open(REPO / "data/synthetic/dm.csv")))
tl_bad = []
for s in [d["USUBJID"] for d in dm[::12]]:  # 10 subjects across sites/arms
    t = c.get(B + f"/subjects/{s}/timeline", headers=SC).json()["data"]
    first = min(date.fromisoformat(e["EXSTDTC"]) for e in ex if e["USUBJID"] == s)
    n_ex, n_ae, n_lb = (sum(1 for x in rows if x["USUBJID"] == s) for rows in (ex, ae_rows, lb_rows))
    if t["counts"] != {"DOSE": n_ex, "AE": n_ae, "LAB": n_lb}:
        tl_bad.append(f"{s} counts {t['counts']} vs {n_ex}/{n_ae}/{n_lb}")
    if t["first_dose_date"] != first.isoformat():
        tl_bad.append(f"{s} first dose")
    for e in t["events"]:
        if e["date_precision"] == "day":
            d0 = date.fromisoformat(e["date"]); delta = (d0 - first).days
            if e["study_day"] != (delta + 1 if delta >= 0 else delta):
                tl_bad.append(f"{s} {e['type']} {e['id']} study_day {e['study_day']}")
        elif e["date_precision"] == "month" and (e["study_day"] is not None or not e["study_day_range"]):
            tl_bad.append(f"{s} partial date not ranged")
    keys = [(e["date"] + "-01")[:10] if e["date_precision"] == "month" else e["date"] for e in t["events"]]
    if keys != sorted(keys):
        tl_bad.append(f"{s} not chronological")
    if 0 in [e["study_day"] for e in t["events"]]:
        tl_bad.append(f"{s} has day 0")
check("timeline", "10 subjects: counts, first dose, study days, partial ranges, order", not tl_bad, "; ".join(tl_bad[:6]))
r = c.get(B + "/subjects/RZ-NOPE-9999/timeline", headers=SC)
check("timeline", "unknown subject -> 404 envelope", r.status_code == 404 and env_ok(r, False))

# ------------------------------------------------------------------ 7 summary
full = c.get(B + "/summary/ae-by-grade?page_size=100", headers=P).json()["data"]
check("summary", "totals = 611 AEs, grades sum to total", full["totals"]["total"] >= 611
      and sum(full["totals"][f"grade_{g}"] for g in (1, 2, 3, 4)) == full["totals"]["total"])
arm_counts = {}
for a in ae_rows:
    arm = next(d["ARM"] for d in dm if d["USUBJID"] == a["USUBJID"])
    arm_counts[arm] = arm_counts.get(arm, 0) + 1
soc = c.get(B + "/summary/ae-by-grade?arm=standard%20of%20care&page_size=100", headers=P).json()["data"]
check("summary", "arm filter matches CSV count (case-insensitive)",
      soc["totals"]["total"] == arm_counts["Standard of Care"], f"{soc['totals']['total']} vs {arm_counts}")
s3 = c.get(B + "/summary/ae-by-grade?site=SITE03&page_size=100", headers=P).json()["data"]
site3 = sum(1 for a in ae_rows if "SITE03" in a["USUBJID"])
check("summary", "site filter matches CSV count", s3["totals"]["total"] == site3)
tf = c.get(B + "/summary/ae-by-grade?term=thrombocytopenia", headers=P).json()["data"]
check("summary", "term filter by preferred term (case-insensitive)", tf["total"] == 1 and tf["items"][0]["term_id"] == "CIL-AE-001")
check("summary", "term filter by id", c.get(B + "/summary/ae-by-grade?term=CIL-AE-001", headers=P).json()["data"]["total"] == 1)
p1 = c.get(B + "/summary/ae-by-grade?page_size=5&page=1", headers=P).json()["data"]
p2 = c.get(B + "/summary/ae-by-grade?page_size=5&page=2", headers=P).json()["data"]
check("summary", "paging non-overlapping, sorted by -total", len(p1["items"]) == 5
      and not {i["term_id"] for i in p1["items"]} & {i["term_id"] for i in p2["items"]}
      and [i["total"] for i in p1["items"]] == sorted([i["total"] for i in p1["items"]], reverse=True))
asc = c.get(B + "/summary/ae-by-grade?sort=preferred_term&page_size=100", headers=P).json()["data"]["items"]
names = [i["preferred_term"] for i in asc]
check("summary", "sort=preferred_term ascending", names == sorted(names))
for q in ["arm=placebo", "site=SITE09", "term=unicorn", "sort=bogus", "page=0", "page_size=101"]:
    check("summary", f"{q} -> 422", c.get(B + f"/summary/ae-by-grade?{q}", headers=P).status_code == 422)

# ------------------------------------------------------------------ 8 flags
DM_H = H("DATA_MANAGER")
f = c.get(B + "/data-quality/flags?page_size=100", headers=DM_H).json()["data"]
check("flags", "default sort HIGH first", f["items"][0]["severity"] == "HIGH")
sevs = [i["severity"] for i in f["items"]]
order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
check("flags", "severity order non-decreasing on page", [order[s] for s in sevs] == sorted(order[s] for s in sevs))
all_ids, page = set(), 1
while True:
    d = c.get(B + f"/data-quality/flags?page={page}&page_size=100", headers=DM_H).json()["data"]
    all_ids |= {i["flag_id"] for i in d["items"]}
    if page >= d["total_pages"]:
        break
    page += 1
check("flags", f"paging walks all {d['total']} flags without duplicates", len(all_ids) == d["total"])
check("flags", "counts_by_type sums to total", sum(f["counts_by_type"].values()) == f["total"])
partial = sum(1 for x in ae_rows if len(x["AESTDTC"]) == 7) + sum(1 for x in ae_rows if len(x["AEENDTC"]) == 7) \
    + sum(1 for x in lb_rows if len(x["LBDTC"]) == 7)
check("flags", "PARTIAL_DATE flags = partial dates in CSVs", f["counts_by_type"].get("PARTIAL_DATE") == partial,
      f"{f['counts_by_type'].get('PARTIAL_DATE')} vs {partial}")
s2 = c.get(B + "/data-quality/flags?site=SITE02&severity=HIGH&page_size=100", headers=DM_H).json()["data"]
check("flags", "site + severity filters combine", all(i["site"] == "SITE02" and i["severity"] == "HIGH" for i in s2["items"]))
for q in ["severity=CRITICAL", "page_size=0", "sort=-bogus"]:
    check("flags", f"{q} -> 422", c.get(B + f"/data-quality/flags?{q}", headers=DM_H).status_code == 422)

# ------------------------------------------------------------------ 9 reconciliation vs independent oracle
gt = json.load(open(REPO / "data/ground_truth/ground_truth_metadata.json"))
MAP = {"PLATELETS": "CIL-AE-001", "NEUTROPHILS": "CIL-AE-002", "LYMPHOCYTES": "CIL-AE-003", "HAEMOGLOBIN": "CIL-AE-004"}
labels = gt["ae_ground_truth_labels"]


def drange(s):
    s = (s or "").strip()
    if len(s) == 10:
        d = date.fromisoformat(s); return d, d
    if len(s) == 7:
        y, m = map(int, s.split("-")); lo = date(y, m, 1)
        hi = (date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1)); return lo, hi
    return None


oracle_gaps = set()
for lb in lb_rows:
    if lb["LBTEST"] not in TABLE:
        continue
    unit = lb["LBUNIT"]
    if unit not in CONV:
        continue
    g = oracle_grade(lb["LBTEST"], float(lb["LBRESN"]), unit, float(lb["LBSTNRLO"]))
    if g < 3:
        continue
    lr = drange(lb["LBDTC"]); target = MAP[lb["LBTEST"]]; matched = False
    for k, lab in labels.items():
        if lab["USUBJID"] != lb["USUBJID"] or lab["term_id"] != target:
            continue
        a = next(x for x in ae_rows if x["AESEQ"] == str(lab["AESEQ"]))
        st = drange(a["AESTDTC"]); en = drange(a["AEENDTC"]) if a["AEENDTC"] else (st[0], date.max)
        if lr[1] >= st[0] - timedelta(7) and lr[0] <= (en[1] if en[1] == date.max else en[1] + timedelta(7)):
            matched = True
    if not matched:
        oracle_gaps.add((lb["USUBJID"], lb["LBSEQ"]))
planted = {(g["USUBJID"], str(g["LBSEQ"])) for g in gt["planted_reconciliation_gaps"]}
svc_gaps = {(i["usubjid"], i["entity_id"]) for i in c.get(
    B + "/data-quality/flags?flag_type=RECONCILIATION_GAP&page_size=100", headers=DM_H).json()["data"]["items"]}
check("reconciliation", "independent oracle reproduces the 15 planted gaps", oracle_gaps == planted,
      f"oracle {len(oracle_gaps)} extra={oracle_gaps - planted} missing={planted - oracle_gaps}")
check("reconciliation", "service gap flags == planted gaps (P=R=1)", svc_gaps == planted,
      f"svc {len(svc_gaps)} FP={svc_gaps - planted} FN={planted - svc_gaps}")

# ------------------------------------------------------------------ 10 review workflow + audit
pend = c.get(B + "/data-quality/flags?flag_type=RECONCILIATION_PENDING_AE_CODE&page_size=10", headers=DM_H).json()["data"]["items"]
q_all = c.get(B + "/review-queue?status=OPEN&page_size=100", headers=P).json()["data"]
check("review", "open queue lists 66 study items + API-coded items", q_all["total"] >= 66)
check("review", "DATA_MANAGER can read item, cannot decide",
      c.get(B + f"/review-queue/{q_all['items'][0]['id']}", headers=DM_H).status_code == 200
      and c.post(B + f"/review-queue/{q_all['items'][0]['id']}/confirm", headers=DM_H, json={}).status_code == 403)
check("review", "CLINICAL_SCIENTIST cannot read queue", c.get(B + "/review-queue", headers=SC).status_code == 403)
r = c.post(B + f"/review-queue/{amb['review_queue_id']}/confirm", headers=P, json={})
check("review", "confirm ambiguous (no top-1) -> 422 CONFIRM_REQUIRES_TERM",
      r.status_code == 422 and r.json()["error"]["code"] == "CONFIRM_REQUIRES_TERM")
r = c.post(B + f"/review-queue/{amb['review_queue_id']}/override", headers=P, json={"term_id": "CIL-GI-001"})
check("review", "override without reason -> 422", r.status_code == 422)
r = c.post(B + f"/review-queue/{amb['review_queue_id']}/override", headers=P, json={"term_id": "CIL-XX-999", "reason": "x y z"})
check("review", "override with unknown term -> 422 UNKNOWN_TERM", r.status_code == 422 and r.json()["error"]["code"] == "UNKNOWN_TERM")
r = c.post(B + f"/review-queue/{amb['review_queue_id']}/override", headers=P,
           json={"term_id": "CIL-GI-001", "reason": "Investigator confirmed nausea only"})
check("review", "override ambiguous -> 200 OVERRIDDEN", r.status_code == 200 and r.json()["data"]["item"]["status"] == "OVERRIDDEN")
r = c.post(B + f"/review-queue/{amb['review_queue_id']}/override", headers=P, json={"term_id": "CIL-GI-002", "reason": "again"})
check("review", "second decision -> 409", r.status_code == 409)
check("review", "unknown item -> 404", c.post(B + "/review-queue/999999/confirm", headers=P, json={}).status_code == 404)
recode = c.post(B + "/ae/code", headers=P, json={"items": [{"verbatim": "N/V", "ae_seq": "V-AMB", "usubjid": SUBJ}]}).json()["data"]["results"][0]
check("review", "re-coding never overwrites the physician decision", recode["persisted"] is False)

# pending -> matched via physician confirm, with audit
target = pend[0]
row = c.get(B + f"/subjects/{target['usubjid']}/timeline", headers=P).json()["data"]
lab_ev = next(e for e in row["events"] if e["type"] == "LAB" and e["id"] == target["entity_id"])
ae_seq = lab_ev["reconciliation"]["matched_ae_seqs"][0]
item = next(i for i in c.get(B + f"/review-queue?usubjid={target['usubjid']}&page_size=100", headers=P).json()["data"]["items"]
            if i["ae_seq"] == ae_seq)
before_gaps = c.get(B + "/data-quality/flags?flag_type=RECONCILIATION_PENDING_AE_CODE", headers=DM_H).json()["data"]["total"]
r = c.post(B + f"/review-queue/{item['id']}/confirm", headers=P, json={"reason": "agree with model"})
changes = r.json()["data"]["reconciliation_changes"]
check("review", f"confirming {ae_seq} turns lab {target['entity_id']} MATCHED",
      r.status_code == 200 and any(ch["lb_seq"] == target["entity_id"] and ch["to"] == "MATCHED" for ch in changes), str(changes))
after_gaps = c.get(B + "/data-quality/flags?flag_type=RECONCILIATION_PENDING_AE_CODE", headers=DM_H).json()["data"]["total"]
check("review", "pending-AE flag count drops by 1", after_gaps == before_gaps - 1, f"{before_gaps}->{after_gaps}")
tl2 = c.get(B + f"/subjects/{target['usubjid']}/timeline", headers=P).json()["data"]
lab2 = next(e for e in tl2["events"] if e["type"] == "LAB" and e["id"] == target["entity_id"])
check("review", "timeline reflects MATCHED", lab2["reconciliation"]["status"] == "MATCHED")

aud = {a["action"]: a for a in reversed(c.get(B + "/audit-log?page_size=100", headers=P).json()["data"]["items"])}
check("audit", "actions present: DATA_LOADED, AE_CODED, OVERRIDDEN, CONFIRMED, RECONCILIATION_STATUS_CHANGED",
      {"DATA_LOADED", "AE_CODED", "AE_CODE_OVERRIDDEN", "AE_CODE_CONFIRMED", "RECONCILIATION_STATUS_CHANGED"} <= set(aud), str(set(aud)))
ov = aud["AE_CODE_OVERRIDDEN"]
check("audit", "override record: who/what/when/old/new/reason", ov["actor"] == "dr-verify" and ov["actor_role"] == "SAFETY_PHYSICIAN"
      and ov["old_value"]["final_status"] == "PENDING_REVIEW" and ov["new_value"]["final_term_id"] == "CIL-GI-001"
      and ov["reason"] == "Investigator confirmed nausea only" and ov["ts_utc"] and ov["request_id"])
rc = aud["RECONCILIATION_STATUS_CHANGED"]
check("audit", "reconciliation change record old->new", rc["old_value"]["status"] == "PENDING_AE_CONFIRMATION"
      and rc["new_value"]["status"] == "MATCHED" and rc["entity_id"] == target["entity_id"])
check("audit", "audit records hold no verbatim text", "nausea only" not in json.dumps(aud["AE_CODED"])
      and "verbatim" not in json.dumps([a["new_value"] for a in aud.values()]))
check("audit", "CLINICAL_SCIENTIST cannot read audit", c.get(B + "/audit-log", headers=SC).status_code == 403)

# ------------------------------------------------------------------ 11 database-level append-only + logs
def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, cwd=REPO)


py = ("import sqlite3;c=sqlite3.connect('/app/var/cil_safety.db');"
      "\nfor q in ('UPDATE audit_log SET actor=\\'x\\'','DELETE FROM audit_log'):\n"
      "  try:\n    c.execute(q);print('ALLOWED')\n  except Exception as e:print('BLOCKED',e)")
out = sh(f"docker compose exec -T cil-safety python -c \"{py}\"").stdout
check("audit", "UPDATE and DELETE on audit_log blocked in live DB", out.count("BLOCKED") == 2 and "ALLOWED" not in out, out)
logs = sh("docker compose logs --no-log-prefix cil-safety").stdout
lines = [l for l in logs.splitlines() if l.strip()]
bad_json = [l for l in lines if not l.startswith("{")]
check("logs", f"all {len(lines)} log lines are JSON", not bad_json, bad_json[:2])
parsed = [json.loads(l) for l in lines if l.startswith("{")]
check("logs", "every log line has request_id", all("request_id" in p for p in parsed))
check("logs", "no subject ids / verbatims / tokens in logs",
      "RZ-SIM-001-SITE" not in logs and "thrombocytopaenia" not in logs and "eyJ" not in logs and "nausea only" not in logs)
check("logs", "verify-001 request id appears in an access log line", any(p.get("request_id") == "verify-001" for p in parsed))
check("logs", "timeline logged as route template", any(p.get("route") == "/api/v1/ai/cil-safety/subjects/{usubjid}/timeline" for p in parsed))
check("logs", "no print()/traceback output", "Traceback" not in logs)

# ------------------------------------------------------------------ summary
fails = [r for r in results if not r[2]]
print(f"\n{len(results) - len(fails)}/{len(results)} checks passed")
sys.exit(1 if fails else 0)
