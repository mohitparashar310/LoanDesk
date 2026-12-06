"""Audit log with personal data masked (DPDP Act 2023: keep only what's needed).

Every application run, approval and override is one JSON line in logs/audit.jsonl. Names become initials,
account and phone numbers are masked. logs/ is in .gitignore: never commit it.
"""

import json
import re
import time
from pathlib import Path

AUDIT_LOG = Path(__file__).parent / "logs" / "audit.jsonl"

PHONE = re.compile(r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)")
ACCOUNT = re.compile(r"(?<!\d)\d{9,18}(?!\d)")
PAN = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")


def initials(name: str) -> str:
    return " ".join(p[0] + "." for p in name.split() if p)


def mask_text(text: str) -> str:
    text = PAN.sub("[PAN]", text)
    text = PHONE.sub("[PHONE]", text)
    return ACCOUNT.sub(lambda m: "X" * (len(m.group()) - 4) + m.group()[-4:], text)


def mask(record):
    if isinstance(record, dict):
        return {k: (initials(v) if k in ("name", "employee_name", "account_holder") and isinstance(v, str) else mask(v))
                for k, v in record.items()}
    if isinstance(record, list):
        return [mask(v) for v in record]
    return mask_text(record) if isinstance(record, str) else record


def audit(event: str, **fields) -> dict:
    record = mask({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "event": event, **fields})
    AUDIT_LOG.parent.mkdir(exist_ok=True)
    with AUDIT_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")
    return record
