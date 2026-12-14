"""Bounded, in-memory CSV interchange for the local prediction dashboard."""
import csv
import io

import pandas as pd

from .predict import feature_contract, validate_records

MAX_ROWS = 5000
MAX_BYTES = 2 * 1024 * 1024


def read_batch(data):
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Choose a nonempty CSV of at most 2 MiB.")
    reader = csv.reader(io.TextIOWrapper(io.BytesIO(data), encoding="utf-8-sig", newline=""), strict=True)
    fields = feature_contract()["raw_fields"]
    try:
        header = next(reader, [])
        if len(header) != len(fields) or set(header) != set(fields):
            missing = sorted(set(fields).difference(header))
            detail = f" Missing: {', '.join(missing)}." if missing else ""
            raise ValueError("Use the 19 template columns exactly once, with no extra fields." + detail)
        rows = []
        for row in reader:
            if len(rows) >= MAX_ROWS:
                raise ValueError("The batch limit is 5,000 rows.")
            if len(row) != len(header):
                raise ValueError(f"CSV record {len(rows)+1} has an incorrect field count.")
            rows.append(row)
    except (csv.Error, UnicodeError) as exc:
        raise ValueError("Use a valid UTF-8 comma-separated file.") from exc
    if not rows:
        raise ValueError("Add at least one financial record below the header.")
    frame = pd.DataFrame(rows, columns=header)
    for field in fields:
        values = frame[field].str.strip()
        try:
            frame[field] = pd.to_numeric(values.mask(values.eq("")), errors="raise")
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{field} requires numbers or blank cells.") from exc
    return validate_records(frame)


def csv_bytes(frame):
    return frame.to_csv(index=False).encode("utf-8")
