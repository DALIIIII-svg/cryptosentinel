"""Run the report queries of infra/aws/athena_queries.sql with Athena and print the results.
  make athena              all queries
  make athena Q=2          only query 2
Results (CSV) also stay in s3://<bucket>/athena-results/. Cost: $5 per TB scanned, so a few cents.
"""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import boto3

from common.config import get_settings

SQL_FILE = Path(__file__).with_name("athena_queries.sql")


def queries() -> list[tuple[str, str]]:
    text = SQL_FILE.read_text()
    parts = re.split(r"^-- name: (.+)$", text, flags=re.M)
    return [(parts[i].strip(), parts[i + 1].strip().rstrip(";")) for i in range(1, len(parts), 2)]


def run(athena, sql: str, database: str, output: str) -> tuple[list[list[str]], float]:
    qid = athena.start_query_execution(QueryString=sql, QueryExecutionContext={"Database": database},
                                       ResultConfiguration={"OutputLocation": output})["QueryExecutionId"]
    while True:
        st = athena.get_query_execution(QueryExecutionId=qid)["QueryExecution"]
        state = st["Status"]["State"]
        if state in ("SUCCEEDED", "FAILED", "CANCELLED"):
            break
        time.sleep(1)
    if state != "SUCCEEDED":
        raise RuntimeError(st["Status"].get("StateChangeReason", state))
    rows = []
    for page in athena.get_paginator("get_query_results").paginate(QueryExecutionId=qid):
        rows += [[c.get("VarCharValue", "") for c in r["Data"]] for r in page["ResultSet"]["Rows"]]
    mb = st["Statistics"].get("DataScannedInBytes", 0) / 1e6
    return rows, mb


def show(rows: list[list[str]]) -> None:
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    for j, r in enumerate(rows):
        print("  " + "  ".join(v.ljust(w) for v, w in zip(r, widths)))
        if j == 0:
            print("  " + "  ".join("-" * w for w in widths))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-q", type=int, help="run only this query number")
    args = ap.parse_args()
    s = get_settings()
    athena = boto3.client("athena", region_name=s.aws_region)
    output = f"s3://{s.s3_bucket}/athena-results/"
    total = 0.0
    for i, (name, sql) in enumerate(queries(), 1):
        if args.q and args.q != i:
            continue
        print(f"\n== {name}")
        try:
            rows, mb = run(athena, sql, "cryptosentinel", output)
            total += mb
            show(rows) if rows else print("  (no rows)")
            print(f"  scanned {mb:.1f} MB")
        except RuntimeError as exc:
            print(f"  [FAIL] {exc}")
    print(f"\nTotal scanned {total:.1f} MB (about ${total / 1e6 * 5:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
