"""Step 6: register the S3 Parquet tables in the Glue Data Catalog, so Athena can query them.

Each table's columns are read from real Parquet files (no guessing, no crawler to pay for),
and partitions use Athena "partition projection" (new months appear without any update).
Also sets Athena's result folder to s3://<bucket>/athena-results/.
Run on the EC2 instance (its role has Glue + Athena rights):   make catalog
"""
from __future__ import annotations

import io

import boto3
import pyarrow as pa
import pyarrow.parquet as pq

from common.aws_clients import s3_client
from common.config import get_settings

DATABASE = "cryptosentinel"
# name: (S3 prefix under the bucket, partition keys)
TABLES = {
    "klines": ("processed/klines/", ["symbol", "month"]),            # 12 months of history (+ live via make parquet)
    "news": ("processed/news/", ["month"]),
    "features": ("processed/features/", ["month"]),                  # the 19 features + training target
    "live_klines": ("processed/live_klines/", ["symbol", "month"]),  # written by the Lambda (or Glue) job
    "live_news": ("processed/live_news/", ["month"]),                # written by the Lambda (or Glue) job
}


def hive_type(t: pa.DataType) -> str:
    if pa.types.is_dictionary(t):
        return hive_type(t.value_type)
    if pa.types.is_boolean(t):
        return "boolean"
    if pa.types.is_int8(t) or pa.types.is_int16(t) or pa.types.is_int32(t):
        return "int"
    if pa.types.is_integer(t):
        return "bigint"
    if pa.types.is_float32(t):
        return "float"
    if pa.types.is_floating(t):
        return "double"
    if pa.types.is_timestamp(t):
        return "timestamp"
    if pa.types.is_list(t) or pa.types.is_large_list(t):
        return f"array<{hive_type(t.value_type)}>"
    return "string"


def sample_schemas(bucket: str, prefix: str, n: int = 3) -> list[pa.Schema]:
    s3 = s3_client()
    keys = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        keys += [o["Key"] for o in page.get("Contents", []) if o["Key"].endswith(".parquet")]
    picks = sorted(set([*keys[:1], *keys[len(keys) // 2: len(keys) // 2 + 1], *keys[-1:]]))[:n]
    out = []
    for key in picks:
        body = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
        out.append(pq.read_schema(io.BytesIO(body)))
    return out


def merged_columns(schemas: list[pa.Schema], partition_keys: list[str]) -> list[dict]:
    cols: dict[str, str] = {}
    for sch in schemas:
        for field in sch:
            if field.name in partition_keys or field.name.startswith("__"):
                continue
            t = hive_type(field.type)
            prev = cols.get(field.name)
            if prev and prev != t:   # e.g. int in one month, double in another: double reads both
                t = "double" if {prev, t} <= {"int", "bigint", "float", "double"} else "string"
            cols[field.name] = t
    return [{"Name": k, "Type": v} for k, v in cols.items()]


def table_input(name: str, bucket: str, prefix: str, keys: list[str], columns: list[dict], symbols: list[str]) -> dict:
    location = f"s3://{bucket}/{prefix}"
    params = {
        "classification": "parquet", "EXTERNAL": "TRUE", "projection.enabled": "true",
        "projection.month.type": "date", "projection.month.format": "yyyy-MM",
        "projection.month.range": "2024-01,NOW", "projection.month.interval": "1",
        "projection.month.interval.unit": "MONTHS",
        "storage.location.template": location + "".join(f"{k}=${{{k}}}/" for k in keys),
    }
    if "symbol" in keys:
        params.update({"projection.symbol.type": "enum", "projection.symbol.values": ",".join(symbols)})
    return {
        "Name": name, "TableType": "EXTERNAL_TABLE", "Parameters": params,
        "PartitionKeys": [{"Name": k, "Type": "string"} for k in keys],
        "StorageDescriptor": {
            "Columns": columns, "Location": location,
            "InputFormat": "org.apache.hadoop.hive.ql.io.parquet.MapredParquetInputFormat",
            "OutputFormat": "org.apache.hadoop.hive.ql.io.parquet.MapredParquetOutputFormat",
            "SerdeInfo": {"SerializationLibrary": "org.apache.hadoop.hive.ql.io.parquet.serde.ParquetHiveSerDe"},
        },
    }


def main() -> int:
    s = get_settings()
    glue = boto3.client("glue", region_name=s.aws_region)
    try:
        glue.create_database(DatabaseInput={"Name": DATABASE})
    except glue.exceptions.AlreadyExistsException:
        pass
    for name, (prefix, keys) in TABLES.items():
        schemas = sample_schemas(s.s3_bucket, prefix)
        if not schemas:
            print(f"  [skip] {name}: no Parquet under s3://{s.s3_bucket}/{prefix} yet")
            continue
        cols = merged_columns(schemas, keys)
        ti = table_input(name, s.s3_bucket, prefix, keys, cols, s.symbol_list)
        try:
            glue.create_table(DatabaseName=DATABASE, TableInput=ti)
            verb = "created"
        except glue.exceptions.AlreadyExistsException:
            glue.update_table(DatabaseName=DATABASE, TableInput=ti)
            verb = "updated"
        print(f"  [ok] {DATABASE}.{name} {verb}: {len(cols)} columns + partitions {keys}")
    boto3.client("athena", region_name=s.aws_region).update_work_group(
        WorkGroup="primary", ConfigurationUpdates={"ResultConfigurationUpdates": {
            "OutputLocation": f"s3://{s.s3_bucket}/athena-results/"}})
    print(f"  [ok] Athena results -> s3://{s.s3_bucket}/athena-results/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
