"""AWS Lambda: live raw zone -> processed Parquet (the managed "processing" step of the pipeline).

  raw/prices.klines/dt=.../hour=.../*.jsonl.gz  ->  processed/live_klines/symbol=X/month=YYYY-MM/data.parquet
  raw/news.raw/dt=.../hour=.../*.jsonl.gz       ->  processed/live_news/month=YYYY-MM/data.parquet

The collectors' s3-sink writes raw files every minute. This function reads the last N hours of
them (event {"hours": 3}, default) or everything ({"all": true}), removes duplicates (the same
candle can come from the WebSocket and the REST gap fill: REST wins) and merges them into the
monthly Parquet files. Idempotent: running it twice gives the same files.
Runtime: Python 3.12 + the AWS-managed "AWS SDK for pandas" layer (pandas, pyarrow).
Environment: BUCKET.
"""
import gzip
import io
import json
import os
from datetime import datetime, timedelta, timezone

import boto3
import pandas as pd

s3 = boto3.client("s3")
BUCKET = os.environ["BUCKET"]
KLINE_COLUMNS = ["symbol", "open_time", "close_time", "open", "high", "low", "close", "volume",
                 "quote_volume", "n_trades", "taker_buy_base", "taker_buy_quote", "source"]
NEWS_COLUMNS = ["news_id", "published_at", "source", "title", "summary", "url", "coins"]
SOURCE_RANK = {"hist": 0, "rest": 1, "ws": 2}


def prefixes(topic, hours, everything):
    if everything:
        return [f"raw/{topic}/"]
    now = datetime.now(timezone.utc)
    return sorted({f"raw/{topic}/dt={t:%Y-%m-%d}/hour={t:%H}/" for t in (now - timedelta(hours=h) for h in range(hours + 1))})


def read_raw(topic, hours, everything):
    rows, files = [], 0
    for prefix in prefixes(topic, hours, everything):
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=prefix):
            for obj in page.get("Contents", []):
                if not obj["Key"].endswith(".jsonl.gz"):
                    continue
                body = s3.get_object(Bucket=BUCKET, Key=obj["Key"])["Body"].read()
                rows += [json.loads(line) for line in gzip.decompress(body).splitlines() if line.strip()]
                files += 1
    return pd.DataFrame(rows), files


def read_parquet(key):
    try:
        return pd.read_parquet(io.BytesIO(s3.get_object(Bucket=BUCKET, Key=key)["Body"].read()))
    except s3.exceptions.NoSuchKey:
        return None


def write_parquet(key, df):
    buf = io.BytesIO()
    df.to_parquet(buf, index=False, compression="snappy")
    s3.put_object(Bucket=BUCKET, Key=key, Body=buf.getvalue())


def month_of(ms):
    return pd.to_datetime(ms, unit="ms", utc=True).dt.strftime("%Y-%m")


def klines(hours, everything):
    df, files = read_raw("prices.klines", hours, everything)
    if df.empty:
        return {"files": files, "rows": 0, "partitions": 0}
    df = df[[c for c in KLINE_COLUMNS if c in df.columns]].copy()
    df["month"] = month_of(df["open_time"])
    written = 0
    for (sym, month), part in df.groupby(["symbol", "month"]):
        key = f"processed/live_klines/symbol={sym}/month={month}/data.parquet"
        old = read_parquet(key)
        part = part.drop(columns=["symbol", "month"])   # they are the folder names (partitions)
        merged = part if old is None else pd.concat([old, part], ignore_index=True)
        merged = (merged.assign(_r=merged["source"].map(SOURCE_RANK).fillna(9))
                        .sort_values(["open_time", "_r"]).drop_duplicates("open_time")
                        .drop(columns="_r").reset_index(drop=True))
        write_parquet(key, merged)
        written += 1
    return {"files": files, "rows": len(df), "partitions": written}


def news(hours, everything):
    df, files = read_raw("news.raw", hours, everything)
    if df.empty:
        return {"files": files, "rows": 0, "partitions": 0}
    df = df[[c for c in NEWS_COLUMNS if c in df.columns]].copy()
    df["month"] = month_of(df["published_at"])
    written = 0
    for month, part in df.groupby("month"):
        key = f"processed/live_news/month={month}/data.parquet"
        old = read_parquet(key)
        part = part.drop(columns=["month"])
        merged = part if old is None else pd.concat([old, part], ignore_index=True)
        merged = merged.drop_duplicates("news_id", keep="last").reset_index(drop=True)
        write_parquet(key, merged)
        written += 1
    return {"files": files, "rows": len(df), "partitions": written}


def handler(event, context):
    event = event or {}
    hours, everything = int(event.get("hours", 3)), bool(event.get("all", False))
    result = {"klines": klines(hours, everything), "news": news(hours, everything)}
    print(json.dumps(result))
    return result
