"""AWS Glue (Spark) job: live raw zone -> processed Parquet. Runs in Glue, not on the laptop.

  raw/prices.klines/dt=.../hour=.../*.jsonl.gz  ->  processed/live_klines/symbol=X/month=YYYY-MM/
  raw/news.raw/dt=.../hour=.../*.jsonl.gz       ->  processed/live_news/month=YYYY-MM/

The collectors' s3-sink writes the raw files every minute. This job deduplicates them
(the same candle can arrive from the WebSocket and from the REST gap fill: REST wins, like
processing.raw_to_parquet) and rewrites only the partitions that have data (idempotent).
Argument: --bucket <name>
"""
import sys

from awsglue.utils import getResolvedOptions
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

args = getResolvedOptions(sys.argv, ["bucket"])
bucket = args["bucket"]
spark = SparkSession.builder.getOrCreate()
spark.conf.set("spark.sql.session.timeZone", "UTC")
spark.conf.set("spark.sql.sources.partitionOverwriteMode", "dynamic")

KLINE_COLUMNS = ["symbol", "open_time", "close_time", "open", "high", "low", "close", "volume",
                 "quote_volume", "n_trades", "taker_buy_base", "taker_buy_quote", "source"]
NEWS_COLUMNS = ["news_id", "published_at", "source", "title", "summary", "url", "coins"]


def month(col):
    return F.date_format(F.from_unixtime(F.col(col) / 1000), "yyyy-MM")


def existing(df, cols):
    return [c for c in cols if c in df.columns]


# ---- candles -----------------------------------------------------------------
k = spark.read.json(f"s3://{bucket}/raw/prices.klines/")
rank = F.when(F.col("source") == "hist", 0).when(F.col("source") == "rest", 1).otherwise(2)
best = Window.partitionBy("symbol", "open_time").orderBy(rank)
k = (k.select(*existing(k, KLINE_COLUMNS))
      .withColumn("_r", F.row_number().over(best)).filter("_r = 1").drop("_r")
      .withColumn("month", month("open_time")))
k.write.mode("overwrite").partitionBy("symbol", "month").parquet(f"s3://{bucket}/processed/live_klines/")
print("live_klines rows:", k.count())

# ---- news --------------------------------------------------------------------
n = spark.read.json(f"s3://{bucket}/raw/news.raw/")
latest = Window.partitionBy("news_id").orderBy(F.col("published_at").desc())
n = (n.select(*existing(n, NEWS_COLUMNS))
      .withColumn("_r", F.row_number().over(latest)).filter("_r = 1").drop("_r")
      .withColumn("month", month("published_at")))
n.write.mode("overwrite").partitionBy("month").parquet(f"s3://{bucket}/processed/live_news/")
print("live_news rows:", n.count())
