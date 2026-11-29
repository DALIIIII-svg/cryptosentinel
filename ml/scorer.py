"""One interface for both models, so the rest of the system never knows where they run.

  LocalScorer      loads the files written by `make train-vol` / `make train-anomaly` (models/)
  SageMakerScorer  same thresholds, but both models are called on SageMaker endpoints (SCORER=sagemaker)

score(features) takes feature rows (dicts or a DataFrame from processing.features) and returns
one row per input with:
  anomaly_score, anomaly_threshold, is_anomaly   (live detector "rule_first": the z-rule, plus the forest's
                                                  rarest cases; alert budget from training)
  z_5m                                           (5-minute move in usual-move units, signed)
  iforest_score
  vol_forecast_pct                               (expected volatility over the next 60 min, in %)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from common.config import get_settings
from common.log import get_logger
from ml.anomaly import ANOMALY_FEATURES, anomaly_frame, combined_score, rule_score
from ml.data import MODELS_DIR, symbol_codes
from processing.features import FEATURE_COLUMNS

log = get_logger("scorer")


def _missing(d: Path, files: tuple[str, ...]) -> None:
    missing = [p for p in files if not (d / p).exists()]
    if missing:
        raise FileNotFoundError(f"missing {missing} in {d}: run `make train` first")


class LocalScorer:
    """Both models run inside this process (files in models/)."""

    def __init__(self, models_dir: Path | str = MODELS_DIR):
        d = Path(models_dir)
        _missing(d, ("anomaly_iforest.joblib", "anomaly_meta.json", "vol_xgb.json", "vol_meta.json"))
        self._load_meta(d)
        self.forest = joblib.load(d / "anomaly_iforest.joblib")
        self.vol = xgb.Booster()
        self.vol.load_model(d / "vol_xgb.json")

    def _load_meta(self, d: Path) -> None:
        """Thresholds and feature order: needed whichever way the models are served."""
        self.anomaly_meta = json.loads((d / "anomaly_meta.json").read_text())
        self.vol_meta = json.loads((d / "vol_meta.json").read_text())
        thr = self.anomaly_meta["thresholds"]
        self.detector = self.anomaly_meta.get("live_detector", "combined")
        if self.detector == "rule_first" and "rule_first_rule" in thr:
            self.thr_rule, self.thr_forest = float(thr["rule_first_rule"]), float(thr["rule_first_forest"])
            self.threshold = 1.0
        else:
            self.detector = "combined"
            self.threshold = float(thr["combined"])
        self.scale = self.anomaly_meta.get("scale", {})

    # The two model calls; SageMakerScorer replaces only these.
    def forest_scores(self, x: np.ndarray) -> np.ndarray:
        """Higher = more unusual (the negated Isolation Forest score)."""
        return -self.forest.score_samples(x)

    def vol_log_rv(self, x: np.ndarray) -> np.ndarray:
        return self.vol.predict(xgb.DMatrix(x, feature_names=self.vol_meta["features"]))

    def score(self, rows) -> pd.DataFrame:
        f = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(list(rows))
        f = f.reset_index(drop=True)
        a = anomaly_frame(f)
        rule = rule_score(a)
        forest = np.asarray(self.forest_scores(a[ANOMALY_FEATURES].to_numpy(np.float32)), dtype=float)
        if self.detector == "rule_first":
            comb = np.maximum(rule / self.thr_rule, forest / self.thr_forest)
        else:
            comb = combined_score(rule, forest, self.scale)
        x = np.column_stack([f[FEATURE_COLUMNS].to_numpy(np.float32), symbol_codes(f["symbol"]).astype(np.float32)])
        log_rv = np.asarray(self.vol_log_rv(x), dtype=float)
        return pd.DataFrame({
            "symbol": f["symbol"], "open_time": f["open_time"],
            "anomaly_score": comb, "anomaly_threshold": self.threshold, "is_anomaly": comb > self.threshold,
            "z_5m": a["r5n"].to_numpy(float), "iforest_score": forest,
            "vol_forecast_pct": np.exp(log_rv) * 100,
        })


def to_csv_payload(x: np.ndarray) -> str:
    """Rows of numbers -> CSV body for the SageMaker containers (NaN written as 'nan')."""
    return "\n".join(",".join("nan" if not np.isfinite(v) else repr(float(v)) for v in row) for row in x)


def parse_predictions(body: bytes | str, n: int) -> np.ndarray:
    """Endpoint answer (CSV on one line or one per row, or a JSON list) -> n floats."""
    text = body.decode() if isinstance(body, bytes) else body
    text = text.strip()
    if text.startswith("["):
        vals = np.asarray(json.loads(text), dtype=float).ravel()
    else:
        vals = np.asarray([float(t) for t in text.replace("\n", ",").split(",") if t.strip()], dtype=float)
    if len(vals) != n:
        raise ValueError(f"endpoint returned {len(vals)} values for {n} rows")
    return vals


class SageMakerScorer(LocalScorer):
    """Same thresholds and outputs as LocalScorer; the two models run in SageMaker endpoints.
    The z-rule is plain arithmetic and stays here (no reason to pay a network call for it)."""

    def __init__(self, models_dir: Path | str = MODELS_DIR, runtime=None):
        d = Path(models_dir)
        _missing(d, ("anomaly_meta.json", "vol_meta.json"))
        self._load_meta(d)
        s = get_settings()
        if runtime is None:
            import boto3
            runtime = boto3.client("sagemaker-runtime", region_name=s.aws_region)
        self.runtime = runtime
        self.vol_endpoint, self.anomaly_endpoint = s.sm_vol_endpoint, s.sm_anomaly_endpoint

        self.models_dir = d
        self._local: LocalScorer | None = None
        self.fallbacks = 0

    def _invoke(self, endpoint: str, x: np.ndarray, retries: int = 3) -> np.ndarray:
        """Call an endpoint; a serverless cold start or a throttled request is retried."""
        for attempt in range(1, retries + 1):
            try:
                resp = self.runtime.invoke_endpoint(EndpointName=endpoint, ContentType="text/csv",
                                                    Accept="text/csv", Body=to_csv_payload(x))
                return parse_predictions(resp["Body"].read(), len(x))
            except Exception as exc:  # noqa: BLE001 - any failure: retry, then report
                first_line = str(exc).strip().splitlines()[0][:300] if str(exc).strip() else type(exc).__name__
                if attempt == retries:
                    raise RuntimeError(f"{endpoint}: {first_line}") from exc
                log.warning("%s attempt %d/%d failed (%s), retrying", endpoint, attempt, retries, first_line)
                time.sleep(2 * attempt)
        raise AssertionError("unreachable")

    def _local_scorer(self) -> LocalScorer | None:
        if self._local is None:
            try:
                self._local = LocalScorer(self.models_dir)
            except FileNotFoundError:
                return None
        return self._local

    def _call(self, endpoint: str, x: np.ndarray, local_method: str) -> np.ndarray:
        """Endpoint first; if it keeps failing, the same model from models/ so alerts never stop."""
        try:
            return self._invoke(endpoint, x)
        except RuntimeError as exc:
            local = self._local_scorer()
            if local is None:
                raise
            self.fallbacks += 1
            log.warning("endpoint failed, using the local model for this batch: %s", exc)
            return getattr(local, local_method)(x)

    def forest_scores(self, x: np.ndarray) -> np.ndarray:
        return self._call(self.anomaly_endpoint, x, "forest_scores")

    def vol_log_rv(self, x: np.ndarray) -> np.ndarray:
        return self._call(self.vol_endpoint, x, "vol_log_rv")


def get_scorer():
    return SageMakerScorer() if get_settings().scorer == "sagemaker" else LocalScorer()
