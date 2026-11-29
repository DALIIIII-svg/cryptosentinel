"""Plan B: models trained on EC2 (`make train`), served by SageMaker serverless endpoints.

  python -m ml.sagemaker_deploy deploy    package models/ -> S3 -> 2 serverless endpoints, then a parity test
      --only vol|anomaly        redeploy just one of them
      --instance ml.t2.medium   real-time endpoint instead of serverless (billed per HOUR: stop_session deletes it)
  python -m ml.sagemaker_deploy test      compare endpoint answers with the local models on real rows
  python -m ml.sagemaker_deploy delete    remove the endpoints, their configs and models

Endpoints (names in common/config.py):
  cs-vol-xgb          built-in SageMaker XGBoost container 3.2-0  (volatility forecast)
  cs-anomaly-iforest  SageMaker scikit-learn container 1.9-0      (Isolation Forest score)
Serverless = billed per request only: nothing to pay while idle, so they can stay deployed.
"""
from __future__ import annotations

import argparse
import io
import pickle
import tarfile
import time
from pathlib import Path

import boto3
import joblib
import numpy as np
import xgboost as xgb

from common.config import get_settings
from common.log import get_logger
from ml.data import MODELS_DIR

log = get_logger("sagemaker_deploy")

# SageMaker's own container images (account that hosts them, per region)
IMAGE_ACCOUNT = {"eu-north-1": "662702820516", "us-east-1": "683313688378", "us-west-2": "246618743249"}
XGB_TAG = "sagemaker-xgboost:3.2-0"
SKLEARN_TAG = "sagemaker-scikit-learn:1.9-0-cpu-py3"
MEMORY_MB = {"vol": 2048, "anomaly": 3072}
MAX_CONCURRENCY = 2


def image(region: str, tag: str) -> str:
    if region not in IMAGE_ACCOUNT:
        raise SystemExit(f"add the SageMaker image account for {region} in IMAGE_ACCOUNT")
    return f"{IMAGE_ACCOUNT[region]}.dkr.ecr.{region}.amazonaws.com/{tag}"


def tar_bytes(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def package(models_dir: Path) -> dict[str, bytes]:
    """models/ -> the two model.tar.gz archives SageMaker expects."""
    booster = xgb.Booster()
    booster.load_model(models_dir / "vol_xgb.json")
    # The container builds its input from CSV without column names: drop them from the model
    # (the order is fixed by vol_meta.json["features"], and the scorer sends that order).
    booster.feature_names = None
    booster.feature_types = None
    vol_tar = tar_bytes({"xgboost-model": pickle.dumps(booster)})

    forest = joblib.load(models_dir / "anomaly_iforest.joblib")
    buf = io.BytesIO()
    joblib.dump(forest, buf)
    code = (Path(__file__).parent / "sagemaker" / "iforest_inference.py").read_bytes()
    forest_tar = tar_bytes({"model.joblib": buf.getvalue(), "code/inference.py": code})
    return {"vol": vol_tar, "anomaly": forest_tar}


def delete(sm, name: str) -> None:
    try:
        sm.delete_endpoint(EndpointName=name)
        log.info("deleting endpoint %s ...", name)
        sm.get_waiter("endpoint_deleted").wait(EndpointName=name, WaiterConfig={"Delay": 10, "MaxAttempts": 60})
        log.info("deleted endpoint %s", name)
    except sm.exceptions.ClientError as exc:
        if "Could not find" not in str(exc):
            raise
    for fn, kw in (
                   (sm.delete_endpoint_config, {"EndpointConfigName": name}),
                   (sm.delete_model, {"ModelName": name})):
        try:
            fn(**kw)
            log.info("deleted %s %s", fn.__name__.replace("delete_", ""), name)
        except sm.exceptions.ClientError as exc:
            if "Could not find" not in str(exc) and "does not exist" not in str(exc):
                raise


def wait_in_service(sm, name: str) -> None:
    t0 = time.time()
    while True:
        st = sm.describe_endpoint(EndpointName=name)
        status = st["EndpointStatus"]
        if status == "InService":
            log.info("%s InService after %.0f s", name, time.time() - t0)
            return
        if status == "Failed":
            raise SystemExit(f"{name} failed: {st.get('FailureReason')}")
        time.sleep(20)


def deploy(only: str | None = None, instance: str | None = None) -> int:
    s = get_settings()
    region = s.aws_region
    session = boto3.Session(region_name=region)
    sm, s3 = session.client("sagemaker"), session.client("s3")
    account = session.client("sts").get_caller_identity()["Account"]
    role = f"arn:aws:iam::{account}:role/{s.sm_role_name}"
    stamp = time.strftime("%Y%m%d-%H%M%S")
    archives = package(MODELS_DIR)
    specs = {
        "vol": (s.sm_vol_endpoint, image(region, XGB_TAG), {}),
        # The scikit-learn container "pip installs" our script at start-up. Serverless runs it as a
        # non-root user who cannot write to the container's Python: install into /tmp instead, and
        # import the script straight from the model folder.
        "anomaly": (s.sm_anomaly_endpoint, image(region, SKLEARN_TAG),
                    {"SAGEMAKER_PROGRAM": "inference.py", "SAGEMAKER_SUBMIT_DIRECTORY": "/opt/ml/model/code",
                     "PIP_TARGET": "/tmp/pip-target", "PYTHONPATH": "/opt/ml/model/code",
                     # one worker: a second worker loading the model on its first request crashed (502)
                     "SAGEMAKER_MODEL_SERVER_WORKERS": "1"}),
    }
    if only:
        specs = {only: specs[only]}
    for kind, (name, img, env) in specs.items():
        key = f"sagemaker/{stamp}/{kind}/model.tar.gz"
        s3.put_object(Bucket=s.s3_bucket, Key=key, Body=archives[kind])
        log.info("uploaded s3://%s/%s (%d kB)", s.s3_bucket, key, len(archives[kind]) // 1024)
        delete(sm, name)          # redeploy = replace
        sm.create_model(ModelName=name, ExecutionRoleArn=role, PrimaryContainer={
            "Image": img, "ModelDataUrl": f"s3://{s.s3_bucket}/{key}", "Environment": env})
        variant = {"VariantName": "main", "ModelName": name}
        if instance:
            variant.update(InstanceType=instance, InitialInstanceCount=1)
        else:
            variant["ServerlessConfig"] = {"MemorySizeInMB": MEMORY_MB[kind], "MaxConcurrency": MAX_CONCURRENCY}
        sm.create_endpoint_config(EndpointConfigName=name, ProductionVariants=[variant])
        sm.create_endpoint(EndpointName=name, EndpointConfigName=name)
        log.info("creating %s endpoint %s (%s)", instance or "serverless", name, img.split("/")[-1])
    for name, _, _ in specs.values():
        wait_in_service(sm, name)
    return test()


def test(n: int = 20) -> int:
    """Same rows through the local models and the endpoints: the answers must match."""
    from ml.data import TEST_MONTHS, load_features
    from ml.scorer import LocalScorer, SageMakerScorer
    f = load_features(TEST_MONTHS[:1]).dropna().sample(n, random_state=0)
    local, remote = LocalScorer(), SageMakerScorer()
    t0 = time.time()
    a, b = local.score(f), remote.score(f)
    dt = time.time() - t0
    d_forest = float(np.max(np.abs(a["iforest_score"] - b["iforest_score"])))
    d_vol = float(np.max(np.abs(a["vol_forecast_pct"] - b["vol_forecast_pct"])))
    same_alerts = bool((a["is_anomaly"] == b["is_anomaly"]).all())
    print(f"\nParity on {n} real rows ({TEST_MONTHS[0]}), round trip {dt:.1f} s (first call may include a cold start):")
    print(f"  Isolation Forest score  max |local - endpoint| = {d_forest:.2e}")
    print(f"  Volatility forecast %   max |local - endpoint| = {d_vol:.2e}")
    print(f"  Same alert decisions: {same_alerts}")
    ok = d_forest < 1e-4 and d_vol < 1e-3 and same_alerts
    print("RESULT:", "PASS - set SCORER=sagemaker in .env.aws and restart the services" if ok else "FAIL")
    return 0 if ok else 1


def delete_all() -> int:
    s = get_settings()
    sm = boto3.client("sagemaker", region_name=s.aws_region)
    for name in (s.sm_vol_endpoint, s.sm_anomaly_endpoint):
        delete(sm, name)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["deploy", "test", "delete"])
    ap.add_argument("--only", choices=["vol", "anomaly"])
    ap.add_argument("--instance", help="e.g. ml.t2.medium for a real-time (hourly billed) endpoint")
    args = ap.parse_args()
    if args.action == "deploy":
        return deploy(args.only, args.instance)
    return {"test": test, "delete": delete_all}[args.action]()


if __name__ == "__main__":
    raise SystemExit(main())
