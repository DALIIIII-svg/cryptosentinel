"""Inference script for the scikit-learn SageMaker container (packed in model.tar.gz under code/).

Input: text/csv, one row per minute and coin, the 9 columns of ml.anomaly.ANOMALY_FEATURES.
Output: one number per row = the negated Isolation Forest score (higher = more unusual),
exactly what LocalScorer.forest_scores() computes.
"""
import io
import os

import joblib
import numpy as np


def model_fn(model_dir):
    return joblib.load(os.path.join(model_dir, "model.joblib"))


def input_fn(body, content_type):
    if content_type != "text/csv":
        raise ValueError(f"unsupported content type {content_type}")
    text = body.decode() if isinstance(body, (bytes, bytearray)) else body
    return np.loadtxt(io.StringIO(text), delimiter=",", ndmin=2).astype(np.float32)


def predict_fn(x, model):
    return -model.score_samples(x)


def output_fn(prediction, accept):
    return "\n".join(repr(float(v)) for v in prediction), "text/csv"
