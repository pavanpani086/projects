"""Offline inference. The demo ships only the fitted artifacts listed below."""

import hashlib
import io
from pathlib import Path

import joblib
import pandas as pd

HERE = Path(__file__).resolve().parent
DIGESTS = {
    "default": "10b0e4b7d90be2327f6655bee607c3c26b5653396d0683bd502648666d46e5e6",
    "score_reduced": "943ab33c9903bc7c9719fb5ee9fef5a07c4749acc0dbaeb9185c469072dd460f",
    "score_compact": "968ffd2e79bb100aaf1a9e70788ab959169dedf243d0b453afa4ac9e484fb3b7",
    "approval": "40f0380cc424bf3aeae3026b4a17c0b229b06d8445b914bb2f68fe1870e1d175",
}


def load_bundle(name):
    digest = DIGESTS[name]
    contents = (HERE / "models" / (name + ".joblib")).read_bytes()
    if hashlib.sha256(contents).hexdigest() != digest:
        raise RuntimeError(
            "Model verification failed. Restore the original model artifact."
        )
    artifact = joblib.load(io.BytesIO(contents))
    if artifact["task"] != name.split("_")[0]:
        raise ValueError("The selected pipeline has a different target.")
    return artifact


def infer(artifact, fields):
    columns = artifact["input_columns"]
    if set(columns) != set(fields):
        raise ValueError("Input fields do not match the fitted model.")
    if any(pd.isna(value) for value in fields.values()):
        raise ValueError("Complete each field to see the prediction.")
    if artifact["task"] == "default":
        if fields["person_income"] <= 0 or fields["loan_amnt"] <= 0:
            raise ValueError("Enter a positive income and loan amount.")
        for key, label in [
            ("person_emp_length", "Employment"),
            ("cb_person_cred_hist_length", "Credit history"),
        ]:
            # Match the duration rule in the fitted CreditFeatures transformer.
            limit = fields["person_age"] - 14
            if fields[key] > limit:
                raise ValueError(
                    f"{label} exceeds the model’s limit of {limit} years for this age."
                )
    frame = pd.DataFrame([fields], columns=columns)
    pipeline = artifact["pipeline"]
    if artifact["task"] == "score":
        return {"value": float(pipeline.predict(frame)[0])}
    value = float(pipeline.predict_proba(frame)[0, 1])
    threshold = float(artifact["threshold"])
    label = int(value >= threshold)
    return {
        "value": value,
        "threshold": threshold,
        "label": label,
        "outcome": artifact["class_meaning"][str(label)],
    }
