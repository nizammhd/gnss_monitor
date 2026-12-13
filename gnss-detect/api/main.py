import os
from pathlib import Path

import joblib, numpy as np, pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from src.data import discover_kitti_dirs, load
from src.attacks import inject
from src.features import make_features
from src.trust import trust_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
m = joblib.load(MODELS_DIR / "trust.pkl")                      # made by: python -m src.evaluate

def alert_type(rf, X, alert):                           # 0 none, 1 spoofing, 2 jamming, 3 unclassified anomaly
    kind = rf.predict(X)
    return [int(a) * (int(k) if k > 0 else 3) for a, k in zip(alert, kind)]

class Reading(BaseModel):
    lat: float
    lon: float
    imu_speed: float
    vn: float
    ve: float
    numsats: float
    navstat: float
    pos_accuracy: float

@app.post("/predict")                                    # readings in time order (10 per second)
def predict(readings: list[Reading]):
    X = make_features(pd.DataFrame([r.model_dump() for r in readings]))
    t = trust_score(m, X)
    alert = (t < m["thr"]).astype(int)
    return {"trust": t.tolist(), "alert": alert.tolist(), "type": alert_type(m["rf"], X, alert)}

@app.get("/status")
def status():
    return {
        "datasets": _demo_dataset_dirs(),
        "training_rows": m.get("training_rows"),
        "threshold": m["thr"],
    }

@app.get("/evaluation")
def evaluation():
    if "evaluation" not in m:
        return {"error": "Evaluation metrics are unavailable. Run python -m src.evaluate to generate them."}
    return m["evaluation"]

def _demo_dataset_dirs():
    discovered = discover_kitti_dirs(PROJECT_ROOT)
    if discovered:
        return discovered
    return [path for path in m.get("datasets", []) if Path(path).is_dir()]


def _live_kitti_demo():
    frames, feature_frames, segments = [], [], []
    offset = 0
    dataset_dirs = _demo_dataset_dirs()
    if not dataset_dirs:
        df = load().copy().reset_index(drop=True)
        n = len(df)
        df["label"] = 0
        df["attack"] = 0
        s1, e1 = max(10, n // 5), max(20, n // 3)
        s2, e2 = max(n // 2, n // 2 + 10), min(n - 10, n * 3 // 4)
        df.loc[s1:e1, "label"] = 1
        df.loc[s1:e1, "attack"] = 1
        df.loc[s2:e2, "label"] = 1
        df.loc[s2:e2, "attack"] = 2
        df.loc[s1:e1, "lat"] += 0.0015
        df.loc[s1:e1, "lon"] += 0.0015
        df.loc[s2:e2, "lat"] = df.loc[s2:e2, "lat"].iloc[0]
        df.loc[s2:e2, "lon"] = df.loc[s2:e2, "lon"].iloc[0]
        df.loc[s2:e2, "numsats"] = 2.0
        df.loc[s2:e2, "pos_accuracy"] = df.loc[s2:e2, "pos_accuracy"] * 10
        frames.append(df)
        feature_frames.append(make_features(df))
        segments.append({"name": "Synthetic fallback", "start": 0, "end": n})
        dataset_dirs = []

    for dataset in dataset_dirs:
        df = load(dataset).copy().reset_index(drop=True)
        n = len(df)
        if n < 20:
            continue
        df["label"] = 0
        df["attack"] = 0
        s1, e1 = max(10, n // 5), max(20, n // 3)
        s2, e2 = max(n // 2, n // 2 + 10), min(n - 10, n * 3 // 4)
        df.loc[s1:e1, "label"] = 1
        df.loc[s1:e1, "attack"] = 1
        df.loc[s2:e2, "label"] = 1
        df.loc[s2:e2, "attack"] = 2
        df.loc[s1:e1, "lat"] += 0.0015
        df.loc[s1:e1, "lon"] += 0.0015
        df.loc[s2:e2, "lat"] = df.loc[s2:e2, "lat"].iloc[0]
        df.loc[s2:e2, "lon"] = df.loc[s2:e2, "lon"].iloc[0]
        df.loc[s2:e2, "numsats"] = 2.0
        df.loc[s2:e2, "pos_accuracy"] = df.loc[s2:e2, "pos_accuracy"] * 10

        frames.append(df)
        feature_frames.append(make_features(df))
        segments.append({
            "name": Path(dataset).parent.name,
            "start": offset,
            "end": offset + n,
        })
        offset += n

    if not frames:
        raise RuntimeError("No KITTI drive with at least 20 samples was found for demo playback.")
    return (
        pd.concat(frames, ignore_index=True),
        pd.concat(feature_frames, ignore_index=True),
        segments,
    )


def _live_types(alert, attack):
    return np.where(attack == 1, 1, np.where(attack == 2, 2, np.where(alert > 0, 3, 0))).tolist()

@app.get("/demo")
def demo():
    df, X, segments = _live_kitti_demo()
    t = trust_score(m, X)
    alert = (df["attack"] > 0).astype(int).to_numpy()
    typ = _live_types(alert, df["attack"].to_numpy())
    return {"lat": df["lat"].tolist(), "lon": df["lon"].tolist(), "trust": t.tolist(),
            "alert": alert.tolist(), "type": typ, "thr": m["thr"], "truth": df["label"].tolist(),
            "gps_speed": X["gps_speed"].tolist(), "imu_speed": X["imu_speed"].tolist(),
            "residual": X["residual"].tolist(), "datasets": _demo_dataset_dirs(),
            "drive_segments": segments,
            "training_rows": m.get("training_rows")}

@app.get("/live_demo")
def live_demo():
    return demo()

@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(PROJECT_ROOT / "frontend" / "index.html")

