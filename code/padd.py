"""Score distance–speech features or one video with the PADD MLP."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "benchmark"
MODEL = ROOT / "code" / "padd.json"
COLUMNS = ["c50_var", "snr_var", "snr_entropy", "c50_entropy"]


def read_table(path):
    df = pd.read_csv(path, dtype={"video": str})
    required = {"video", *COLUMNS}
    if missing := required.difference(df.columns):
        raise ValueError(f"{path} is missing {sorted(missing)}")
    if df.video.isna().any() or df.video.duplicated().any():
        raise ValueError(f"{path} needs a unique video ID per row.")
    if "label" in df and not df.label.isin([0, 1]).all():
        raise ValueError(f"{path} labels must be 0 or 1.")
    valid = df.dropna(subset=COLUMNS)
    print(f"{path.stem}: {len(valid)}/{len(df)} complete rows")
    if valid.empty:
        raise ValueError(f"{path} contains no complete feature rows.")
    return valid


def features(df):
    x = df[COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("Variances and entropies must be finite and nonnegative.")
    ratio = x[:, 1] / (np.abs(x[:, 0]) + 1e-10)
    return np.clip(np.column_stack((x, ratio)), -1e4, 1e4)


def logits(df, model_path):
    """Return the classifier output before the final sigmoid."""
    params = json.loads(model_path.read_text())
    if params["features"] != COLUMNS + ["variance_ratio"]:
        raise ValueError("Unexpected feature order.")
    x = (features(df) - params["center"]) / params["scale"]
    hidden = expit(x @ params["w1"] + params["b1"])
    return (hidden @ params["w2"] + params["b2"]).ravel()


def predict(df, model_path):
    return expit(logits(df, model_path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL, help="PADD JSON weights")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument(
        "--features", type=Path, help="Score a CSV with optional labels."
    )
    inputs.add_argument(
        "--video", type=Path, help="Score one video. See code/README.md."
    )
    parser.add_argument("--retina", type=Path, help="Path to Resnet50_Final.pth")
    parser.add_argument("--stems", nargs=2, type=Path, metavar=("SPEECH", "NOISE"))
    parser.add_argument(
        "--output", type=Path, help="Write per-video scores to a new CSV."
    )
    args = parser.parse_args()
    if args.video and not args.retina:
        parser.error("--video requires --retina")
    if not args.video and (args.stems or args.retina):
        parser.error("--stems and --retina require --video")
    if args.output and args.output.exists():
        parser.error("Choose a new --output file to avoid overwriting data.")
    if args.video:
        from video import extract

        row = extract(args.video, args.retina, args.stems)
        sets = {"video": pd.DataFrame([dict(video=args.video.name, **row)])}
    elif args.features:
        sets = {args.features.stem: read_table(args.features)}
    else:
        sets = {
            name: read_table(BENCHMARK / f"{name}.csv")
            for name in ("df24_test", "rw_test")
        }
    scores = []
    for name, frame in sets.items():
        raw = logits(frame, args.model)
        pred = expit(raw)
        if "label" in frame and frame.label.nunique() == 2:
            print(f"{name} ROC-AUC = {roc_auc_score(frame.label, pred):.4f}")
        elif not args.output or args.video:
            for video, probability in zip(frame.video, pred):
                print(f"{video} fake_score = {probability:.6f}")
        scores.append(frame.assign(split=name, fake_score=pred, padd_logit=raw))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(scores).to_csv(args.output, index=False, mode="x")


if __name__ == "__main__":
    main()
