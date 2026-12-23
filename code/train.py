"""Fit a new PADD head on a separate, training-authorized feature table."""

import argparse
import json
from pathlib import Path

from padd import COLUMNS, features, read_table
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import RobustScaler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=67)
    parser.add_argument("--alpha", type=float, default=1.0)
    args = parser.parse_args()
    train = read_table(args.train)
    if "label" not in train or train.label.nunique() != 2:
        parser.error("Training requires both real and fake labels.")
    scaler = RobustScaler()
    x = scaler.fit_transform(features(train))
    model = MLPClassifier(
        hidden_layer_sizes=(8,),
        activation="logistic",
        solver="lbfgs",
        alpha=args.alpha,
        random_state=args.seed,
        max_iter=2000,
    )
    model.fit(x, train.label.to_numpy())
    params = {
        "features": COLUMNS + ["variance_ratio"],
        "center": scaler.center_,
        "scale": scaler.scale_,
        "w1": model.coefs_[0],
        "b1": model.intercepts_[0],
        "w2": model.coefs_[1],
        "b2": model.intercepts_[1],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as out:
        json.dump(params, out, default=lambda x: x.tolist(), allow_nan=False, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
