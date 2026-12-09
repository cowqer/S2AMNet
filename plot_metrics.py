"""Plot loss and IoU curves from a training run's metrics.csv."""

import argparse
import csv
from pathlib import Path


def plot_metrics(csv_path, output=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    csv_path = Path(csv_path)
    with csv_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"No epoch metrics in {csv_path}")
    epochs = [int(row["epoch"]) for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for axis, metric, title in zip(axes, ("loss", "miou"), ("Loss", "mIoU (%)")):
        for split in ("train", "val"):
            axis.plot(epochs, [float(row[f"{split}_{metric}"]) for row in rows], label=split)
        axis.set(xlabel="Epoch", title=title)
        axis.grid(alpha=0.25)
        axis.legend()
    fig.tight_layout()
    output = Path(output) if output else csv_path.with_name("metrics.png")
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("metrics_csv")
    parser.add_argument("--output")
    args = parser.parse_args()
    print(plot_metrics(args.metrics_csv, args.output))
