"""Shared YAML configuration for preprocessing, training and evaluation."""

from argparse import Namespace
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent


def load_config(path, *, weights=None, shot=None, datapath=None):
    path = Path(path).expanduser().resolve()
    with path.open(encoding="utf-8") as stream:
        values = yaml.safe_load(stream)
    if not isinstance(values, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")

    model = values.pop("model", None)
    if model is not None:
        if not isinstance(model, dict):
            raise ValueError("model must be a YAML mapping")
        for key, value in model.items():
            name = "net_name" if key == "name" else key
            if name in values and values[name] != value:
                raise ValueError(f"Conflicting model setting: {name}")
            values[name] = value

    values.setdefault("net_name", "S2AM_Net")
    values.setdefault("nworker", 8)
    values.setdefault("val_nworker", 0)
    values.setdefault("test_nworker", 0)
    values.setdefault("shot", 1)
    values.setdefault("mask", True)
    values.setdefault("mask_num", 128)
    values.setdefault("img_size", 256)
    values.setdefault("use_gpu", True)
    values.setdefault("preprocess", {})
    if not isinstance(values["preprocess"], dict):
        raise ValueError("preprocess must be a YAML mapping")
    if datapath is not None:
        values["datapath"] = datapath
    required = ("datapath", "benchmark", "fold", "backbone", "gpuid", "bsz")
    missing = [key for key in required if key not in values]
    if missing:
        raise ValueError(f"Missing YAML settings: {', '.join(missing)}")
    if weights is not None:
        values["load"] = str(Path(weights).expanduser().resolve())
    if shot is not None:
        values["shot"] = shot
    if values["shot"] < 1:
        raise ValueError("shot must be >= 1")
    if values["backbone"] not in {"vgg16", "resnet50", "resnet101"}:
        raise ValueError("backbone must be vgg16, resnet50, or resnet101")
    if values["fold"] not in (0, 1, 2):
        raise ValueError("fold must be 0, 1, or 2")
    if values.get("benchmark") not in {"isaid", "dlrsd-mining", "dlrsd"}:
        raise ValueError("benchmark must be isaid, dlrsd-mining, or dlrsd")
    resolved_data = Path(values["datapath"]).expanduser()
    if not resolved_data.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {values['datapath']} (set datapath in YAML or pass --datapath)"
        )
    values["datapath"] = str(resolved_data.resolve())
    values["config_path"] = str(path)
    values["config_name"] = path.stem
    return Namespace(**values)


def build_model(args):
    from net import S2AM_Net

    if args.net_name != "S2AM_Net":
        raise ValueError(f"Unknown model {args.net_name!r}; available: S2AM_Net")
    return S2AM_Net(args)
