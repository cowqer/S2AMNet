"""Evaluate a checkpoint and optionally export qualitative examples."""

import argparse
import json
from pathlib import Path

import torch

from config import build_model, load_config
from dataset.dataset_tools import Evaluator, FSSDataset
from util.util_tools import AverageMeter, Logger, MyCommon
from util.visualization import save_episode


class Runner:
    def __init__(self, args):
        self.args = args
        self.device = MyCommon.gpu_setup(args.use_gpu, args.gpuid)
        Logger.initialize(args, training=False)
        args.pretrained = False  # the checkpoint supplies every model weight
        self.model = build_model(args).to(self.device)
        state = torch.load(args.load, map_location=self.device, weights_only=True)
        state = {key.removeprefix("module."): value for key, value in state.items()}
        self.model.load_state_dict(state)
        self.model.eval()
        FSSDataset.initialize(args.img_size, args.datapath, args.preprocess.get("mask_dir"))
        self.loader = FSSDataset.build_dataloader(
            args.benchmark, args.bsz, args.test_nworker, args.fold, "val", args.shot,
            use_mask=args.mask, mask_num=args.mask_num,
        )
        Logger.log_params(self.model)

    @torch.no_grad()
    def test(self, visualize=False, classes=None, limit=30):
        meter = AverageMeter(self.loader.dataset, device=self.device)
        saved = 0
        for batch_index, batch in enumerate(self.loader):
            batch = MyCommon.to_cuda(batch, self.device)
            prediction = self.model.predict_nshot(batch)
            intersection, union = Evaluator.classify_prediction(prediction, batch)
            meter.update(intersection, union, batch["class_id"], None)
            if visualize:
                for index in range(prediction.shape[0]):
                    class_id = int(batch["class_id"][index])
                    if classes is not None and class_id not in classes:
                        continue
                    if saved >= limit:
                        break
                    save_episode(batch, prediction, index, Path(Logger.logpath) / "visualizations",
                                 batch_index * self.args.bsz + index)
                    saved += 1
            meter.write_process(batch_index, len(self.loader), -1, write_batch_idx=50)
        miou, fb_iou, class_ious, class_ids = meter.compute_iou_class()
        result = {
            "dataset": self.args.benchmark, "fold": self.args.fold, "shot": self.args.shot,
            "checkpoint": self.args.load, "unit": "percent",
            "mIoU": float(miou), "FB-IoU": float(fb_iou),
            "per_class": {
                f"class_{int(cid)}": float(iou) * 100
                for cid, iou in zip(class_ids, class_ious)
            },
        }
        output = Path(Logger.logpath) / "results.json"
        output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        Logger.info(f"mIoU={float(miou):.2f}% | FB-IoU={float(fb_iou):.2f}% | visualizations={saved}")
        for name, value in result["per_class"].items():
            Logger.info(f"  {name}: {value:.2f}%")
        Logger.info(f"Results: {output}")
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test S2AM-Net")
    parser.add_argument("config", help="YAML configuration")
    parser.add_argument("weights", help="Checkpoint path")
    parser.add_argument("shot", type=int, nargs="?", help="Override YAML shot (1 or 5)")
    parser.add_argument("--visualize", action="store_true", help="Save support/query/GT/prediction panels")
    parser.add_argument("--class", type=int, nargs="+", dest="classes", help="Class IDs to visualize")
    parser.add_argument("--visualize-limit", type=int, default=30, help="Maximum panels to save")
    parser.add_argument("--datapath", help="Override YAML dataset path")
    cli = parser.parse_args()
    if cli.visualize_limit < 0:
        parser.error("--visualize-limit must be non-negative")
    args = load_config(cli.config, weights=cli.weights, shot=cli.shot, datapath=cli.datapath)
    MyCommon.fix_randseed(0)
    Runner(args).test(cli.visualize or bool(cli.classes),
                      set(cli.classes) if cli.classes else None, cli.visualize_limit)
