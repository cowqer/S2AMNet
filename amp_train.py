"""Train S2AM-Net with AMP using one YAML configuration."""

import argparse

import torch
from torch import amp

from config import build_model, load_config
from dataset.dataset_tools import Evaluator, FSSDataset
from util.util_tools import AverageMeter, Logger, MyCommon, MyOptim


class Runner:
    def __init__(self, args):
        self.args = args
        self.device = MyCommon.gpu_setup(args.use_gpu, args.gpuid)
        Logger.initialize(args, training=True)
        self.model = build_model(args).to(self.device)
        self.optimizer = MyOptim.get_finetune_optimizer(args, self.model)
        self.scaler = amp.GradScaler("cuda", enabled=self.device.type == "cuda")
        FSSDataset.initialize(args.img_size, args.datapath, args.preprocess.get("mask_dir"))
        self.train_loader = FSSDataset.build_dataloader(
            args.benchmark, args.bsz, args.nworker, args.fold, "train", args.shot,
            use_mask=args.mask, mask_num=args.mask_num,
        )
        self.val_loader = FSSDataset.build_dataloader(
            args.benchmark, args.bsz, args.val_nworker, args.fold, "val", args.shot,
            use_mask=args.mask, mask_num=args.mask_num,
        )
        Logger.log_params(self.model)

    def run_epoch(self, epoch, loader, training):
        self.model.train(training)
        meter = AverageMeter(loader.dataset, device=self.device)
        for index, batch in enumerate(loader):
            batch = MyCommon.to_cuda(batch, self.device)
            if training:
                self.optimizer.zero_grad()
            with torch.set_grad_enabled(training):
                with amp.autocast(self.device.type, enabled=self.device.type == "cuda"):
                    logits = self.model(
                        batch["query_img"], batch["support_imgs"].squeeze(1),
                        batch["support_labels"].squeeze(1),
                        query_mask=batch.get("query_mask") if self.args.mask else None,
                        support_masks=batch["support_masks"].squeeze(1) if self.args.mask else None,
                    )
                    loss = self.model.compute_objective(logits, batch["query_label"])
                if training:
                    self.scaler.scale(loss).backward()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
            prediction = logits.argmax(dim=1)
            intersection, union = Evaluator.classify_prediction(prediction, batch)
            meter.update(intersection, union, batch["class_id"], loss)
            meter.write_process(index, len(loader), epoch, write_batch_idx=50)
        miou, fb_iou = meter.compute_iou()
        return float(MyCommon.mean(meter.loss_buf)), float(miou), float(fb_iou)

    def train(self):
        best = float("-inf")
        try:
            for epoch in range(self.args.epoch_num):
                lr = MyOptim.adjust_learning_rate_poly(
                    self.args, self.optimizer, epoch, self.args.epoch_num
                )
                train = self.run_epoch(epoch, self.train_loader, training=True)
                val = self.run_epoch(epoch, self.val_loader, training=False)
                if val[1] > best:
                    best = val[1]
                    Logger.save_model_miou(self.model, epoch, best)
                Logger.record_epoch(epoch, lr, train, val, best)
        finally:
            Logger.tbd_writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train S2AM-Net")
    parser.add_argument("config", help="YAML configuration")
    parser.add_argument("--datapath", help="Override YAML dataset path")
    cli = parser.parse_args()
    args = load_config(cli.config, datapath=cli.datapath)
    if args.shot != 1:
        parser.error("Training uses 1-shot episodes; set shot: 1 in YAML")
    Runner(args).train()
