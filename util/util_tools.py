import os
import torch
import random
import logging
import datetime
import numpy as np
import torch.optim as optim
import math
import csv
from pathlib import Path


class MyCommon(object):



    @staticmethod
    def fix_randseed(seed):
        r""" Set random seeds for reproducibility """
        if seed is None:
            seed = int(random.random() * 1e5)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    @staticmethod
    def mean(x):
        return sum(x) / len(x) if len(x) > 0 else 0.0

    @staticmethod
    def to_cuda(batch, device):
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                batch[key] = value.to(device)
        return batch

    @staticmethod
    def to_cpu(tensor):
        return tensor.detach().clone().cpu()

    @staticmethod
    def gpu_setup(use_gpu, gpu_id):
        if torch.cuda.is_available() and use_gpu:
            device = torch.device("cuda:{}".format(gpu_id))
            print('CUDA device: {}'.format(torch.cuda.get_device_name(device)))
        else:
            print('CUDA unavailable or disabled; using CPU')
            device = torch.device("cpu")
        return device

    @staticmethod
    def mask_to_rle_pytorch(tensor):
        # Put in fortran order and flatten h,w
        b, h, w = tensor.shape
        tensor = tensor.permute(0, 2, 1).flatten(1)

        # Compute change indices
        diff = tensor[:, 1:] ^ tensor[:, :-1]
        change_indices = diff.nonzero()

        # Encode run length
        out = []
        for i in range(b):
            cur_idxs = change_indices[change_indices[:, 0] == i, 1]
            cur_idxs = torch.cat(
                [
                    torch.tensor([0], dtype=cur_idxs.dtype, device=cur_idxs.device),
                    cur_idxs + 1,
                    torch.tensor([h * w], dtype=cur_idxs.dtype, device=cur_idxs.device),
                ]
            )
            btw_idxs = cur_idxs[1:] - cur_idxs[:-1]
            counts = [] if tensor[i, 0] == 0 else [0]
            counts.extend(btw_idxs.detach().cpu().tolist())
            out.append({"size": [h, w], "counts": counts})
        return out

    @staticmethod
    def rle_to_mask(rle):
        """Compute a binary mask from an uncompressed RLE."""
        h, w = rle["size"]
        mask = np.empty(h * w, dtype=bool)
        idx = 0
        parity = False
        for count in rle["counts"]:
            mask[idx: idx + count] = parity
            idx += count
            parity ^= True
        mask = mask.reshape(w, h)
        return mask.transpose()  # Put in C order

    pass


lr_ratio_list = [1000, 500, 1, 2]


class MyOptim(object):
    @staticmethod

    def cosine_scheduler(base_lr, cur_iter, max_iter, warmup_iter=0):
        """Return lr according to Cosine Annealing with optional Warmup."""
        if cur_iter < warmup_iter:
            # Linear warmup
            return base_lr * float(cur_iter) / float(max(1, warmup_iter))

        # Cosine decay
        progress = float(cur_iter - warmup_iter) / float(max(1, max_iter - warmup_iter))
        return 0.5 * base_lr * (1 + math.cos(math.pi * progress))

    @classmethod
    def get_finetune_optimizer(cls, args, model):
        if args.finetune_backbone:
            return cls.get_finetune_optimizer_backbone(args, model)
        else:
            return cls.get_finetune_optimizer_no_backbone(args, model)
        pass

    @classmethod
    def adjust_learning_rate_poly(cls, args, optimizer, iter, max_iter):
        if args.finetune_backbone:
            return cls.adjust_learning_rate_poly_backbone(args, optimizer, iter, max_iter)
        else:
            return cls.adjust_learning_rate_poly_no_backbone(args, optimizer, iter, max_iter)
        pass

    @staticmethod
    def get_finetune_optimizer_no_backbone(args, model):
        lr = args.lr
        weight_list = []
        bias_list = []
        pretrain_weight_list = []
        pretrain_bias_list = []
        for name, value in model.named_parameters():
            if 'model_res' in name or 'model_backbone' in name or 'backbone' in name:
                if 'weight' in name:
                    pretrain_weight_list.append(value)
                elif 'bias' in name:
                    pretrain_bias_list.append(value)
            else:
                if 'weight' in name:
                    weight_list.append(value)
                elif 'bias' in name:
                    bias_list.append(value)

        if args.is_sgd:
            opt = optim.SGD([{'params': weight_list, 'lr': lr * lr_ratio_list[2]},
                             {'params': bias_list, 'lr': lr * lr_ratio_list[3]}], momentum=0.90, weight_decay=0.0005)
        else:
            opt = optim.Adam([{'params': weight_list, 'lr': lr * lr_ratio_list[2]},
                              {'params': bias_list, 'lr': lr * lr_ratio_list[3]}], weight_decay=0.0005)
        return opt

    @staticmethod
    def adjust_learning_rate_poly_no_backbone(args, optimizer, iter, max_iter):
        lr = args.lr * ((1 - float(iter) / max_iter) ** args.power)
        optimizer.param_groups[0]['lr'] = lr * lr_ratio_list[2]
        optimizer.param_groups[1]['lr'] = lr * lr_ratio_list[3]
        return lr

    @staticmethod
    def get_finetune_optimizer_backbone(args, model):
        lr = args.lr
        weight_list = []
        bias_list = []
        pretrain_weight_list = []
        pretrain_bias_list = []
        for name, value in model.named_parameters():
            if 'model_res' in name or 'model_backbone' in name or 'backbone' in name:
                if 'weight' in name:
                    pretrain_weight_list.append(value)
                elif 'bias' in name:
                    pretrain_bias_list.append(value)
            else:
                if 'weight' in name:
                    weight_list.append(value)
                elif 'bias' in name:
                    bias_list.append(value)

        if args.is_sgd:
            opt = optim.SGD([{'params': pretrain_weight_list, 'lr': lr / lr_ratio_list[0]},# lr/1000
                             {'params': pretrain_bias_list, 'lr': lr / lr_ratio_list[1]},# lr/500
                             {'params': weight_list, 'lr': lr * lr_ratio_list[2]},# lr x 1
                             {'params': bias_list, 'lr': lr * lr_ratio_list[3]}], momentum=0.90, weight_decay=0.0005)# lr x 2
        else:
            opt = optim.Adam([{'params': pretrain_weight_list, 'lr': lr / lr_ratio_list[0]},
                              {'params': pretrain_bias_list, 'lr': lr / lr_ratio_list[1]},
                              {'params': weight_list, 'lr': lr * lr_ratio_list[2]},
                              {'params': bias_list, 'lr': lr * lr_ratio_list[3]}], weight_decay=0.0005)
        return opt

    @staticmethod
    def adjust_learning_rate_poly_backbone(args, optimizer, iter, max_iter):
        lr = args.lr * ((1 - float(iter) / max_iter) ** args.power)
        # lr = MyOptim.cosine_scheduler(args.lr, iter, max_iter, warmup_iter=args.warmup)
        optimizer.param_groups[0]['lr'] = lr / lr_ratio_list[0]
        optimizer.param_groups[1]['lr'] = lr / lr_ratio_list[1]
        optimizer.param_groups[2]['lr'] = lr * lr_ratio_list[2]
        optimizer.param_groups[3]['lr'] = lr * lr_ratio_list[3]
        return lr

    pass


class AverageMeter:
    r""" Stores loss, evaluation results """
    def __init__(self, dataset, device=None):
        self.benchmark = dataset.benchmark
        self.class_ids_interest = dataset.class_ids
        self.class_ids_interest = torch.tensor(self.class_ids_interest).to(device)

        nclass_map = {'isaid': 15, 'dlrsd': 15, 'dlrsd-mining': 18}
        if self.benchmark not in nclass_map:
            raise ValueError(f'Unsupported benchmark: {self.benchmark}')
        self.nclass = nclass_map[self.benchmark]

        self.intersection_buf = torch.zeros([2, self.nclass]).float().to(device)
        self.union_buf = torch.zeros([2, self.nclass]).float().to(device)
        self.ones = torch.ones_like(self.union_buf)
        self.loss_buf = []

    def update(self, inter_b, union_b, class_id, loss):
        self.intersection_buf.index_add_(1, class_id, inter_b.float())
        self.union_buf.index_add_(1, class_id, union_b.float())
        if loss is None:
            loss = torch.tensor(0.0)
        self.loss_buf.append(loss.detach().float().cpu() if loss is not None else torch.tensor(0.0))

    def compute_iou(self):
        iou = self.intersection_buf.float() / \
              torch.max(torch.stack([self.union_buf, self.ones]), dim=0)[0]
        iou = iou.index_select(1, self.class_ids_interest)
        miou = iou[1].mean() * 100

        fb_iou = (self.intersection_buf.index_select(1, self.class_ids_interest).sum(dim=1) /
                  self.union_buf.index_select(1, self.class_ids_interest).sum(dim=1)).mean() * 100

        return miou, fb_iou

    # def compute_iou_class(self):
    #     iou = self.intersection_buf.float() / \
    #           torch.max(torch.stack([self.union_buf, self.ones]), dim=0)[0]
    #     iou = iou.index_select(1, self.class_ids_interest)
    #     miou = iou[1].mean() * 100

    #     fb_iou = (self.intersection_buf.index_select(1, self.class_ids_interest).sum(dim=1) /
    #               self.union_buf.index_select(1, self.class_ids_interest).sum(dim=1)).mean() * 100

    #     return miou, fb_iou, iou[1]
    def compute_iou_class_orgin(self):
        iou = self.intersection_buf.float() / \
              torch.max(torch.stack([self.union_buf, self.ones]), dim=0)[0]
        iou = iou.index_select(1, self.class_ids_interest)
        miou = iou[1].mean() * 100

        fb_iou = (self.intersection_buf.index_select(1, self.class_ids_interest).sum(dim=1) /
                  self.union_buf.index_select(1, self.class_ids_interest).sum(dim=1)).mean() * 100

        return miou, fb_iou, iou[1]

    def compute_iou_class(self):
        # IoU = intersection / union
        iou = self.intersection_buf.float() / \
            torch.max(torch.stack([self.union_buf, self.ones]), dim=0)[0]

        # 只取感兴趣的类别
        iou = iou.index_select(1, self.class_ids_interest)

        # mean IoU
        miou = iou[1].mean() * 100

        # FB-IoU
        fb_iou = (self.intersection_buf.index_select(1, self.class_ids_interest).sum(dim=1) /
                self.union_buf.index_select(1, self.class_ids_interest).sum(dim=1)).mean() * 100

        # ✅ 返回 class_ids，方便外部对应 id2name
        return miou, fb_iou, iou[1], self.class_ids_interest


    def write_result(self, split, epoch):
        iou, fb_iou = self.compute_iou()

        loss_buf = torch.stack(self.loss_buf)
        msg = '\n*** %s ' % split
        msg += '[@Epoch %02d] ' % epoch
        msg += 'Avg L: %6.5f  ' % loss_buf.mean()
        msg += 'mIoU: %5.2f   ' % iou
        msg += 'FB-IoU: %5.2f   ' % fb_iou

        msg += '***\n'
        Logger.info(msg)

    def write_process(self, batch_idx, datalen, epoch, write_batch_idx=20):
        if batch_idx % write_batch_idx == 0:
            msg = '[Epoch: %02d] ' % epoch if epoch != -1 else ''
            msg += '[Batch: %04d/%04d] ' % (batch_idx+1, datalen)
            iou, fb_iou = self.compute_iou()
            if epoch != -1:
                loss_buf = torch.stack(self.loss_buf)
                msg += 'L: %6.5f  ' % loss_buf[-1]
                msg += 'Avg L: %6.5f  ' % loss_buf.mean()
            msg += 'mIoU: %5.2f  |  ' % iou
            msg += 'FB-IoU: %5.2f' % fb_iou
            Logger.info(msg)
            pass
        pass
    pass


class Logger:
    """Readable text, CSV metrics and TensorBoard for each run."""

    @classmethod
    def initialize(cls, args, training):
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        phase = "train" if training else "test"
        name = getattr(args, "config_name", "run")
        cls.logpath = str(Path("logs") / name / f"{phase}_{stamp}")
        Path(cls.logpath).mkdir(parents=True, exist_ok=True)
        if getattr(args, "config_path", None):
            (Path(cls.logpath) / "config.yaml").write_bytes(Path(args.config_path).read_bytes())
        cls.logger = logging.getLogger("s2am")
        cls.logger.setLevel(logging.INFO)
        cls.logger.propagate = False
        for handler in cls.logger.handlers[:]:
            cls.logger.removeHandler(handler)
            handler.close()
        file_handler = logging.FileHandler(Path(cls.logpath) / "log.txt", encoding="utf-8")
        file_handler.setFormatter(logging.Formatter("%(asctime)s | %(message)s", "%Y-%m-%d %H:%M:%S"))
        console = logging.StreamHandler()
        console.setFormatter(logging.Formatter("%(message)s"))
        cls.logger.addHandler(file_handler)
        cls.logger.addHandler(console)
        if training:
            try:
                from tensorboardX import SummaryWriter
            except ImportError:
                from torch.utils.tensorboard import SummaryWriter
            cls.tbd_writer = SummaryWriter(str(Path(cls.logpath) / "tensorboard"))
        else:
            cls.tbd_writer = None
        cls.metrics_path = Path(cls.logpath) / "metrics.csv"
        if training:
            with cls.metrics_path.open("w", newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerow(
                    ["epoch", "lr", "train_loss", "train_miou", "train_fb_iou",
                     "val_loss", "val_miou", "val_fb_iou", "best_val_miou"]
                )
        cls.info(f"S2AM-Net | {phase} | config={getattr(args, 'config_path', name)}")
        cls.info(f"Output: {cls.logpath}")
        cls.info(f"Data: {args.benchmark} | fold={args.fold} | shot={args.shot} | backbone={args.backbone}")

    @classmethod
    def info(cls, msg):
        cls.logger.info(msg)

    @classmethod
    def record_epoch(cls, epoch, lr, train, val, best):
        row = [epoch + 1, lr, *train, *val, best]
        with cls.metrics_path.open("a", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow([float(x) if torch.is_tensor(x) else x for x in row])
        for name, value in zip(("train/loss", "train/miou", "train/fb_iou",
                                "val/loss", "val/miou", "val/fb_iou"), [*train, *val]):
            cls.tbd_writer.add_scalar(name, value, epoch + 1)
        cls.tbd_writer.add_scalar("train/lr", lr, epoch + 1)
        cls.tbd_writer.flush()
        cls.info(
            f"Epoch {epoch + 1:03d} | lr={lr:.3g} | "
            f"train loss={float(train[0]):.4f} mIoU={float(train[1]):.2f} | "
            f"val loss={float(val[0]):.4f} mIoU={float(val[1]):.2f} | best={float(best):.2f}"
        )

    @classmethod
    def save_model_miou(cls, model, epoch, val_miou):
        target = Path(cls.logpath) / "best.pth"
        temporary = target.with_suffix(".tmp")
        torch.save(model.state_dict(), temporary)
        os.replace(temporary, target)
        cls.info(f"Saved {target} (epoch {epoch + 1}, val mIoU {float(val_miou):.2f})")

    @classmethod
    def log_params(cls, model):
        parameters = [
            (name, value) for name, value in model.named_parameters()
            if not name.startswith(("backbone.fc.", "backbone.classifier."))
        ]
        backbone = sum(value.numel() for name, value in parameters if name.startswith("backbone."))
        head = sum(value.numel() for name, value in parameters if not name.startswith("backbone."))
        trainable = sum(value.numel() for _, value in parameters if value.requires_grad)
        cls.info(f"Parameters: backbone={backbone:,}, head={head:,}, trainable={trainable:,}")
