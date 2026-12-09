import torch
import torch.nn as nn
import torch.nn.functional as F

class Sobel3x3(nn.Module):
    """3x3 Sobel 卷积"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        sobel_kernel_x = torch.tensor([[-1., 0., 1.],
                                       [-2., 0., 2.],
                                       [-1., 0., 1.]])
        sobel_kernel_y = torch.tensor([[-1., -2., -1.],
                                       [0.,  0.,  0.],
                                       [1.,  2.,  1.]])
        kernel = torch.stack([sobel_kernel_x, sobel_kernel_y])  # [2, 3, 3]
        kernel = kernel.unsqueeze(1)  # [2,1,3,3]
        kernel = kernel.repeat(in_channels, 1, 1, 1)  # [2*in_ch,1,3,3]
        self.weight = nn.Parameter(kernel, requires_grad=False)
        self.groups = in_channels

        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                              stride=1, padding=1, bias=False, groups=in_channels)
        self.conv.weight.data = self.weight[:out_channels]

    def forward(self, x):
        return self.conv(x)


class Sobel5x5(nn.Module):
    """5x5 Sobel 卷积"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        sobel_kernel_x = torch.tensor([[-5., -4., 0., 4., 5.],
                                       [-8., -10., 0., 10., 8.],
                                       [-10., -20., 0., 20., 10.],
                                       [-8., -10., 0., 10., 8.],
                                       [-5., -4., 0., 4., 5.]])
        sobel_kernel_y = sobel_kernel_x.T
        kernel = torch.stack([sobel_kernel_x, sobel_kernel_y])  # [2,5,5]
        kernel = kernel.unsqueeze(1)
        kernel = kernel.repeat(in_channels, 1, 1, 1)  # [2*in_ch,1,5,5]
        self.weight = nn.Parameter(kernel, requires_grad=False)
        self.groups = in_channels

        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=5,
                              stride=1, padding=2, bias=False, groups=in_channels)
        self.conv.weight.data = self.weight[:out_channels]

    def forward(self, x):
        return self.conv(x)

class Sobel7x7(nn.Module):
    """7x7 Sobel 卷积（保持尺寸不变 padding=3）"""
    def __init__(self, in_channels, out_channels):
        super().__init__()

        sobel_kernel_x = torch.tensor([
            [-3., -2., -1., 0., 1., 2., 3.],
            [-4., -3., -2., 0., 2., 3., 4.],
            [-5., -4., -3., 0., 3., 4., 5.],
            [-6., -5., -4., 0., 4., 5., 6.],
            [-5., -4., -3., 0., 3., 4., 5.],
            [-4., -3., -2., 0., 2., 3., 4.],
            [-3., -2., -1., 0., 1., 2., 3.]
        ])

        sobel_kernel_y = sobel_kernel_x.T

        kernel = torch.stack([sobel_kernel_x, sobel_kernel_y])  # [2,7,7]
        kernel = kernel.unsqueeze(1)
        kernel = kernel.repeat(in_channels, 1, 1, 1)  # [2*in_ch,1,7,7]

        self.weight = nn.Parameter(kernel, requires_grad=False)

        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size=7,
            stride=1, padding=3, bias=False, groups=in_channels
        )
        self.conv.weight.data = self.weight[:out_channels]

    def forward(self, x):
        return self.conv(x)


class Selective_Edge_Attention(nn.Module):

    def __init__(self, dim):
        super().__init__()
        self.sobel1 = Sobel3x3(dim, dim)
        self.sobel2 = Sobel5x5(dim, dim)

        self.conv1 = nn.Conv2d(dim, dim // 2, 1)
        self.conv2 = nn.Conv2d(dim, dim // 2, 1)

        self.conv_squeeze = nn.Conv2d(2, 2, 7, padding=3)
        self.conv = nn.Conv2d(dim // 2, dim, 1)

    def forward(self, x):
        # Sobel 提取
        attn1 = self.sobel1(x)
        attn2 = self.sobel2(attn1)

        # 通道压缩
        attn1 = self.conv1(attn1)
        attn2 = self.conv2(attn2)

        # 拼接后求 avg & max
        attn = torch.cat([attn1, attn2], dim=1)
        avg_attn = torch.mean(attn, dim=1, keepdim=True)
        max_attn, _ = torch.max(attn, dim=1, keepdim=True)
        agg = torch.cat([avg_attn, max_attn], dim=1)

        # 生成权重
        sig = self.conv_squeeze(agg).sigmoid()
        attn = attn1 * sig[:, 0:1, :, :] + attn2 * sig[:, 1:2, :, :]

        # 融合回原始维度
        attn = self.conv(attn)
        return x * (1 + attn)   # 这样保证不会掉点（恒等映射时退化为原始 x）




def my_masked_average_pooling(feature, mask):
        b, c, w, h = feature.shape
        _, m, _, _ = mask.shape

        _mask = mask.view(b, m, -1)
        _feature = feature.view(b, c, -1).permute(0, 2, 1).contiguous()
        feature_sum = _mask @ _feature
        masked_sum = torch.sum(_mask, dim=2, keepdim=True)

        masked_average_pooling = torch.div(feature_sum, masked_sum + 1e-8)
        return masked_average_pooling

pass

def masked_avg_pool(feat, mask):
    # feat: [B, C, H, W]
    # mask: [B, 1, H_img, W_img] -> 需要下采样到 [B, 1, H, W]
    B, C, H, W = feat.shape
    mask = F.interpolate(mask, size=(H, W), mode='bilinear', align_corners=False)

    masked_feat = feat * mask  # [B, C, H, W]
    sum_feat = masked_feat.sum(dim=(2, 3))  # [B, C]
    mask_sum = mask.sum(dim=(2, 3)) + 1e-5  # [B, 1]
    avg_feat = sum_feat / mask_sum  # [B, C]
    return avg_feat  # [B, C]

def compute_cosine_similarity(query_feats, prototype):
    # query_feats: [B, C, H, W], prototype: [B, C]
    # print("compute_cosine_similarity", query_feats.shape, prototype.shape)
    B, C, H, W = query_feats.shape
    query_feats = F.normalize(query_feats, dim=1)  # [B, C, H, W]
    prototype = F.normalize(prototype, dim=1).view(B, C, 1, 1)  # [B, C, 1, 1]
    sim_map = (query_feats * prototype).sum(dim=1, keepdim=True)  # [B, 1, H, W]
    return sim_map

def compute_query_prior(query_feats, prototype_fg, prototype_bg, temperature=1.0):

    sim_fg = compute_cosine_similarity(query_feats, prototype_fg)  # [B, 1, H, W]
    sim_bg = compute_cosine_similarity(query_feats, prototype_bg)  # [B, 1, H, W]
    sim = torch.cat([sim_fg, sim_bg], dim=1)  # [B, 2, H, W]
    prior = F.softmax(sim / temperature, dim=1)  # [B, 2, H, W]
    return prior[:, 0:1], prior[:, 1:2]  # foreground_prior, background_prior

def get_query_foreground_prototype(query_feats, fg_prior):
    B, C, H, W = query_feats.shape
    weighted_feat = query_feats * fg_prior  # [B, C, H, W]
    proto = weighted_feat.sum(dim=(2, 3)) / (fg_prior.sum(dim=(2, 3)) + 1e-5)  # [B, C]
    return proto

class CenterPivotConv4d(nn.Module):
    r""" CenterPivot 4D conv"""
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias=True):
        super(CenterPivotConv4d, self).__init__()

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size[:2], stride=stride[:2],
                               bias=bias, padding=padding[:2])
        self.conv2 = nn.Conv2d(in_channels, out_channels, kernel_size[2:], stride=stride[2:],
                               bias=bias, padding=padding[2:])

        self.stride34 = stride[2:]
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.idx_initialized = False

    def prune(self, ct):
        bsz, ch, ha, wa, hb, wb = ct.size()
        if not self.idx_initialized:
            idxh = torch.arange(start=0, end=hb, step=self.stride[2:][0], device=ct.device)
            idxw = torch.arange(start=0, end=wb, step=self.stride[2:][1], device=ct.device)
            self.len_h = len(idxh)
            self.len_w = len(idxw)
            self.idx = (idxw.repeat(self.len_h, 1) + idxh.repeat(self.len_w, 1).t() * wb).view(-1)
            self.idx_initialized = True
        ct_pruned = ct.view(bsz, ch, ha, wa, -1).index_select(4, self.idx).view(bsz, ch, ha, wa, self.len_h, self.len_w)

        return ct_pruned

    def forward(self, x):
        if self.stride[2:][-1] > 1:
            out1 = self.prune(x)
        else:
            out1 = x
        bsz, inch, ha, wa, hb, wb = out1.size()
        out1 = out1.permute(0, 4, 5, 1, 2, 3).contiguous().view(-1, inch, ha, wa)
        out1 = self.conv1(out1)
        outch, o_ha, o_wa = out1.size(-3), out1.size(-2), out1.size(-1)
        out1 = out1.view(bsz, hb, wb, outch, o_ha, o_wa).permute(0, 3, 4, 5, 1, 2).contiguous()

        bsz, inch, ha, wa, hb, wb = x.size()
        out2 = x.permute(0, 2, 3, 1, 4, 5).contiguous().view(-1, inch, hb, wb)
        out2 = self.conv2(out2)
        outch, o_hb, o_wb = out2.size(-3), out2.size(-2), out2.size(-1)
        out2 = out2.view(bsz, ha, wa, outch, o_hb, o_wb).permute(0, 3, 1, 2, 4, 5).contiguous()

        if out1.size()[-2:] != out2.size()[-2:] and self.padding[-2:] == (0, 0):
            out1 = out1.view(bsz, outch, o_ha, o_wa, -1).sum(dim=-1)
            out2 = out2.squeeze()

        y = out1 + out2
        return y

    pass
