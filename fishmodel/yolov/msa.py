# from YuHengsss/YOLOV @ fe777cbeeff92d3340d0424a83a6a0e906b97f17
# (yolox/models/post_trans.py: Attention_msa / MSA_yolov), orig megvii yolox, apache-2.0
#
# changed: a real batch dim, upstream stuffs the whole batch into one sequence like it's one video
# (features.unsqueeze(0) then [0] everywhere) but we aggregate per clip, so the batch axis stays and
# every reduction is per row, dropped vis/local-mask/confidence-mask/reconf branches (yolov's own exps
# leave them all off), .to('cuda') literals -> device-following ops, torch.norm divisions -> F.normalize
# so a zero feature can't go nan

import torch
import torch.nn.functional as F
from torch import nn


# feature-aggregation attention over the proposals of one clip. cls and reg features get their own qkv
# and the two cosine-similarity attn maps get averaged, so a proposal is refined by the frames that saw
# the same object more clearly.
# NOTE: scale is a fixed 25, not head_dim**-0.5, bc q/k are L2-normalised first
class AttentionMSA(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0.0, scale=25):
        super().__init__()
        self.num_heads = num_heads
        self.scale = scale
        self.qkv_cls = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.qkv_reg = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)

    def _qkv(self, projection, x):
        batch, num, channels = x.shape
        qkv = projection(x).reshape(batch, num, 3, self.num_heads, channels // self.num_heads)
        return qkv.permute(2, 0, 3, 1, 4).unbind(0)  # each [b, heads, num, head_dim]

    def forward(self, x_cls, x_reg, cls_score=None, sim_thresh=0.75):
        batch, num, channels = x_cls.shape

        q_cls, k_cls, v_cls = self._qkv(self.qkv_cls, x_cls)
        q_reg, k_reg, v_reg = self._qkv(self.qkv_reg, x_reg)
        q_cls, k_cls = F.normalize(q_cls, dim=-1), F.normalize(k_cls, dim=-1)
        q_reg, k_reg = F.normalize(q_reg, dim=-1), F.normalize(k_reg, dim=-1)

        # confidence guidance: weight each proposal's contribution by how sure the
        # base detector was (broadcast over queries and heads)
        weight = 1.0
        if cls_score is not None:
            weight = cls_score.view(batch, 1, 1, num)

        attn_cls = (q_cls @ k_cls.transpose(-2, -1)) * self.scale * weight
        attn_reg = (q_reg @ k_reg.transpose(-2, -1)) * self.scale
        attn = (self.attn_drop(attn_cls.softmax(-1)) + self.attn_drop(attn_reg.softmax(-1))) / 2

        def merge(value):
            mixed = (attn @ value).transpose(1, 2).reshape(batch, num, channels)
            original = value.permute(0, 2, 1, 3).reshape(batch, num, channels)
            return torch.cat([mixed, original], dim=-1)

        # second-round averaging mask: only proposals with similar enough raw cls
        # features may pool into each other, which keeps a fish from being
        # averaged with the background next to it
        v_cls_normed = F.normalize(v_cls, dim=-1)
        similarity = (v_cls_normed @ v_cls_normed.transpose(-2, -1)).mean(1)
        sim_mask = (similarity > sim_thresh).to(attn.dtype)
        pooling = sim_mask * attn.mean(1).softmax(-1)
        pooling = pooling / pooling.sum(-1, keepdim=True).clamp(min=1e-9)

        return merge(v_cls), merge(v_reg), pooling


# yolov aggregation head: attention over the clip's proposals, then a similarity-weighted average pool,
# concatenated with the proposal's own feature so refinement can't lose the single-frame evidence
class MSAYolov(nn.Module):
    def __init__(self, dim, out_dim, num_heads=4, qkv_bias=False, attn_drop=0.0, scale=25):
        super().__init__()
        self.msa = AttentionMSA(dim, num_heads, qkv_bias, attn_drop, scale=scale)
        self.linear1 = nn.Linear(2 * dim, 2 * dim)
        self.linear2 = nn.Linear(4 * dim, out_dim)

    def forward(self, x_cls, x_reg, cls_score=None, sim_thresh=0.75):
        attended_cls, _, pooling = self.msa(x_cls, x_reg, cls_score, sim_thresh)
        attended_cls = self.linear1(attended_cls)
        return self.linear2(torch.cat([pooling @ attended_cls, attended_cls], dim=-1))
