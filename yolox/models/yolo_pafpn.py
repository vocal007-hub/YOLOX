#!/usr/bin/env python
# -*- encoding: utf-8 -*-
# Copyright (c) Megvii Inc. All rights reserved.

import torch
import torch.nn as nn

from .darknet import CSPDarknet
from .network_blocks import BaseConv, CBAM, CSPLayer, DWConv


class YOLOPAFPN(nn.Module):
    """
    YOLOv3 model. Darknet 53 is the default backbone of this model.
    小目标优化版：
      - 新增 P2 检测头（stride=4），复用 apollo_feature（dark2, 1/4分辨率）
      - 在 P2/P3 融合层后插入 CBAM 注意力，强化小目标特征表达
    """

    def __init__(
        self,
        depth=1.0,
        width=1.0,
        in_features=("dark3", "dark4", "dark5"),
        in_channels=[256, 512, 1024],
        depthwise=False,
        act="silu",
    ):
        super().__init__()
        self.backbone = CSPDarknet(depth, width, depthwise=depthwise, act=act)
        self.in_features = in_features
        self.in_channels = in_channels
        Conv = DWConv if depthwise else BaseConv

        # ── 原始 FPN Top-Down 分支 ──────────────────────────────────────────
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.lateral_conv0 = BaseConv(
            int(in_channels[2] * width), int(in_channels[1] * width), 1, 1, act=act
        )
        self.C3_p4 = CSPLayer(
            int(2 * in_channels[1] * width),
            int(in_channels[1] * width),
            round(3 * depth),
            False,
            depthwise=depthwise,
            act=act,
        )  # cat

        self.reduce_conv1 = BaseConv(
            int(in_channels[1] * width), int(in_channels[0] * width), 1, 1, act=act
        )
        self.C3_p3 = CSPLayer(
            int(2 * in_channels[0] * width),
            int(in_channels[0] * width),
            round(3 * depth),
            False,
            depthwise=depthwise,
            act=act,
        )

        # ── P2 小目标扩展分支（利用 apollo_feature / dark2）────────────────
        # dark2 通道数 = base_channels * 2 = (64 * width) * 2 = 128 * width
        # 与 in_channels[0] * width / 2 等价
        self._p2_ch = int(in_channels[0] * width)          # P2输出通道 = P3通道，便于Head统一
        self._dark2_ch = int(in_channels[0] * width // 2)  # dark2实际通道（128*width//2）

        # 将 P3 特征降维到 dark2 相同通道，再上采样与 dark2 融合
        self.p2_reduce_conv = BaseConv(
            int(in_channels[0] * width), self._dark2_ch, 1, 1, act=act
        )
        self.C3_p2 = CSPLayer(
            self._dark2_ch + self._dark2_ch,  # concat(上采样P3, dark2)
            self._p2_ch,                       # 输出与P3通道对齐，便于Head统一处理
            round(3 * depth),
            False,
            depthwise=depthwise,
            act=act,
        )

        # ── CBAM 注意力：在 P2/P3 层插入，强化小目标感知 ──────────────────
        self.cbam_p2 = CBAM(self._p2_ch)                   # P2层CBAM
        self.cbam_p3 = CBAM(int(in_channels[0] * width))   # P3层CBAM

        # ── 原始 PAN Bottom-Up 分支 ──────────────────────────────────────────
        self.bu_conv2 = Conv(
            int(in_channels[0] * width), int(in_channels[0] * width), 3, 2, act=act
        )
        self.C3_n3 = CSPLayer(
            int(2 * in_channels[0] * width),
            int(in_channels[1] * width),
            round(3 * depth),
            False,
            depthwise=depthwise,
            act=act,
        )

        self.bu_conv1 = Conv(
            int(in_channels[1] * width), int(in_channels[1] * width), 3, 2, act=act
        )
        self.C3_n4 = CSPLayer(
            int(2 * in_channels[1] * width),
            int(in_channels[2] * width),
            round(3 * depth),
            False,
            depthwise=depthwise,
            act=act,
        )

    def forward(self, input):
        """
        Returns:
            Tuple[Tensor]: 4个尺度的特征图
              (P2/stride4, P3/stride8, P4/stride16, P5/stride32)
        """
        #  backbone
        out_features, apollo_feature = self.backbone(input)
        features = [out_features[f] for f in self.in_features]
        [x2, x1, x0] = features   # dark3, dark4, dark5

        # ── FPN Top-Down ─────────────────────────────────────────────────────
        fpn_out0 = self.lateral_conv0(x0)       # 1024→512 / stride32
        f_out0 = self.upsample(fpn_out0)         # stride16
        f_out0 = torch.cat([f_out0, x1], 1)     # concat dark4
        f_out0 = self.C3_p4(f_out0)             # 1024→512 / stride16

        fpn_out1 = self.reduce_conv1(f_out0)    # 512→256 / stride16
        f_out1 = self.upsample(fpn_out1)         # stride8
        f_out1 = torch.cat([f_out1, x2], 1)     # concat dark3
        pan_out2 = self.C3_p3(f_out1)           # 512→256 / stride8 (P3)

        # ── P2 小目标分支 ────────────────────────────────────────────────────
        fpn_out2 = self.p2_reduce_conv(pan_out2) # 256→128 / stride8
        f_out2 = self.upsample(fpn_out2)          # stride4
        f_out2 = torch.cat([f_out2, apollo_feature], 1)  # concat dark2 (128+128)
        pan_out_p2 = self.C3_p2(f_out2)          # 256→256 / stride4 (P2)

        # ── CBAM 注意力增强 ──────────────────────────────────────────────────
        pan_out_p2 = self.cbam_p2(pan_out_p2)    # 小目标层注意力
        pan_out2   = self.cbam_p3(pan_out2)       # P3层注意力

        # ── PAN Bottom-Up ────────────────────────────────────────────────────
        p_out1 = self.bu_conv2(pan_out2)          # stride16
        p_out1 = torch.cat([p_out1, fpn_out1], 1)
        pan_out1 = self.C3_n3(p_out1)            # P4 / stride16

        p_out0 = self.bu_conv1(pan_out1)          # stride32
        p_out0 = torch.cat([p_out0, fpn_out0], 1)
        pan_out0 = self.C3_n4(p_out0)            # P5 / stride32

        # 4个尺度输出（P2在最前，stride从小到大）
        outputs = (pan_out_p2, pan_out2, pan_out1, pan_out0)
        return outputs, apollo_feature
