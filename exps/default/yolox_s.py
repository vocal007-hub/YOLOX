#!/usr/bin/env python3
# -*- coding:utf-8 -*-
# Copyright (c) Megvii, Inc. and its affiliates.

import os

from yolox.exp import Exp as MyExp


class Exp(MyExp):
    def __init__(self):
        super(Exp, self).__init__()

        # ============ 模型配置 ============
        self.depth = 0.33
        self.width = 0.50
        self.num_classes = 80

        # ============ 训练配置 ============
        self.max_epoch = 100
        self.warmup_epochs = 5
        self.no_aug_epochs = 20
        self.eval_interval = 10
        self.data_num_workers = 2

        # ============ 输入分辨率 ============
        # >=40GB → (768,768) multiscale_range=5
        # >=24GB → (704,704) multiscale_range=4  <- RTX 3090
        # >=16GB → (640,640) multiscale_range=5
        self.input_size = (704, 704)
        self.test_size = (704, 704)
        self.multiscale_range = 4

        # ============ 小目标数据增强 ============
        self.mosaic_prob = 1.0
        self.mixup_prob = 0.3
        self.enable_mixup = True
        self.mosaic_scale = (0.1, 2.0)
        self.mixup_scale = (0.5, 1.5)
        self.degrees = 10.0
        self.translate = 0.1
        self.shear = 2.0
        self.hsv_prob = 1.0
        self.flip_prob = 0.5

        # ============ 实验名称 ============
        self.exp_name = os.path.split(os.path.realpath(__file__))[1].split(".")[0]