# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
import argparse
import gc
import logging
import math
from typing import Iterable
import torchvision.transforms as T # 需要导入 transforms 用于处理 teacher 输入
import torch
from flow_matching.path import CondOTProbPath, MixtureDiscreteProbPath
from flow_matching.path.scheduler import PolynomialConvexScheduler
from models.ema import EMA
from torch.nn.parallel import DistributedDataParallel
from torchmetrics.aggregation import MeanMetric

from training.accel_methods import method1, method2, method3
from training.grad_scaler import NativeScalerWithGradNormCount

logger = logging.getLogger(__name__)

MASK_TOKEN = 256
PRINT_FREQUENCY = 50


def skewed_timestep_sample(num_samples: int, device: torch.device) -> torch.Tensor:
    P_mean = -1.2
    P_std = 1.2
    rnd_normal = torch.randn((num_samples,), device=device)
    sigma = (rnd_normal * P_std + P_mean).exp()
    time = 1 / (1 + sigma)
    time = torch.clip(time, min=0.0001, max=1.0)
    return time


def compute_fm_loss(
    model,
    path,
    samples,
    conditioning,
    device,
    args,
    teacher_model=None, # 新增
    raw_samples=None    # 新增：原始未加噪/未缩放的图片
):
    """
    Unified FM loss interface.

    accel_mode:
        0 -> baseline Flow Matching
        1 -> acceleration method 1
        2 -> acceleration method 2
        3 -> acceleration method 3
    """

    # -------- baseline FM --------
    if args.accel_mode == 0:
        samples = samples * 2.0 - 1.0
        noise = torch.randn_like(samples).to(device)

        if args.skewed_timesteps:
            t = skewed_timestep_sample(samples.shape[0], device=device)
        else:
            t = torch.rand(samples.shape[0], device=device)

        path_sample = path.sample(t=t, x_0=noise, x_1=samples)
        x_t = path_sample.x_t
        u_t = path_sample.dx_t

        with torch.cuda.amp.autocast():
            # === [REPA 修改 ] 获取 REPA 特征 ===
            # 如果提供了 teacher_model，则开启特征返回
            do_repa = (teacher_model is not None)
            
            if do_repa:
                model_output, z_student = model(x_t, t, extra=conditioning, return_repa_feat=True)
            else:
                model_output = model(x_t, t, extra=conditioning, return_repa_feat=False)
            
            # 1. 原始 Flow Matching Loss
            loss_fm = torch.pow(model_output - u_t, 2).mean()
            
            # 2. REPA Alignment Loss
            loss_repa = 0.0
            if do_repa and raw_samples is not None:
                with torch.no_grad():
                    # 预处理 Teacher 输入: DINOv2 需要 ImageNet Normalize
                    # 假设 raw_samples 是 [0, 1] 的 RGB
                    # 定义 ImageNet 标准化
                    normalize = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                    teacher_input = normalize(raw_samples)
                    
                    # 提取 Teacher 特征 (DINOv2)
                    # 也可以直接用 teacher_model(teacher_input) 如果它是 DINOv2
                    teacher_output = teacher_model.forward_features(teacher_input)
                    z_teacher = teacher_output['x_norm_clstoken'] # [N, 768]

                # 计算负余弦相似度 (Negative Cosine Similarity)
                # 先做 L2 归一化
                z_student_norm = torch.nn.functional.normalize(z_student, dim=-1)
                z_teacher_norm = torch.nn.functional.normalize(z_teacher, dim=-1)
                
                # Loss = - sum(student * teacher)
                loss_repa = -(z_student_norm * z_teacher_norm).sum(dim=-1).mean()

            # 3. 总 Loss
            # args.proj_coeff 是超参数，你可以添加到 args parser 中，或者在这里硬编码 (如 0.5)
            proj_coeff = getattr(args, 'proj_coeff', 0.5) 
            loss = loss_fm + proj_coeff * loss_repa
            # === [REPA 修改 ] ===
        return loss

    # -------- accelerated methods --------
    elif args.accel_mode == 1:
        return method1.compute_loss(
            model=model,
            path=path,
            samples=samples,
            conditioning=conditioning,
            device=device,
            args=args,
        )

    elif args.accel_mode == 2:
        return method2.compute_loss(
            model=model,
            path=path,
            samples=samples,
            conditioning=conditioning,
            device=device,
            args=args,
        )

    elif args.accel_mode == 3:
        return method3.compute_loss(
            model=model,
            path=path,
            samples=samples,
            conditioning=conditioning,
            device=device,
            args=args,
        )

    else:
        raise ValueError(f"Unknown accel_mode {args.accel_mode}")


def train_one_epoch(
    model: torch.nn.Module,
    data_loader: Iterable,
    optimizer: torch.optim.Optimizer,
    lr_schedule: torch.torch.optim.lr_scheduler.LRScheduler,
    device: torch.device,
    epoch: int,
    loss_scaler: NativeScalerWithGradNormCount,
    args: argparse.Namespace,
    teacher_model: torch.nn.Module = None,
):
    gc.collect()
    model.train(True)
    batch_loss = MeanMetric().to(device, non_blocking=True)
    epoch_loss = MeanMetric().to(device, non_blocking=True)

    accum_iter = args.accum_iter
    if args.discrete_flow_matching:
        scheduler = PolynomialConvexScheduler(n=3.0)
        path = MixtureDiscreteProbPath(scheduler=scheduler)
    else:
        path = CondOTProbPath()

    for data_iter_step, (samples, labels) in enumerate(data_loader):
        if data_iter_step % accum_iter == 0:
            optimizer.zero_grad()
            batch_loss.reset()
            if data_iter_step > 0 and args.test_run:
                break

        samples = samples.to(device, non_blocking=True)
        raw_samples = samples.clone()
        labels = labels.to(device, non_blocking=True)

        if torch.rand(1) < args.class_drop_prob:
            conditioning = {}
        else:
            conditioning = {"label": labels}

        if args.discrete_flow_matching:
            samples = (samples * 255.0).to(torch.long)
            t = torch.torch.rand(samples.shape[0]).to(device)

            # sample probability path
            x_0 = (
                torch.zeros(samples.shape, dtype=torch.long,
                            device=device) + MASK_TOKEN
            )
            path_sample = path.sample(t=t, x_0=x_0, x_1=samples)

            # discrete flow matching loss
            logits = model(path_sample.x_t, t=t, extra=conditioning)
            loss = torch.nn.functional.cross_entropy(
                logits.reshape([-1, 257]), samples.reshape([-1])
            ).mean()
        else:
            loss = compute_fm_loss(
                model=model,
                path=path,
                samples=samples,
                conditioning=conditioning,
                device=device,
                args=args,
                teacher_model=teacher_model, #
                raw_samples=raw_samples      #
            )

        loss_value = loss.item()
        batch_loss.update(loss)
        epoch_loss.update(loss)

        if not math.isfinite(loss_value):
            raise ValueError(f"Loss is {loss_value}, stopping training")

        loss /= accum_iter

        # Loss scaler applies the optimizer when update_grad is set to true.
        # Otherwise just updates the internal gradient scales
        apply_update = (data_iter_step + 1) % accum_iter == 0
        loss_scaler(
            loss,
            optimizer,
            parameters=model.parameters(),
            update_grad=apply_update,
        )
        if apply_update and isinstance(model, EMA):
            model.update_ema()
        elif (
            apply_update
            and isinstance(model, DistributedDataParallel)
            and isinstance(model.module, EMA)
        ):
            model.module.update_ema()

        lr = optimizer.param_groups[0]["lr"]
        if data_iter_step % PRINT_FREQUENCY == 0:
            logger.info(
                f"Epoch {epoch} [{data_iter_step}/{len(data_loader)}]: loss = {batch_loss.compute()}, lr = {lr}"
            )

    lr_schedule.step()
    return {"loss": float(epoch_loss.compute().detach().cpu())}
