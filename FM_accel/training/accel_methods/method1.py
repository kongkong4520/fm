import torch
import torchvision.transforms as T


def compute_loss(
    model,
    path,
    samples,
    conditioning,
    device,
    args,
    teacher_model=None,
    raw_samples=None,
):
    """
    REPA (Representation Alignment) acceleration method.
    """
    # Standard FM setup
    samples = samples * 2.0 - 1.0
    noise = torch.randn_like(samples).to(device)

    # Import skewed_timestep_sample locally to avoid circular import issues if any
    # But since train_loop imports method1, method1 importing train_loop is circular.
    # So I should duplicate the function or move it to utils.
    # For now, I will duplicate it to be safe and quick.
    def skewed_timestep_sample(num_samples: int, device: torch.device) -> torch.Tensor:
        P_mean = -1.2
        P_std = 1.2
        rnd_normal = torch.randn((num_samples,), device=device)
        sigma = (rnd_normal * P_std + P_mean).exp()
        time = 1 / (1 + sigma)
        time = torch.clip(time, min=0.0001, max=1.0)
        return time

    if args.skewed_timesteps:
        t = skewed_timestep_sample(samples.shape[0], device=device)
    else:
        t = torch.rand(samples.shape[0], device=device)

    path_sample = path.sample(t=t, x_0=noise, x_1=samples)
    x_t = path_sample.x_t
    u_t = path_sample.dx_t

    with torch.cuda.amp.autocast():
        # REPA Logic
        if teacher_model is not None:
            model_output, z_student = model(
                x_t, t, extra=conditioning, return_repa_feat=True
            )
        else:
            # Fallback if teacher is missing but accel_mode=1 selected
            model_output = model(x_t, t, extra=conditioning, return_repa_feat=False)
            z_student = None

        # 1. FM Loss
        loss_fm = torch.pow(model_output - u_t, 2).mean()

        # 2. REPA Loss
        loss_repa = 0.0
        if teacher_model is not None and raw_samples is not None:
            with torch.no_grad():
                # Resize to 224x224 for DINOv2
                # raw_samples is [N, C, H, W] in [0, 1]
                resize = T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC)
                normalize = T.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                )

                teacher_input = resize(raw_samples)
                teacher_input = normalize(teacher_input)

                teacher_output = teacher_model.forward_features(teacher_input)
                z_teacher = teacher_output["x_norm_clstoken"]
                # 提取 patch tokens 而不仅仅是 CLS
                # z_teacher = teacher_output["x_norm_patchtokens"] # [N, Num_Patches, D_teacher]

            z_student_norm = torch.nn.functional.normalize(z_student, dim=-1)
            z_teacher_norm = torch.nn.functional.normalize(z_teacher, dim=-1)
            loss_repa = -(z_student_norm * z_teacher_norm).sum(dim=-1).mean()

        loss = loss_fm + args.proj_coeff * loss_repa

    return loss
