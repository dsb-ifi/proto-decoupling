from calendar import c
import os
import time
import torch
import torch.nn as nn
import random
import numpy as np
from torch.nn import functional as F
from models.head import ProjectionHead
from models.gmm import OnlineGaussianMixtureModel
import models
import torch.distributed as dist
from parser import ArgParser
from torchvision import models as torchvision_models
from logger import LogCollator
from utils import *
from loss import CARPLoss, DINOLoss


def set_seed(seed):
    # We set an initial seed first at epoch 0 for reproduciability
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def train_decoupling(args):
    # ============ Setup distributed training ... ============
    setup_distributed(args)
    print("Setup distributed training !", flush=True)
    rank = local_rank = 0
    if args.rank is not None:
        rank = args.rank
    if args.local_rank is not None:
        local_rank = args.local_rank
    # ============ Initialize Logger =============
    savedir = os.path.join(args.savedir, args.custom_runid)
    logger = LogCollator(
        runid=args.custom_runid,
        root=savedir,
        rank=rank,
        local_rank=local_rank,
        stdout=args.stdout
    )
    # ============ preparing data ... ============
    train_loader = parse_data(
        global_crops_scale=args.global_crops_scale,
        local_crops_scale=args.local_crops_scale,
        local_crops_number=args.local_crops_number,
        data_path=args.data_path,
        seed=args.seed,
        prefetch=args.prefetch, 
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        distributed=True if dist.is_initialized() else False,
    )

    # ============ building student and teacher networks ... ============
    if args.arch == 'resnet50':
        student = torchvision_models.__dict__[
            args.arch](zero_init_residual=True)
        teacher = torchvision_models.__dict__[
            args.arch](zero_init_residual=True)
        in_dim = student.fc.weight.shape[1] # In dim to head
    else:
        student = models.__dict__[args.arch](
            patch_size = args.patch_size,
            drop_path_rate = args.drop_path_rate,
            return_all_tokens=False,
        )
        teacher = models.__dict__[args.arch](
            patch_size = args.patch_size,
            drop_path_rate = 0.0,
            return_all_tokens=False,
        )
        in_dim = student.num_features # In dim to head
    student = MultiCropWrapper(student,
                        ProjectionHead(
                            in_dim = in_dim,
                            bottleneck_dim = args.embed_dim,
                            use_bn = args.use_bn_in_head,
                            normalize_head=args.normalize_head,
                            )
    )
    teacher = MultiCropWrapper(
        teacher,
        ProjectionHead(
            in_dim=in_dim,
            bottleneck_dim=args.embed_dim,
            use_bn = args.use_bn_in_head,
            normalize_head=args.normalize_head,
        )
    ) 
    torch.cuda.reset_peak_memory_stats()
    student = student.cuda()
    teacher = teacher.cuda()               
    # We compute the batch size with the total number of crops (2 global crops)
    total_batch_size = args.batch_size * (args.local_crops_number + 2)
    gmm = OnlineGaussianMixtureModel(
        n_components = args.n_components,
        embed_dim = args.embed_dim,
        n_samples = args.n_samples,
        batch_size = total_batch_size,
        backprop = args.backprop,
        partitioning_strategy = args.partitioning_strategy,
        n_partitions = args.n_partitions,
        em_variant = args.em_variant,
        weight_normalization = args.weight_normalization,
        use_partitioning = args.use_partitioning,
        use_annealing = args.use_annealing,
        rescale_means = args.rescale_means,
        smoothing_factor_begin=args.smoothing_factor_begin,
        forgetting_factor_intercept=args.forgetting_factor_intercept,
        forgetting_factor_increment=args.forgetting_factor_increment,
    ).cuda()

    # If this is set to true we load means initialized with K-Means
    if args.initialize_means:
        set_gmm_means(gmm, args.means_path, total_batch_size)
    
    if has_batchnorms(student):
        student = nn.SyncBatchNorm.convert_sync_batchnorm(student)
        teacher = nn.SyncBatchNorm.convert_sync_batchnorm(teacher)

        teacher = nn.parallel.DistributedDataParallel(
        teacher, device_ids=[args.local_rank])
        teacher_without_ddp = teacher.module
    else:
        teacher_without_ddp = teacher
    # Move student to DDP
    student = nn.parallel.DistributedDataParallel(
        student, device_ids=[args.local_rank])
    # teacher and student start with the same weights
    teacher_without_ddp.load_state_dict(student.module.state_dict())
    # No gradients for teacher
    for p in teacher.parameters():
        p.requires_grad = False
    # move networks to gpu
    print(
        f"Student and Teacher are built: they are both {args.arch} network.", flush=True
    )

    # total number of crops = 2 global crops + local_crops_number
    args.ncrops = args.local_crops_number + 2

    # ============ preparing loss ... ============
    if args.use_partitioning:
        criterion = CARPLoss(n_crops=(args.local_crops_number + 2),
                            out_dim=args.n_components,
                            regularization_strength=args.regularization_strength,
                            n_partitions=args.n_partitions,
                            )
    else:
        criterion = DINOLoss(n_crops=(args.local_crops_number + 2),
                        out_dim=args.n_components,
                        centering=args.centering,
                        center_momentum=args.center_momentum,
                        use_sinkhorn=args.use_sinkhorn,
                        )
    criterion = criterion.cuda()
    

    # ============ preparing optimizer ... ============
    params_groups = get_params_groups(student)

    if args.optimizer == "adamw":
        optimizer = torch.optim.AdamW(params_groups)  # to use with ViTs
    elif args.optimizer == "lars":
        optimizer = LARS(params_groups)

    # init optimizer
    optimizer.zero_grad()
    scaler = torch.cuda.amp.GradScaler(enabled=(args.compute_dtype in [torch.float16]))


    # ============ init schedulers ... ============
    lr_schedule = cosine_scheduler(
        args.lr *  (args.batch_size *
                   dist.get_world_size()) / 256.,  # linear scaling rule
        args.min_lr,
        args.epochs, len(train_loader),
        warmup_epochs=args.warmup_epochs,
    )
    if args.smoothing_epochs > 0:
        smoothing_factor_iterations = len(train_loader)*args.smoothing_epochs
    else:
        smoothing_factor_iterations = len(train_loader)*args.epochs 
    smoothing_factor_schedule = torch.linspace(args.smoothing_factor_begin, args.smoothing_factor_end, smoothing_factor_iterations)
    wd_schedule = cosine_scheduler(
        args.weight_decay,
        args.weight_decay_end,
        args.epochs,
        len(train_loader),
    )
    teacher_temp_schedule = cosine_scheduler(
        base_value=args.teacher_temp,
        final_value=args.teacher_temp,
        epochs=args.epochs,
        niter_per_ep=len(train_loader),
        warmup_epochs=args.warmup_teacher_temp_epochs,
        start_warmup_value=args.warmup_teacher_temp,
    )
    # momentum parameter is increased to 1. during training with a cosine schedule
    momentum_schedule = cosine_scheduler(
        args.momentum_teacher, 1, args.epochs, len(train_loader)
    )
    print(f"Loss, optimizer and schedulers ready.", flush=True)


    # ============ optionally resume training ... ============
    start_epoch = 0
    if args.resume is not None:
        start_epoch = resume_from_checkpoint(
            args.resume,
            student=student,
            teacher=teacher,
            gmm=gmm,
            optimizer=optimizer,
            scaler=scaler,
            )
    if start_epoch == 0:
        set_seed(args.seed)

    print("Starting MiMES training !", flush=True)
    for epoch in range(start_epoch, args.epochs):
        if hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(epoch)

        # ============ training one epoch of MaSSL ... ============
        train_one_epoch(
            student,
            teacher,
            teacher_without_ddp,
            gmm,
            criterion,
            train_loader,
            optimizer,
            lr_schedule,
            wd_schedule,
            momentum_schedule,
            teacher_temp_schedule,
            smoothing_factor_schedule,
            epoch,
            scaler,
            logger,
            args,
        )
        
        if args.local_rank == 0:
            # ============ writing logs ... ============
            save_dict = {
                "student": student.state_dict(),
                "teacher": teacher.state_dict(),
                "gmm": gmm.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch + 1,
                "args": args,
                'rng_state': torch.get_rng_state(),
                'cuda_rng_state': torch.cuda.get_rng_state_all(),
            }
            if scaler is not None:
                save_dict["scaler"] = scaler.state_dict()
            
            save_checkpoint(
                args.custom_runid,
                save_dict,
                savedir,
                args.save_interval
                            )
        if (epoch+1) == args.breaking_epoch:
            print(f"Reached breaking epoch: {args.breaking_epoch}, cancelling training.")
            break



def train_one_epoch(
    student,
    teacher,
    teacher_without_ddp,
    gmm,
    criterion_loss,
    data_loader,
    optimizer,
    lr_schedule,
    wd_schedule,
    momentum_schedule,
    teacher_temp_schedule,
    smoothing_factor_schedule,
    epoch,
    scaler,
    logger,
    args
):
    iterations_per_epoch = len(data_loader)
    for i, (images) in enumerate(data_loader):

        # measure data loading time
        it = iterations_per_epoch * epoch + i  # global training iteration

        lr = lr_schedule[it]
        m = momentum_schedule[it]
        teacher_temp = teacher_temp_schedule[it]
        
        gmm.smoothing_factor = smoothing_factor_schedule[it]

        # move images to gpu
        images = [img.to(f'cuda:{args.local_rank}') for img in images]

        # update learning rate according to schedule
        for j, param_group in enumerate(optimizer.param_groups):
            param_group["lr"] = lr
            if j == 0:  # only the first group is regularized
                param_group["weight_decay"] = wd_schedule[it]

        # NOTE: Mixed precision training only works on the encoders, the assignments are more senstive
        with torch.autocast(device_type='cuda', dtype=args.compute_dtype):
            student_output = student(images)
            teacher_output = teacher(images[0]) # Pass only the global crops


        teacher_output = teacher_output.float()
        student_output = student_output.float()
        if epoch >= args.freeze_prototypes: 
            with torch.no_grad():
                if args.step_size_scheduling:
                    gmm.EM_algorithm(teacher_output, it, step_size_scheduling=True)
                else:
                    gmm.EM_algorithm(teacher_output, it)

                if args.use_reinit:
                    # Check for components with too much weight, reassign if there are any
                    gmm.control_component_weights(args.weight_threshold)
        
        # Retrieve means from the GMM 
        prototypes = gmm.forward(teacher_output)

        if args.use_partitioning:
            student_output = torch.einsum("bd, pkd->pbk", student_output, prototypes)
            teacher_output = torch.einsum("bd, pkd->pbk", teacher_output, prototypes.detach())
        else:
            student_output = torch.einsum("bd, kd->bk", student_output, prototypes)
            teacher_output = torch.einsum("bd, kd->bk", teacher_output, prototypes.detach())

        loss = criterion_loss(student_output, teacher_output, args.student_temp, teacher_temp)

        optimizer.zero_grad()

        scaler.scale(loss).backward()

        # Clip gradients if enabled
        if args.clip_grad:
            scaler.unscale_(optimizer)
            param_norms = clip_gradients(student, args.clip_grad)
            
        scaler.step(optimizer)
        scaler.update()

        # EMA update for the teacher
        with torch.no_grad():
            for param_q, param_k in zip(student.module.parameters(), teacher_without_ddp.parameters()):
                param_k.data.mul_(m).add_((1 - m) * param_q.detach().data)
        


        logger(
            time=time.time(), epoch=epoch, iteration=it, loss=loss.item(), last_lr=lr
        )


if __name__ == "__main__":
    parser = ArgParser()
    args = parser.get_args()
    if args.local_rank == 0:
        print(f"The following arguments have been used in this run\n{vars(args)}")
    train_decoupling(args)