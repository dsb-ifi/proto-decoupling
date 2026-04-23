import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.nn import Module
import torch.distributed as dist
import os 
from augmentations import DataAugmentationMiMES
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, DistributedSampler, RandomSampler
import numpy as np
from functools import partial
from einops import rearrange

def clip_gradients(model, clip):
    norms = []
    for name, p in model.named_parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            norms.append(param_norm.item())
            clip_coef = clip / (param_norm + 1e-6)
            if clip_coef < 1:
                p.grad.data.mul_(clip_coef)
    return norms



def setup_distributed(args):
    world_size = rank = local_rank = local_world_size = None
    distparams = [
    'world_size', 'rank', 'local_world_size', 'local_rank',
    'ddp_master_address', 'ddp_master_port'
    ]
    missing = [k for k in distparams if getattr(args, k) is None]

    if missing:
        print(f'Missing args: {",".join(missing)} for distributed training.\n')

    world_size, rank, local_world_size, local_rank, _, _  = [getattr(args, k) for k in distparams]
    torch.cuda.set_device(local_rank)
    dist.init_process_group(
        backend=args.ddp_backend, init_method=args.ddp_url, 
        world_size=world_size, rank=rank
    )
    dist.barrier()

def dec_collate_fn(batch, dtype=torch.float32):
    def _extract_views(sample):
        # ImageFolder returns (views, target). We only need views for SSL training.
        if isinstance(sample, tuple) and len(sample) == 2:
            maybe_views, maybe_target = sample
            if isinstance(maybe_target, (int, np.integer)):
                return maybe_views
            if torch.is_tensor(maybe_target) and maybe_target.ndim == 0:
                return maybe_views
        return sample

    views_batch = [_extract_views(sample) for sample in batch]
    first = views_batch[0]

    if isinstance(first, (tuple, list)) and len(first) == 2 and all(torch.is_tensor(x) for x in first):
        # Each sample contains (global_crops, local_crops).
        global_crops = [x[0].to(dtype) for x in views_batch]
        local_crops = [x[1].to(dtype) for x in views_batch]
        global_crops = torch.stack(global_crops, dim=1)
        local_crops = torch.stack(local_crops, dim=1)
        return [global_crops, local_crops]

    if isinstance(first, (tuple, list)) and len(first) == 1 and torch.is_tensor(first[0]):
        # Backward compatibility for tuple-wrapped global-only crops.
        global_crops = [x[0].to(dtype) for x in views_batch]
        global_crops = torch.stack(global_crops, dim=1)
        return [global_crops]

    if torch.is_tensor(first):
        # ImageFolder global-only path.
        global_crops = [x.to(dtype) for x in views_batch]
        global_crops = torch.stack(global_crops, dim=1)
        return [global_crops]

    raise TypeError(f"Unsupported batch format for collate_fn: {type(first)}")

def parse_data(global_crops_scale, 
               local_crops_scale,
               local_crops_number,
               data_path,
               seed,
               prefetch,
               batch_size,
               num_workers,
               distributed,
               dtype=torch.float32): 


    train_augs = DataAugmentationMiMES(
        global_crops_scale=global_crops_scale,
        local_crops_scale=local_crops_scale,
        local_crops_number=local_crops_number,
    )
    traindata = ImageFolder(root=data_path, transform=train_augs)

    if distributed:
        trainsampler = DistributedSampler(traindata,
                                          num_replicas=dist.get_world_size(),
                                          rank=dist.get_rank(),
                                          seed=seed,
                                          drop_last=True,
                                          shuffle=True)
    else:
        generator = torch.Generator()
        generator.manual_seed(seed)
        trainsampler = RandomSampler(traindata, generator=generator)

    # Use partial to create a collate function with the specified dtype
    collate_fn_with_dtype = partial(dec_collate_fn, dtype=dtype)

    loader_kwargs = {
        "dataset": traindata,
        "batch_size": batch_size,
        "sampler": trainsampler,
        "num_workers": num_workers,
        "persistent_workers": num_workers > 0,
        "collate_fn": collate_fn_with_dtype,
        "pin_memory": True,
    }
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = prefetch

    trainloader = DataLoader(**loader_kwargs)
    return trainloader



def get_params_groups(model):
    regularized = []
    not_regularized = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # we do not regularize biases nor Norm parameters
        if name.endswith(".bias") or len(param.shape) == 1:
            not_regularized.append(param)
        else:
            regularized.append(param)
    return [{'params': regularized}, {'params': not_regularized, 'weight_decay': 0.}]

def cosine_scheduler(base_value, final_value, epochs, niter_per_ep, warmup_epochs=0, start_warmup_value=0):
    warmup_schedule = np.array([])
    warmup_iters = warmup_epochs * niter_per_ep
    if warmup_epochs > 0:
        warmup_schedule = np.linspace(start_warmup_value, base_value, warmup_iters)

    iters = np.arange(epochs * niter_per_ep - warmup_iters)
    schedule = final_value + 0.5 * (base_value - final_value) * (1 + np.cos(np.pi * iters / len(iters)))

    schedule = np.concatenate((warmup_schedule, schedule))
    assert len(schedule) == epochs * niter_per_ep
    return schedule


def save_checkpoint(custom_runid, state_dict, savedir, save_interval=1):
    """
    Save the given state_dict to a checkpoint file.

    The file is saved into the 'checkpoint' folder under logger.savedir with the name
    '{custom_runid}_{epoch:04d}.pth', where custom_runid is an attribute of logger.

    Parameters:
        custom_run_id (str): The custom run ID to be included in the checkpoint filename
        state_dict (dict): The state dictionary to be saved.
        savedir: The directory where the checkpoint file will be saved.
    """
    epoch = state_dict["epoch"]
    full_ckpt = epoch % save_interval == 0

    ckpt_dir = os.path.join(savedir, "checkpoint")
    os.makedirs(ckpt_dir, exist_ok=True)

    if full_ckpt:
        # ---------- full checkpoint ----------
        filename = f"{custom_runid}_{epoch:04d}.pth"
        save_path = os.path.join(ckpt_dir, filename)
        print(f"[checkpoint] saving FULL model to {save_path}")
        torch.save(state_dict, save_path)
        return

    # ---------- prototype-only checkpoint ----------
    protos = {"means": state_dict["gmm"]["means"]}
    if not protos:                         # safety check
        print(f"[checkpoint] epoch {epoch}: no prototype found, skipping save")
        return

    proto_state = {
        "gmm": protos,
        "epoch": epoch
    }
    filename = f"{custom_runid}_{epoch:04d}.pth"
    save_path = os.path.join(ckpt_dir, filename)
    print(f"[checkpoint] saving PROTOTYPES ONLY to {save_path}")
    torch.save(proto_state, save_path)

def resume_from_checkpoint(checkpoint_path, **kwargs):
    """
    Resume from a checkpoint specified by args.resume.

    This function loads a checkpoint from the file path provided in args.resume,
    and restores the state dictionaries for all provided objects (e.g., models, optimizer, scaler).
    It also retrieves run variables such as the current epoch.

    Parameters:
        checkpoint_path (str): The path to the checkpoint file.
        **kwargs: Keyword arguments where the key is the name of the state in the checkpoint
                  (e.g., 'student', 'teacher', 'gmm', 'optimizer', 'scaler') and the value is the
                  corresponding object whose state_dict should be updated.

    Returns:
        int: The epoch number stored in the checkpoint (default is 0 if not found).
    """
    if not os.path.isfile(checkpoint_path):
        print(f"Checkpoint file does not exist: {checkpoint_path}")
        return 0

    print(f"Resuming from checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    # Load state dicts for provided objects.
    for key, obj in kwargs.items():
        if key in checkpoint and obj is not None:
            try:
                if isinstance(obj, Module):
                    msg = obj.load_state_dict(checkpoint[key], strict=True)
                else:
                    msg = obj.load_state_dict(checkpoint[key])

                print(f"Loaded '{key}' from checkpoint: {checkpoint_path}. Message: {msg}")
            except Exception as e:
                print(f"Error loading '{key}' from checkpoint: {checkpoint_path}. Error: {e}")
        else:
            print(f"Key '{key}' not found in checkpoint: {checkpoint_path}")
    
    rng_state = checkpoint.get('rng_state', None)
    cuda_rng_state = checkpoint.get('cuda_rng_state', None)

    if rng_state is not None:
        torch.set_rng_state(rng_state)
        print("CPU RNG state restored from checkpoint.")

    if cuda_rng_state is not None:
        torch.cuda.set_rng_state_all(cuda_rng_state)
        print("CUDA RNG state restored from checkpoint.")

    # Extract run variables (e.g., current epoch)
    epoch = checkpoint.get('epoch', 0)

    # Clean up
    del checkpoint
    torch.cuda.empty_cache()

    return epoch

def set_gmm_means(gmm, means_path, total_batch_size):
    checkpoint = torch.load(means_path)
    gmm.load_state_dict(checkpoint['model']['gmm'], strict=False)
    gmm.initialize_suff_stats(total_batch_size)

def has_batchnorms(model):
    bn_types = (nn.BatchNorm1d, nn.BatchNorm2d,
                nn.BatchNorm3d, nn.SyncBatchNorm)
    for name, module in model.named_modules():
        if isinstance(module, bn_types):
            return True
    return False

class LARS(torch.optim.Optimizer):
    """
    Almost copy-paste from https://github.com/facebookresearch/barlowtwins/blob/main/main.py
    """
    def __init__(self, params, lr=0, weight_decay=0, momentum=0.9, eta=0.001,
                 weight_decay_filter=None, lars_adaptation_filter=None):
        defaults = dict(lr=lr, weight_decay=weight_decay, momentum=momentum,
                        eta=eta, weight_decay_filter=weight_decay_filter,
                        lars_adaptation_filter=lars_adaptation_filter)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g['params']:
                dp = p.grad

                if dp is None:
                    continue

                if p.ndim != 1:
                    dp = dp.add(p, alpha=g['weight_decay'])

                if p.ndim != 1:
                    param_norm = torch.norm(p)
                    update_norm = torch.norm(dp)
                    one = torch.ones_like(param_norm)
                    q = torch.where(param_norm > 0.,
                                    torch.where(update_norm > 0,
                                                (g['eta'] * param_norm / update_norm), one), one)
                    dp = dp.mul(q)

                param_state = self.state[p]
                if 'mu' not in param_state:
                    param_state['mu'] = torch.zeros_like(p)
                mu = param_state['mu']
                mu.mul_(g['momentum']).add_(dp)

                p.add_(mu, alpha=-g['lr'])

class MultiCropWrapper(nn.Module):
    """
    Perform forward pass separately on each resolution input.
    The inputs corresponding to a single resolution are clubbed and single
    forward is run on the same resolution inputs. Hence we do several
    forward passes = number of different resolutions used. We then
    concatenate all the output features and run the head forward on these
    concatenated features.
    """
    def __init__(self, backbone, head):
        super(MultiCropWrapper, self).__init__()
        backbone.fc, backbone.head = nn.Identity(), nn.Identity()
        self.backbone = backbone
        self.head = head

    def forward(self, x):
        if isinstance(x, list):
            output = torch.empty(0).to(x[0].device)
            for crops in x:
                _out = self.backbone(
                    rearrange(
                        crops,
                        'nc b c h w -> (nc b) c h w'
                    )
                )

                # accumulate outputs
                output = torch.cat((output, _out))
        else:
            output = self.backbone(
                rearrange(
                        x,
                        'nc b c h w -> (nc b) c h w'
                    )
            )
        return self.head(output)