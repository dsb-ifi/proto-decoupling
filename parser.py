import argparse
import yaml
import toml
import os
import torch

class ArgParser:
    def __init__(self, description="MiMES"):
        self.parser = argparse.ArgumentParser(description=description, add_help=True)
        self._add_arguments()

    @staticmethod
    def bool_flag(s):
        """
        Parse boolean arguments from the command line.
        """
        FALSY_STRINGS = {"off", "false", "0"}
        TRUTHY_STRINGS = {"on", "true", "1"}
        if s.lower() in FALSY_STRINGS:
            return False
        elif s.lower() in TRUTHY_STRINGS:
            return True
        else:
            raise argparse.ArgumentTypeError("invalid value for a boolean flag")
    
    @staticmethod
    def parse_torch_dtype(s: str):
        mapping = {
            "torch.float32": torch.float32,
            "torch.float": torch.float32,  # sometimes float is used to represent float32
            "torch.float64": torch.float64,
            "torch.double": torch.float64,
            "torch.float16": torch.float16,
            "torch.half": torch.float16,
            "torch.bfloat16": torch.bfloat16,
        }
        try:
            return mapping[s]
        except KeyError:
            raise argparse.ArgumentTypeError(f"Unknown dtype: {s}")
    

    def _add_arguments(self):
        self.parser.add_argument(
            "--config",
            type=str,
            default=None,
            help="Path to the YAML configuration file."
        )
        self.parser.add_argument(
            "--stdout",
            type=self.bool_flag,
            default=False,
            help="Name of job to run."
        )
        self.parser.add_argument(
            "--custom_runid",
            required=True,
            type=str,
            help="Name of job to run."
        )
        # Model parameters
        self.parser.add_argument(
            "--arch",
            default="vit_small",
            type=str,
            choices=[
                "vit_tiny",
                "vit_small",
                "vit_base",
                "vit_large",
                "resnet50"
            ],
            help="""Name of architecture to train.""",
        )
        self.parser.add_argument(
            "--patch_size",
            default=16,
            type=int,
            help="""Size in pixels
            of input square patches - default 16.""",
        )
        self.parser.add_argument(
            "--n_components",
            default=1024,
            type=int,
            help="""Number of Gaussian components in the Gaussian Mixture Model (GMM).""",
        )
        self.parser.add_argument(
            "--momentum_teacher",
            default=0.99,
            type=float,
            help="""Base EMA
            parameter for teacher update. The value is increased to 1 during training with cosine schedule.
            We recommend setting a higher value with small batches: for example use 0.9995 with batch size of 256.""",
        )
        self.parser.add_argument(
            "--drop_path_rate",
            type=float,
            default=0.1,
            help="""Drop path rate for student network.""",
        )
        self.parser.add_argument(
            "--embed_dim",
            default=256,
            type=int,
            help="Dimensionality of the embedding vector.",
        )
        self.parser.add_argument(
            "--step_size",
            default=0.99,
            type=float,
            help="Fixed step size value, is overwritten if step_size_scheduling is set to True.",
        )
        self.parser.add_argument(
            "--step_size_scheduling",
            default=True,
            type=self.bool_flag,
            help="If True, overrides step_size with a predefined scheduler.",
        )
        self.parser.add_argument(
            "--n_partitions",
            default=8,
            type=int,
            help="Amount of partitions to use."
        )
        self.parser.add_argument(
            "--use_temperature",
            default=False,
            type=self.bool_flag,
            help="Whether to apply temperature scaling before the softmax."
        )

        # Temperature parameters
        self.parser.add_argument(
            "--student_temp",
            default=0.1,
            type=float,
            help="Temperature for student logits prior to softmax.",
        )
        self.parser.add_argument(
            "--warmup_teacher_temp",
            default=0.04,
            type=float,
            help="""Initial value for the teacher temperature: 0.04 works well in most cases.
            Try decreasing it if the training loss does not decrease.""",
        )
        self.parser.add_argument(
            "--teacher_temp",
            default=0.07,
            type=float,
            help="""Final value (after linear warmup)
            of the teacher temperature. For most experiments, anything above 0.07 is unstable. We recommend
            starting with the default value of 0.04 and increase this slightly if needed.""",
        )
        self.parser.add_argument(
            "--warmup_teacher_temp_epochs",
            default=30,
            type=int,
            help="Number of warmup epochs for the teacher temperature (Default: 30).",
        )

        # Training/Optimization parameters
        self.parser.add_argument(
            "--normalize_head",
            type=self.bool_flag,
            default=False,
            help="Whether to normalize the output of the projection head."
        )
        self.parser.add_argument(
            "--weight_decay",
            type=float,
            default=0.000001,
            help="""Initial value of the
            weight decay. With ViT, a smaller value at the beginning of training works well.""",
        )
        self.parser.add_argument(
            "--weight_decay_end",
            type=float,
            default=1e-6,
            help="""Final value of the
            weight decay. We use a cosine schedule for WD and using a larger decay by
            the end of training improves performance for ViTs.""",
        )
        self.parser.add_argument(
            "--clip_grad",
            type=float,
            default=3.0,
            help="""Maximal parameter
            gradient norm if using gradient clipping. Clipping with norm .3 ~ 1.0 can
            help optimization for larger ViT architectures. 0 for disabling.""",
        )
        self.parser.add_argument(
            "--batch_size",
            default=32,
            type=int,
            help="Per-GPU batch-size : number of distinct images loaded on one GPU.",
        )
        self.parser.add_argument(
            "--epochs", default=100, type=int, help="Number of epochs of training."
        )
        self.parser.add_argument(
            "--save_interval",
            default=1,
            type=int,
            help="Interval of epochs at which the checkpoint should be saved."
        )
        self.parser.add_argument(
            "--regularization_strength",
            default=1,
            type=int,
            help="Select the strength of the entropy term."
        )
        self.parser.add_argument(
            "--use_bn_in_head",
            default=False,
            type=self.bool_flag,
            help="Whether to use batch normalization in projection head."
        )
        self.parser.add_argument(
            "--centering",
            default=False,
            type=self.bool_flag,
            help="Whether to use centering on the teacher stream."
        )
        self.parser.add_argument(
            "--use_sinkhorn",
            default=False,
            type=self.bool_flag,
            help="Whether to use sinkhorn knopp regularization."
        )
        self.parser.add_argument(
            "--center_momentum",
            default=0.9,
            type=float,
            help="What value to choose for the centering momentum."
        )
        self.parser.add_argument(
            "--lr",
            default=None,
            type=float,
            help="""Learning rate at the end of
            linear warmup (highest LR used during training). The learning rate is linearly scaled
            with the batch size, and specified here for a reference batch size of 256.""",
        )
        self.parser.add_argument(
            "--warmup_epochs",
            default=10,
            type=int,
            help="Number of epochs for the linear learning-rate warm up.",
        )
        self.parser.add_argument(
            "--min_lr",
            type=float,
            default=1e-6,
            help="""Target LR at the
            end of optimization. We use a cosine LR schedule with linear warmup.""",
        )
        self.parser.add_argument(
            "--optimizer",
            default="adamw",
            type=str,
            choices=["adamw", "lars"],
            help="""Type of optimizer. Currently only support adamw""",
        )
        self.parser.add_argument(
            "--compute_dtype",
            default=torch.float32,
            type=self.parse_torch_dtype,
            help= "Choose which data type should be used when performing computations."
        )
        self.parser.add_argument(
            "--use_partitioning",
            type=self.bool_flag,
            default=True,
            help="Whether to use partitioning strategy."
        )
        self.parser.add_argument(
            "--use_annealing",
            type=self.bool_flag,
            default=True,
            help="Whether to use annealing EM version to smoothen out the responsibility scores."
        )
        self.parser.add_argument(
            "--use_reinit",
            type=self.bool_flag,
            default=True,
            help="""Whether we want to apply our re-distribute functionality. When one component's weight exceeds our weight threshold,
                    we re-distribute it's weight with the component with least weight. The component which had the least weight gets
                    randomly re-initialized."""
        )
        self.parser.add_argument(
            "--rescale_means",
            type=self.bool_flag,
            default=True,
            help="Whether to rescale the top component's means with the suqare root of its norm."
        )
        self.parser.add_argument(
            "--weight_threshold",
            type=float,
            default=1e-3,
            help="""Threshold for determining "large" mixture component weights.
            If there are components with weight exceeding this amount, we will 
            reassign the mixture component with the least weight to a prototype
            with some perturbation away. Their combined weight is evenly spread
            between them.""",
        )
        self.parser.add_argument(
            "--smoothing_factor_begin",
            type=float,
            default=0.1,
            help="What strength the smoothening for the annealing should start with."
        )
        self.parser.add_argument(
            "--smoothing_factor_end",
            type=float,
            default=1.0,
            help="""What choice of smoothing factor for the annealing that should be used at the end of the scheduler.""",
        )
        self.parser.add_argument(
            "--smoothing_epochs",
            type=int,
            default=0,
            help="""How many epochs to use for the smoothing factor scheduler
                    until the scheduler reaches 'smoothing_factor_end'.
                    If set to 0 it defaults to total number of epochs."""
        )
        self.parser.add_argument('--freeze_prototypes', default=0, type=int, help="""Number of epochs
        during which we keep the prototypes fixed.""")
        
        self.parser.add_argument('--forgetting_factor_intercept', default=0.89, type=float, help="""
        Decides which value the forgetting factor scheduler should start at inthe beginning of training""")
        
        self.parser.add_argument('--forgetting_factor_increment', default=0.001, type=float, help="""
        Chooses the speed of convergence to the set highest forgetting factor 0.99, if set to 1 it converges to 0.99 
        early in training, if set to something low it converges to that vlaue more conservatively.""")
        self.parser.add_argument('--kappa', default=1.0, type=float, help="""Used in vMF-KMeans variant.""")


        # Multi-crop parameters
        self.parser.add_argument(
            "--global_crops_scale",
            type=float,
            nargs="+",
            default=(0.32, 1.0),
            help="""Scale range of the cropped image before resizing, relatively to the origin image.
            Used for large global view cropping. When disabling multi-crop (--local_crops_number 0), we
            recommand using a wider range of scale ("--global_crops_scale 0.14 1." for example)""",
        )
        self.parser.add_argument(
            "--local_crops_number",
            type=int,
            default=6,
            help="""Number of small
            local views to generate. Set this parameter to 0 to disable multi-crop training.
            When disabling multi-crop we recommend to use "--global_crops_scale 0.14 1." """,
        )
        self.parser.add_argument(
            "--local_crops_scale",
            type=float,
            nargs="+",
            default=(0.05, 0.32),
            help="""Scale range of the cropped image before resizing, relatively to the origin image.
            Used for small local view cropping of multi-crop.""",
        )
        self.parser.add_argument(
            "--breaking_epoch",
            type=int,
            default=0,
            help="""Set to epoch which to interupt training, set to 0 to disable.""",
        )

        # Misc
        self.parser.add_argument(
            "--data_path",
            default="../../../../../../data/ImageNet2012/train",
            type=str,
            help="Please specify path to the ImageNet training data.",
        )
        self.parser.add_argument(
            "--savedir",
            required=True,
            type=str,
            help="Path to save logs and checkpoints.",
        )
        self.parser.add_argument(
            "--seed",
            default=0,
            type=int,
            help="Set seed for reproducibility.",
        )
        self.parser.add_argument(
            "--prefetch",
            default=2,
            type=int,
            help="Prefetch factor for dataloader.",
        )
        self.parser.add_argument(
            '--resume',
            default=None,
            type=str,
            help="Specify path to checkpoint.pth where saved checkpoints are."
        )
        self.parser.add_argument(
            "--num_workers",
            default=7,
            type=int,
            help="Number of data loading workers per GPU.",
        )
        ## Distributed settings
        self.parser.add_argument(
            "--ddp_backend",
            default="nccl",
            type=str,
            help="Distributed Data Parallel backend. Default is 'nccl'."
        )
        self.parser.add_argument(
            "--ddp_url",
            default="env://",
            type=str,
            help="URL for setting up distributed training. Default is 'env://'."
        )
        self.parser.add_argument(
            "--ddp_master_address",
            default=os.environ.get("MASTER_ADDR"),
            type=str,
            help="Master address for distributed training from the MASTER_ADDR environment variable."
        )
        self.parser.add_argument(
            "--ddp_master_port",
            default=os.environ.get("MASTER_PORT"),
            type=str,
            help="Master port for distributed training from the MASTER_PORT environment variable."
        )
        self.parser.add_argument(
            "--world_size",
            default=int(os.environ.get("WORLD_SIZE")) if os.environ.get("WORLD_SIZE") is not None else None,
            type=int,
            help="World size for distributed training from the WORLD_SIZE environment variable."
        )
        self.parser.add_argument(
            "--rank",
            default=int(os.environ.get("RANK")) if os.environ.get("RANK") is not None else None,
            type=int,
            help="Rank for distributed training from the RANK environment variable."
        )
        self.parser.add_argument(
            "--local_world_size",
            default=int(os.environ.get("LOCAL_WORLD_SIZE")) if os.environ.get("LOCAL_WORLD_SIZE") is not None else None,
            type=int,
            help="Local world size for distributed training from the LOCAL_WORLD_SIZE environment variable."
        )
        self.parser.add_argument(
            "--local_rank",
            default=int(os.environ.get("LOCAL_RANK")) if os.environ.get("LOCAL_RANK") is not None else None,
            type=int,
            help="Local rank for distributed training from the LOCAL_RANK environment variable."
        )

    def get_args(self):
        # First parse to check if a configuration file was provided.
        args, remaining_argv = self.parser.parse_known_args()
        
        if args.config:
            ext = os.path.splitext(args.config)[1].lower()
            with open(args.config, 'r') as f:
                if ext == '.toml':
                    config_dict = toml.load(f)
                else:
                    config_dict = yaml.safe_load(f)
            
            if not isinstance(config_dict, dict):
                self.parser.error("Configuration file must contain a mapping at the top level.")
            
            # Normalize keys by replacing dashes with underscores.
            config_dict = {k.replace('-', '_'): v for k, v in config_dict.items()}
            
            # Validate that each key in the configuration exists in the parser.
            valid_keys = {action.dest for action in self.parser._actions}
            for key in config_dict:
                if key not in valid_keys:
                    self.parser.error(f"Unknown configuration key in file: {key}")
            
            # Update parser defaults with configuration values.
            self.parser.set_defaults(**config_dict)
        
        # Final parse; CLI arguments override configuration defaults.
        args = self.parser.parse_args()
        return args