"""Structured config schema for NanoFlow. Validated by Hydra at startup."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

from hydra.core.config_store import ConfigStore
from omegaconf import MISSING

# Dataset group


@dataclass
class DatasetConfig:
    _target_: str = MISSING
    _partial_: bool = True
    name: str = MISSING


@dataclass
class MoonsDatasetConfig(DatasetConfig):
    _target_: str = "datasets.MoonsDataset"
    n: int = 8000
    noise: float = 0.05


@dataclass
class FashionDatasetConfig(DatasetConfig):
    _target_: str = "datasets.FashionMNISTDataset"
    root: str = "./data"


@dataclass
class CifarDatasetConfig(DatasetConfig):
    _target_: str = "datasets.CifarDataset"
    root: str = "./data"


@dataclass
class ImageNet256DatasetConfig(DatasetConfig):
    _target_: str = "datasets.ImageNet256Dataset"
    name: str = "imagenet256"
    root: str = "data/imagenet"
    image_size: int = 256
    train_crop: str = "random_resized"
    val_crop: str = "center"
    hflip: bool = True
    lock_path: Optional[str] = None
    num_classes: int = 1000


@dataclass
class ImageNetLatentDatasetConfig(DatasetConfig):
    _target_: str = "datasets.ImageNetLatentDataset"
    name: str = "imagenet256_latent"
    cache_root: str = "/tmp/data/imagenet-256-latent-cache/sd-vae-ft-ema"
    latent_shape: list[int] = field(default_factory=lambda: [4, 32, 32])
    latent_dtype: str = "float16"
    vae: str = "stabilityai/sd-vae-ft-ema"
    transform_image_size: int = 256
    transform_crop: str = "resize"
    cache_version: int = 1
    lru_cache_size: int = 2
    num_classes: int = 1000


@dataclass
class ImageNetLatentMMapDatasetConfig(DatasetConfig):
    _target_: str = "datasets.ImageNetLatentMMapDataset"
    name: str = "imagenet256_latent_mmap"
    cache_root: str = "/tmp/data/imagenet-256-latent-cache/sd-vae-ft-ema-mmap"
    latent_shape: list[int] = field(default_factory=lambda: [4, 32, 32])
    latent_dtype: str = "float16"
    label_dtype: str = "int64"
    vae: str = "stabilityai/sd-vae-ft-ema"
    transform_image_size: int = 256
    transform_crop: str = "resize"
    storage_format: str = "mmap_npy_v1"
    cache_version: int = 1
    num_classes: int = 1000


# Model group


@dataclass
class ModelConfig:
    _target_: str = MISSING


@dataclass
class MLPConfig(ModelConfig):
    _target_: str = "models.MLP"
    hidden_dim: int = 128
    num_layers: int = 4
    time_dim: int = 32


@dataclass
class UNetFashionConfig(ModelConfig):
    _target_: str = "models.UNet"
    in_ch: int = 1
    base_ch: int = 32
    depth: int = 2
    time_dim: int = 64
    use_attn: bool = False


@dataclass
class UNetCifarConfig(ModelConfig):
    _target_: str = "models.UNet"
    in_ch: int = 3
    base_ch: int = 128
    depth: int = 3
    time_dim: int = 256
    use_attn: bool = True


@dataclass
class ClassCondMLPConfig(ModelConfig):
    _target_: str = "models.ClassCondMLP"
    hidden_dim: int = 128
    num_layers: int = 4
    time_dim: int = 32
    num_classes: int = 2


@dataclass
class ClassCondUNetFashionConfig(ModelConfig):
    _target_: str = "models.ClassCondUNet"
    in_ch: int = 1
    base_ch: int = 32
    depth: int = 2
    time_dim: int = 64
    use_attn: bool = False
    num_classes: int = 10


@dataclass
class ClassCondUNetCifarConfig(ModelConfig):
    _target_: str = "models.ClassCondUNet"
    in_ch: int = 3
    base_ch: int = 128
    depth: int = 3
    time_dim: int = 256
    use_attn: bool = True
    num_classes: int = 10


@dataclass
class ClassCondUNetImageNet256LatentConfig(ModelConfig):
    _target_: str = "models.ClassCondUNet"
    in_ch: int = 4
    base_ch: int = 128
    depth: int = 4
    time_dim: int = 512
    use_attn: bool = True
    num_classes: int = 1000


@dataclass
class ClassCondDiTImageNet256LatentConfig(ModelConfig):
    _target_: str = "models_dit.ClassCondDiT"
    _recursive_: bool = True
    in_ch: int = 4
    latent_size: int = 32
    patch_size: int = 2
    num_classes: int = 1000
    backbone: Any = MISSING
    time_dim: Optional[int] = None
    class_dim: Optional[int] = None
    pos_embedding: Any = MISSING
    use_gradient_checkpointing: bool = False


@dataclass
class ClassCondDeferredMaskingDiTImageNet256LatentConfig(ModelConfig):
    _target_: str = "models_dit.ClassCondDeferredMaskingDiT"
    _recursive_: bool = True
    in_ch: int = 4
    latent_size: int = 32
    patch_size: int = 2
    num_classes: int = 1000
    patch_mixer: Any = MISSING
    masker: Optional[Any] = None
    backbone: Any = MISSING
    time_dim: Optional[int] = None
    class_dim: Optional[int] = None
    pos_embedding: Any = MISSING
    use_gradient_checkpointing: bool = False


# VAE group


@dataclass
class VAECacheTransformConfig:
    _target_: str = "image_transforms.build_cache_transform"
    image_size: int = 256
    crop: str = "resize"
    hflip: bool = False


@dataclass
class VAEConfig:
    _target_: str = "vae.VAEWrapper"
    model_id: str = MISSING
    backend: str = "diffusers_autoencoder_kl"
    revision: Optional[str] = None
    subfolder: Optional[str] = None
    latent_shape: list[int] = field(default_factory=lambda: [4, 32, 32])
    image_size: int = 256
    scaling_factor: Optional[float] = None
    torch_dtype: str = "float32"
    sample_posterior: bool = False
    local_files_only: bool = False


# Flow group


@dataclass
class FlowConfig:
    _target_: str = MISSING


@dataclass
class CondOTConfig(FlowConfig):
    _target_: str = "flow.CondOT"


# Training group


class LossMode(str, Enum):
    mse = "mse"
    masked_mse = "masked_mse"


class OptimizerType(str, Enum):
    adam = "adam"
    adamw = "adamw"


class InitFromWeights(str, Enum):
    raw = "raw"
    ema = "ema"


@dataclass
class TrainingConfig:
    epochs: int = 100
    batch_size: int = 128
    lr: float = 1e-3
    optimizer: OptimizerType = OptimizerType.adam
    weight_decay: float = 0.0
    warmup_epochs: int = 0
    lr_schedule_epochs: Optional[int] = None
    lr_min_factor: float = 0.0
    # Epoch-based cadences. Set to 0 to disable periodic checkpointing or eval.
    checkpoint_every: int = 10
    eval_every: int = 10
    # Optional optimizer-step cap for smoke tests. None means train by epochs.
    max_steps: Optional[int] = None
    resume: Optional[str] = None
    run_dir: Optional[str] = None
    run_prefix: str = "${dataset.name}"
    log_every: int = 50
    log_moe_stats: bool = False
    grad_clip: float = 1.0
    ema_decay: float = 0
    num_workers: int = 0
    precision: Optional[str] = None
    compile_model: bool = False
    compile_mode: Optional[str] = None
    compile_backend: Optional[str] = None
    p_uncond: Optional[float] = None
    loss_mode: LossMode = LossMode.mse
    init_from: Optional[str] = None
    init_from_weights: InitFromWeights = InitFromWeights.raw


# Sampling / inference


def _default_euler_solver_config() -> dict[str, str]:
    return {"_target_": "ode_solvers.EulerSolver"}


@dataclass
class SampleLoggerConfig:
    num_steps: int = 100
    latent_shape: Optional[list[int]] = None
    n_samples: int = 64
    guidance_scale: float = 1.0
    solver: Any = field(default_factory=_default_euler_solver_config)
    # TODO should we also add optional class sampler?


# Unit configs


@dataclass
class NanoFlowConfig:
    """Config for the training Trainer."""

    _target_: str = "train.Trainer"
    model: ModelConfig = field(default_factory=ModelConfig)
    flow: FlowConfig = field(default_factory=FlowConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    distributed: Optional[str] = None


@dataclass
class DataLoaderConfig:
    _target_: str = "datasets.build_dataloader"
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    batch_size: int = 128
    num_workers: int = 0
    train: bool = True
    pin_memory: bool = True
    persistent_workers: bool = False
    prefetch_factor: int = 2


@dataclass
class InferenceUnitConfig:
    """Config for the inference FlowSampler."""

    _target_: str = "inference.FlowSampler"
    model: ModelConfig = field(default_factory=ModelConfig)
    checkpoint: Optional[str] = None
    num_steps: int = 100
    latent_shape: Optional[list[int]] = None
    device: str = "cpu"
    solver: Any = field(default_factory=_default_euler_solver_config)


@dataclass
class ClassSampler:
    num_classes: int = 10
    guidance_scale: float = 1.0
    probs: Optional[list[float]] = None
    class_names: Optional[list[str]] = None


# Top-level


@dataclass
class InferenceConfig:
    sampler: InferenceUnitConfig
    n_samples: int = 64
    save_path: Optional[str] = None
    class_sampler: Optional[ClassSampler] = None
    metrics: Optional[list] = None


@dataclass
class ImageNetEvalGenerationConfig:
    """Batched PNG sample generation settings for ImageNet eval."""

    num_samples: int = 10000
    batch_size: int = 16
    num_steps: int = 200
    guidance_scale: float = 2.0
    solver: Any = field(default_factory=_default_euler_solver_config)
    grid_path: Optional[str] = None
    grid_nrow: int = 8
    latent_shape: list[int] = field(default_factory=lambda: [4, 32, 32])
    num_classes: int = 1000
    image_size: int = 256
    resume: bool = True
    clean_output_dir: bool = False
    precision: str = "fp32"
    batched_cfg: bool = False
    log_progress: bool = False


@dataclass
class ImageNetEvalStatsConfig:
    """Clean-FID custom reference stats creation settings."""

    real_dir: Optional[str] = None
    custom_stats_name: str = "nanoflow_imagenet256_val_real_tf_legacy"
    mode: str = "legacy_tensorflow"
    model_name: str = "inception_v3"
    device: str = "cpu"
    batch_size: int = 64
    num_workers: int = 8
    force: bool = False
    metadata_path: Optional[str] = None


@dataclass
class ImageNetEvalFIDConfig:
    """Clean-FID metric settings for generated PNG directories."""

    sample_dir: Optional[str] = None
    num_samples: int = 10000
    custom_stats_name: Optional[str] = "nanoflow_imagenet256_val_real_tf_legacy"
    dataset_name: Optional[str] = None
    dataset_res: int = 256
    dataset_split: str = "val"
    mode: str = "legacy_tensorflow"
    model_name: str = "inception_v3"
    device: str = "cpu"
    batch_size: int = 64
    num_workers: int = 8
    output_path: Optional[str] = None


@dataclass
class ImageNetEvalConfig:
    """Top-level ImageNet eval settings for `eval_imagenet.py`."""

    checkpoint: Optional[str] = None
    output_dir: Optional[str] = None
    device: str = "cpu"
    seed: int = 0
    weights: str = "auto"
    generate: bool = True
    compute_fid: bool = False
    make_stats: bool = False
    generation: ImageNetEvalGenerationConfig = field(
        default_factory=ImageNetEvalGenerationConfig
    )
    stats: ImageNetEvalStatsConfig = field(default_factory=ImageNetEvalStatsConfig)
    fid: ImageNetEvalFIDConfig = field(default_factory=ImageNetEvalFIDConfig)


@dataclass
class Config:
    # Shared config groups, referenced by recipes via interpolation.
    trainer: Optional[NanoFlowConfig] = None
    train_loader: Optional[DataLoaderConfig] = None
    val_loader: Optional[DataLoaderConfig] = None
    inference: Optional[InferenceConfig] = None
    sample_logger: Optional[SampleLoggerConfig] = None
    vae: Optional[VAEConfig] = None
    vae_transform: Optional[VAECacheTransformConfig] = None
    device: str = "cpu"
    distributed: Optional[str] = None  # null | ddp | fsdp
    runs_dir: str = "runs"


# RL / Flow-GRPO


@dataclass
class SamplerConfig:
    T_rollout: int = 10
    sigma_a: float = 0.7
    t_min: float = 1e-3
    t_max: float = 0.999
    guidance_scale: float = 2.0


@dataclass
class RLTrainingConfig:
    epochs: int = 200
    batch_size: int = 8
    G: int = 8
    num_inner: int = 4
    lr: float = 1e-5
    grad_clip: float = 1.0
    clip_eps: float = 0.2
    kl_beta: float = 0.04
    advantage_scale: float = 1.0
    T_inference: int = 40
    sampler: SamplerConfig = field(default_factory=SamplerConfig)
    save_every: int = 10
    log_every: int = 1
    run_prefix: str = "fashion_grpo"
    ema_decay: float = 0.0
    latent_shape: list = field(default_factory=lambda: [1, 28, 28])
    num_classes: int = 10


@dataclass
class RewardConfig:
    _target_: str = MISSING


@dataclass
class TargetClassRewardConfig(RewardConfig):
    _target_: str = "rl.reward.TargetClassReward"
    classifier_checkpoint: str = MISSING
    device: str = "mps"


@dataclass
class JpegCompressibilityRewardConfig(RewardConfig):
    _target_: str = "rl.reward.JpegCompressibilityReward"
    quality: int = 75
    optimize: bool = False
    progressive: bool = False
    subsampling: Optional[int | str] = None


@dataclass
class RolloutClientConfig:
    _target_: str = MISSING


@dataclass
class InProcessRolloutClientConfig(RolloutClientConfig):
    _target_: str = "rl.rollout_client.InProcessRolloutClient"
    device: str = "mps"
    latent_shape: list = field(default_factory=lambda: [1, 28, 28])
    sampler: SamplerConfig = field(default_factory=SamplerConfig)


@dataclass
class GRPOConfig:
    rl_training: RLTrainingConfig = field(default_factory=RLTrainingConfig)
    reward: Any = MISSING
    rollout_client: Any = MISSING
    model: Any = MISSING
    seed_checkpoint: str = MISSING
    device: str = "mps"
    distributed: Optional[str] = None
    runs_dir: str = "runs"


def _register() -> None:
    cs = ConfigStore.instance()
    # Config not registered as top-level schema: dataset/model/flow/training.
    # live as top-level Hydra groups referenced via interpolation by the recipes.
    cs.store(name="trainer_schema", node=NanoFlowConfig)
    cs.store(name="sampler_schema", node=InferenceUnitConfig)
    cs.store(group="dataset", name="moons_schema", node=MoonsDatasetConfig)
    cs.store(group="dataset", name="fashion_schema", node=FashionDatasetConfig)
    cs.store(group="dataset", name="cifar10_schema", node=CifarDatasetConfig)
    cs.store(
        group="dataset",
        name="imagenet256_schema",
        node=ImageNet256DatasetConfig,
    )
    cs.store(
        group="dataset",
        name="imagenet256_latent_schema",
        node=ImageNetLatentDatasetConfig,
    )
    cs.store(
        group="dataset",
        name="imagenet256_latent_mmap_schema",
        node=ImageNetLatentMMapDatasetConfig,
    )
    cs.store(group="model", name="mlp_schema", node=MLPConfig)
    cs.store(group="model", name="unet_fashion_schema", node=UNetFashionConfig)
    cs.store(group="model", name="unet_cifar_schema", node=UNetCifarConfig)
    cs.store(group="model", name="classcond_mlp_schema", node=ClassCondMLPConfig)
    cs.store(
        group="model",
        name="classcond_unet_fashion_schema",
        node=ClassCondUNetFashionConfig,
    )
    cs.store(
        group="model",
        name="classcond_unet_cifar_schema",
        node=ClassCondUNetCifarConfig,
    )
    cs.store(
        group="model",
        name="classcond_unet_imagenet256_latent_schema",
        node=ClassCondUNetImageNet256LatentConfig,
    )
    cs.store(
        group="model",
        name="classcond_dit_imagenet256_latent_tiny_schema",
        node=ClassCondDiTImageNet256LatentConfig,
    )
    cs.store(
        group="model",
        name="classcond_dit_imagenet256_latent_b2_schema",
        node=ClassCondDiTImageNet256LatentConfig,
    )
    cs.store(
        group="model",
        name="classcond_dit_imagenet256_latent_m2_schema",
        node=ClassCondDiTImageNet256LatentConfig,
    )
    cs.store(
        group="model",
        name="classcond_deferred_dit_imagenet256_latent_tiny_schema",
        node=ClassCondDeferredMaskingDiTImageNet256LatentConfig,
    )
    cs.store(
        group="model",
        name="classcond_deferred_dit_imagenet256_latent_b2_schema",
        node=ClassCondDeferredMaskingDiTImageNet256LatentConfig,
    )
    cs.store(
        group="model",
        name="classcond_deferred_dit_imagenet256_latent_m2_schema",
        node=ClassCondDeferredMaskingDiTImageNet256LatentConfig,
    )
    cs.store(
        group="model",
        name="classcond_deferred_dit_imagenet256_latent_b2_moe_schema",
        node=ClassCondDeferredMaskingDiTImageNet256LatentConfig,
    )
    cs.store(
        group="model",
        name="classcond_deferred_dit_imagenet256_latent_m2_moe_schema",
        node=ClassCondDeferredMaskingDiTImageNet256LatentConfig,
    )
    cs.store(
        group="model",
        name="classcond_deferred_dit_imagenet256_latent_b2_moe_layerwise_schema",
        node=ClassCondDeferredMaskingDiTImageNet256LatentConfig,
    )
    cs.store(group="vae", name="vae_schema", node=VAEConfig)
    cs.store(
        group="vae_transform",
        name="imagenet256_resize_schema",
        node=VAECacheTransformConfig,
    )
    cs.store(group="flow", name="condot_schema", node=CondOTConfig)
    cs.store(group="training", name="default_schema", node=TrainingConfig)
    cs.store(group="eval", name="imagenet_schema", node=ImageNetEvalConfig)
    cs.store(group="rl_training", name="default_schema", node=RLTrainingConfig)
    cs.store(
        group="reward",
        name="fashion_classifier_schema",
        node=TargetClassRewardConfig,
    )
    cs.store(
        group="reward",
        name="jpeg_compressibility_schema",
        node=JpegCompressibilityRewardConfig,
    )
    cs.store(
        group="rollout_client",
        name="in_process_schema",
        node=InProcessRolloutClientConfig,
    )


_register()
