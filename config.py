from dataclasses import dataclass
from typing import Optional
from hydra.core.config_store import ConfigStore



@dataclass
class WandbConfig:
    """Wandb-specific configuration"""

    enabled: bool = True
    entity: str = "???"  # fill your wandb entity
    project: str = "local_adversarial_attack"

@dataclass
class DataConfig:
    """Data loading configuration"""

    batch_size: int = 1
    num_samples: int = 100
    cle_data_path: str = "resources/images/bigscale"
    tgt_data_path: str = "resources/images/target_images"
    output: str = "./img_output"


@dataclass
class OptimConfig:
    """Optimization parameters"""

    alpha: float = 1.0
    epsilon: int = 8
    steps: int = 300


@dataclass
class ModelConfig:
    """Model-specific parameters"""

    input_res: int = 336
    use_source_crop: bool = True
    use_target_crop: bool = True
    ensemble: bool = True
    device: str = "cuda:0"  # Can be "cpu", "cuda:0", "cuda:1", etc.
    backbone: list = (
        "L336",
        "B16",
        "B32",
        "Laion",
    )  # List of models to use: L336, B16, B32, Laion
    window_ratio: float = 0.75
    area_scale_range: Optional[tuple] = (0.5, 0.9)
    stride: int = 1
    interval: int = 1

@dataclass
class DiffusionConfig:
    """Diffusion parameters"""
    enabled: bool = True
    lambda_sc: float = 1.0          # sc_loss 权重
    interval: int = 1          # 每隔多少步算一次 sc_loss（1=每步都算，建议先用 5/10 试）
    prompt: str = "Make the woman in the room."
    version: str = "1-5-inpaint"
    dtype: str = "float16"
    seed: int = 42
    scale: float = 9.0
    ddim_steps: int = 8
    strength: float = 1.0
    ddim_eta: float = 0.0
    mask_dir: str = "our/mask"
    mask_suffix: str = "_mask.png"
    image_size: int = 512

@dataclass
class MainConfig:
    """Main configuration combining all sub-configs"""

    data: DataConfig = DataConfig()
    optim: OptimConfig = OptimConfig()
    model: ModelConfig = ModelConfig()
    wandb: WandbConfig = WandbConfig()
    attack: str = "fgsm"  
    diffusion: DiffusionConfig = DiffusionConfig()

# register config for different setting
@dataclass
class Ensemble3ModelsConfig(MainConfig):
    """Configuration for ensemble_3models.py"""

    data: DataConfig = DataConfig(batch_size=1)
    model: ModelConfig = ModelConfig(
        use_source_crop=True, use_target_crop=True, backbone=["B16", "B32", "Laion"]
    )

# Register configs with Hydra
cs = ConfigStore.instance()
cs.store(name="config", node=MainConfig)
cs.store(name="any_attack", node=Ensemble3ModelsConfig)
