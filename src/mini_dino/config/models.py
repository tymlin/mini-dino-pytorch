from pathlib import Path
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from mini_dino.config.types import Accelerator, DeviceSelection, Precision
from mini_dino.consts import RUNS_DIRPATH
from mini_dino.data.types import DatasetSplit
from mini_dino.loggers import logger
from mini_dino.visualization.types import ProjectionMethod


class BaseConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_default=True, allow_inf_nan=False)


class DataConfig(BaseConfig):
    train_split: DatasetSplit = Field(
        default=DatasetSplit.TRAIN,
        description="Source dataset split used for training.",
    )
    val_split: DatasetSplit = Field(
        default=DatasetSplit.VALIDATION,
        description=(
            "Source dataset split used for validation. Use 'test' for datasets without a dedicated validation split."
        ),
    )
    test_split: DatasetSplit | None = Field(
        default=DatasetSplit.TEST,
        description="Source dataset split used for testing. None means no separate test dataset is created.",
    )
    holdout_fraction: float = Field(
        default=0.0,
        ge=0.0,
        lt=1.0,
        description="Fraction of the source training set reserved as a holdout. Zero keeps the full training set.",
    )
    image_size: tuple[Annotated[int, Field(ge=1)], Annotated[int, Field(ge=1)]] | None = Field(
        default=None,
        description="Target image size as (height, width). None preserves the original image size.",
    )
    batch_size: int = Field(
        default=32,
        ge=1,
        description="Number of samples per batch for training, validation and testing.",
    )
    num_workers: int = Field(
        default=8,
        ge=0,
        description="Number of subprocesses used for data loading. Zero loads data in the main process.",
    )
    persistent_workers: bool = Field(
        default=True,
        description=(
            "Whether to keep data loading workers alive between epochs. Requires `num_workers` greater than zero."
        ),
    )
    pin_memory: bool = Field(
        default=True,
        description=(
            "Whether to copy loaded tensors into pinned host memory to support faster transfers to CUDA devices."
        ),
    )
    drop_last: bool = Field(
        default=True,
        description=(
            "Whether to drop the final training batch when it contains fewer samples than batch_size. "
            "Does not affect validation or testing."
        ),
    )
    shuffle: bool = Field(
        default=True,
        description="Whether to shuffle training samples each epoch. Does not affect validation or testing.",
    )

    @model_validator(mode="after")
    def validate_workers(self) -> Self:
        if self.persistent_workers and self.num_workers == 0:
            msg = f"Persistent workers require num_workers > 0; got {self.num_workers}."
            logger.error(msg)
            raise ValueError(msg)
        return self


class OptimizerConfig(BaseConfig):
    lr: float = Field(
        default=1e-3,
        gt=0,
        description="Learning rate used by the optimizer.",
    )
    weight_decay: float = Field(
        default=1e-2,
        ge=0,
        description="Weight decay coefficient used by the optimizer.",
    )
    weight_decay_end: Annotated[float, Field(ge=0)] | None = Field(
        default=None,
        description="Final cosine weight decay. None or the initial value keeps weight decay constant.",
    )
    exclude_bias_and_norm_from_weight_decay: bool = Field(
        default=False,
        description="Keep weight decay at zero for biases and all one-dimensional parameters, including LayerNorm.",
    )
    momentum: Annotated[float, Field(ge=0, lt=1)] | None = Field(
        default=None,
        description="SGD momentum. None uses the optimizer default of zero. Unused by Adam optimizers.",
    )

    @property
    def scheduled_weight_decay_end(self) -> float | None:
        if self.weight_decay_end == self.weight_decay:
            return None
        return self.weight_decay_end


class SchedulerConfig(BaseConfig):
    enabled: bool = Field(
        default=True,
        description="Enable learning rate scheduling. False keeps the optimizer learning rate constant.",
    )


class TrainerConfig(BaseConfig):
    max_epochs: int = Field(
        default=10,
        ge=1,
        description="Number of training epochs.",
    )
    accelerator: Accelerator = Field(
        default=Accelerator.AUTO,
        description="Execution accelerator. Auto lets Lightning select an available accelerator.",
    )
    devices: Annotated[int, Field(ge=-1)] | DeviceSelection | list[Annotated[int, Field(ge=0)]] = Field(
        default=1,
        description="Device count, list of device indices, -1 for all devices, or 'auto' for automatic selection.",
    )
    precision: Precision = Field(
        default=Precision.FLOAT32,
        description="Numerical precision used by Lightning. Defaults to full 32-bit precision.",
    )
    log_every_n_steps: int = Field(
        default=1,
        ge=1,
        description="Number of training steps between metric logging updates.",
    )
    accumulate_grad_batches: int = Field(
        default=1,
        ge=1,
        description="Number of training batches to accumulate before each optimizer step.",
    )
    limit_train_batches: Annotated[int, Field(ge=0)] | Annotated[float, Field(ge=0, le=1)] = Field(
        default=1.0,
        description="Training batches per epoch: an integer count or a float fraction between zero and one.",
    )
    limit_val_batches: Annotated[int, Field(ge=0)] | Annotated[float, Field(ge=0, le=1)] = Field(
        default=1.0,
        description="Validation batches per run: an integer count or a float fraction between zero and one.",
    )
    limit_test_batches: Annotated[int, Field(ge=0)] | Annotated[float, Field(ge=0, le=1)] = Field(
        default=1.0,
        description="Test batches per run: an integer count or a float fraction between zero and one.",
    )

    @model_validator(mode="after")
    def validate_devices(self) -> Self:
        if self.devices == 0:
            msg = f"`devices` must be positive, -1, 'auto', or a nonempty list of indices; got {self.devices}."
            logger.error(msg)
            raise ValueError(msg)
        if isinstance(self.devices, list) and not self.devices:
            msg = f"`devices` must contain at least one device index; got {self.devices}."
            logger.error(msg)
            raise ValueError(msg)
        return self


class LoggingConfig(BaseConfig):
    csv: bool = Field(
        default=True,
        description="Save metrics to CSV. Enables metric plots generated from that CSV after training.",
    )
    tensorboard: bool = Field(
        default=True,
        description="Save metrics to TensorBoard event files.",
    )


class KNNConfig(BaseConfig):
    k: int = Field(
        default=200,
        ge=1,
        description="Number of nearest neighbors used for weighted kNN evaluation.",
    )
    temperature: float = Field(
        default=0.1,
        gt=0,
        description="Temperature for kNN voting weights, independent of the SSL loss temperature.",
    )


class RepresentationPlotConfig(BaseConfig):
    projection_method: ProjectionMethod = Field(
        default=ProjectionMethod.UMAP,
        description="Algorithm used to project encoder representations to two dimensions.",
    )
    every_n_epochs: int = Field(
        default=1,
        ge=1,
        description="Number of completed epochs between representation plots.",
    )
    num_samples: Annotated[int, Field(ge=4)] | None = Field(
        default=None,
        description="Maximum number of fixed samples selected using the run seed. None uses the entire dataset.",
    )


class OnlineEvaluatorConfig(BaseConfig):
    optimizer: OptimizerConfig = Field(
        default_factory=lambda: OptimizerConfig(lr=1e-4, weight_decay=0.0),
        description="Optimizer hyperparameters for the online linear head.",
    )

    @model_validator(mode="after")
    def validate_optimizer(self) -> Self:
        if self.optimizer.scheduled_weight_decay_end is not None:
            msg = "Online evaluation does not support weight decay scheduling."
            logger.error(msg)
            raise ValueError(msg)

        if self.optimizer.exclude_bias_and_norm_from_weight_decay:
            msg = "Online evaluation does not support weight decay exclusions."
            logger.error(msg)
            raise ValueError(msg)

        return self


class TrainingConfig(BaseConfig):
    run_dirpath: Path = Field(
        default=RUNS_DIRPATH,
        description="Directory used to store run outputs.",
    )
    run_name_suffix: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "Optional name appended to the timestamp in the run directory name. None means only the timestamp is used."
        ),
    )
    seed: int = Field(
        default=42,
        ge=0,
        le=2**32 - 1,
        description="Random seed used by Python, NumPy, PyTorch and training data shuffling.",
    )
    data: DataConfig = Field(
        default_factory=DataConfig,
        description="Dataset selection, source splits and data loading settings.",
    )
    optimizer: OptimizerConfig = Field(
        default_factory=OptimizerConfig,
        description="Optimizer hyperparameters.",
    )
    scheduler: SchedulerConfig = Field(
        default_factory=SchedulerConfig,
        description="Learning rate scheduler settings.",
    )
    trainer: TrainerConfig = Field(
        default_factory=TrainerConfig,
        description="Training duration, device, visualization and metric settings.",
    )
    logging: LoggingConfig = Field(
        default_factory=LoggingConfig,
        description="Enable or disable CSV and TensorBoard metric logging.",
    )


class FineTuningConfig(TrainingConfig):
    checkpoint_path: Path = Field(
        description="DINO checkpoint from which to load the teacher encoder weights and buffers.",
    )
    freeze_backbone: bool = Field(
        default=True,
        description="Train only the linear head when True. False fine-tunes both the backbone and head.",
    )
    backbone_lr: Annotated[float, Field(gt=0)] | None = Field(
        default=None,
        description="Backbone learning rate. None uses optimizer.lr. Ignored when the backbone is frozen.",
    )


class SSLTrainingConfig(TrainingConfig):
    knn: KNNConfig | None = Field(
        default_factory=KNNConfig,
        description="Online kNN evaluation settings. None disables kNN evaluation.",
    )
    online_evaluator: OnlineEvaluatorConfig | None = Field(
        default_factory=OnlineEvaluatorConfig,
        description="Online linear evaluation settings. None disables online linear evaluation.",
    )
    representation_plot: RepresentationPlotConfig | None = Field(
        default_factory=RepresentationPlotConfig,
        description="Encoder representation visualization settings. None disables the plotting callback.",
    )

    @model_validator(mode="after")
    def validate_image_size(self) -> Self:
        if self.data.image_size is None:
            msg = "SSL training requires an explicit image_size for the random resized crop."
            logger.error(msg)
            raise ValueError(msg)
        return self
