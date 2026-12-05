from mini_dino.config import OptimizerConfig, SchedulerConfig
from mini_dino.data import CIFAR10Dataset, DataModule, DatasetSplit, DINOTransform
from mini_dino.loggers import logger
from mini_dino.models import DINOViT0_8M
from mini_dino.modules import DINOLightningModule

SEED: int = 42
SPLIT: DatasetSplit = DatasetSplit.TRAIN
SHOW_PLOT: bool = True
NUM_IMAGES: int = 10

if __name__ == "__main__":
    model = DINOViT0_8M()
    module = DINOLightningModule(
        model,
        OptimizerConfig(),
        SchedulerConfig(),
    )
    transform = DINOTransform(normalize=False)
    dataset = CIFAR10Dataset(split=SPLIT, transform=transform, seed=SEED)

    datamodule = DataModule(
        train_ds=dataset,
        val_ds=None,
        test_ds=None,
        batch_size=32,
        num_workers=8,
        pin_memory=True,
        drop_last=True,
        shuffle=True,
        seed=SEED,
    )

    train_dataloader = datamodule.get_train_dataloader()

    loader_iter = iter(train_dataloader)
    batch = next(loader_iter)
    views, targets = batch
    logger.info(f"Number of views: {len(views)}, targets shape: {targets.shape}")

    output = module.training_step(batch, batch_idx=0)
