from mini_dino.data import CIFAR10Dataset, DataModule, DatasetSplit
from mini_dino.loggers import logger
from mini_dino.utils.torch_utils import seed_everything

SEED: int = 42
HOLDOUT_FRACTION: float = 0.1

if __name__ == "__main__":
    seed_everything(SEED)
    train_ds = CIFAR10Dataset(split=DatasetSplit.TRAIN, holdout_fraction=HOLDOUT_FRACTION, seed=SEED)
    val_split = DatasetSplit.VALIDATION if HOLDOUT_FRACTION > 0 else DatasetSplit.TEST
    val_ds = CIFAR10Dataset(split=val_split, holdout_fraction=HOLDOUT_FRACTION, seed=SEED)
    test_ds = CIFAR10Dataset(split=DatasetSplit.TEST, holdout_fraction=HOLDOUT_FRACTION, seed=SEED)

    datamodule = DataModule(
        train_ds=train_ds,
        val_ds=val_ds,
        test_ds=test_ds,
        batch_size=32,
        num_workers=8,
        pin_memory=True,
        drop_last=True,
        shuffle=True,
        seed=SEED,
    )

    train_dataloader = datamodule.get_train_dataloader()

    loader_iter = iter(train_dataloader)
    images, targets = next(loader_iter)
    logger.info(f"Images shape: {images.shape}, targets shape: {targets.shape}")
