import lightning as L
from torch.utils.data import default_collate

from mini_dino.callbacks import (
    FinalMetricsCallback,
    KNNOnlineEvaluator,
    MetricsPlotCallback,
    ModuleSummaryCallback,
    RepresentationPlotCallback,
    RichModelSummaryCallback,
    RichProgressBarCallback,
    SSLOnlineEvaluator,
)
from mini_dino.config import (
    DataConfig,
    OptimizerConfig,
    SSLTrainingConfig,
    TrainerConfig,
)
from mini_dino.consts import NOW, RUNS_DIRPATH
from mini_dino.data import (
    CIFAR10Dataset,
    DataModule,
    DatasetSplit,
    DINOTransform,
    EvalTransform,
)
from mini_dino.loggers import configure_logger, logger
from mini_dino.models import DINOViT0_8M, DINOViT2_8M
from mini_dino.modules import DINOLightningModule
from mini_dino.utils.files import save_json
from mini_dino.utils.torch_utils import seed_everything

EPOCHS = 500
BATCH_SIZE = 128
HOLDOUT_FRACTION = 0.1
MODEL_CLS = DINOViT0_8M

if __name__ == "__main__":
    model_cls_name = MODEL_CLS.__name__.lower().replace("_", "-")
    config = SSLTrainingConfig(
        run_dirpath=RUNS_DIRPATH / "ssl",
        run_name_suffix=f"{model_cls_name}_hfrac-{HOLDOUT_FRACTION}_e-{EPOCHS}",
        data=DataConfig(
            image_size=(32, 32),
            batch_size=BATCH_SIZE,
            holdout_fraction=HOLDOUT_FRACTION,
            val_split=DatasetSplit.TEST,  # reserve the training holdout for fine-tuning, use test for validation
            test_split=None,
        ),
        optimizer=OptimizerConfig(weight_decay_end=0.1, exclude_bias_and_norm_from_weight_decay=True),
        trainer=TrainerConfig(max_epochs=EPOCHS),
    )
    run_name_suffix = f"_{config.run_name_suffix}" if config.run_name_suffix else ""
    run_dirpath = config.run_dirpath / f"{NOW}{run_name_suffix}"
    configure_logger(run_dirpath=run_dirpath)
    logger.info(f"Logging into directory '{run_dirpath}'")

    config.run_dirpath = run_dirpath
    save_json(run_dirpath / "config.json", config.model_dump(mode="json"))
    logger.info(f"Training configuration:\n{config.model_dump_json(indent=4)}")

    seed_everything(config.seed)

    train_transforms = DINOTransform(image_size=config.data.image_size)
    val_transforms = DINOTransform(image_size=config.data.image_size)

    train_ds = CIFAR10Dataset(
        split=config.data.train_split,
        transform=train_transforms,
        seed=config.seed,
        holdout_fraction=config.data.holdout_fraction,
    )
    val_ds = CIFAR10Dataset(
        split=config.data.val_split,
        transform=val_transforms,
        seed=config.seed,
        holdout_fraction=config.data.holdout_fraction,
    )
    test_ds = (
        CIFAR10Dataset(
            split=config.data.test_split,
            transform=val_transforms,
            seed=config.seed,
            holdout_fraction=config.data.holdout_fraction,
        )
        if config.data.test_split is not None
        else None
    )
    holdout_size = len(train_ds.dataset) - len(train_ds)
    logger.info(f"Reserved {holdout_size} training images for later fine-tuning")
    train_collate_fn = default_collate

    datamodule = DataModule(
        train_ds=train_ds,
        val_ds=val_ds,
        test_ds=test_ds,
        batch_size=config.data.batch_size,
        num_workers=config.data.num_workers,
        persistent_workers=config.data.persistent_workers,
        pin_memory=config.data.pin_memory,
        drop_last=config.data.drop_last,
        shuffle=config.data.shuffle,
        seed=config.seed,
        collate_fn_train=train_collate_fn,
    )

    loggers = []
    if config.logging.tensorboard:
        loggers.append(
            L.pytorch.loggers.TensorBoardLogger(
                save_dir=run_dirpath,
                name="tensorboard",
                version="",
                default_hp_metric=False,
            )
        )
    if config.logging.csv:
        loggers.append(L.pytorch.loggers.CSVLogger(save_dir=run_dirpath, name="csv", version=""))

    callbacks = []
    if config.knn is not None or config.online_evaluator is not None or config.representation_plot is not None:
        eval_transform = EvalTransform(image_size=config.data.image_size)
        eval_ds = CIFAR10Dataset(
            split=config.data.val_split,
            transform=eval_transform,
            seed=config.seed,
            holdout_fraction=config.data.holdout_fraction,
        )
        knn_bank_ds = None
        if config.knn is not None:
            knn_bank_ds = CIFAR10Dataset(
                split=config.data.train_split,
                transform=eval_transform,
                seed=config.seed,
                holdout_fraction=config.data.holdout_fraction,
            )

        eval_datamodule = DataModule(
            train_ds=knn_bank_ds,
            val_ds=eval_ds,
            test_ds=None,
            batch_size=config.data.batch_size,
            num_workers=config.data.num_workers,
            persistent_workers=config.data.persistent_workers,
            pin_memory=config.data.pin_memory,
            drop_last=False,
            shuffle=False,
            seed=config.seed,
        )

        if config.knn is not None:
            callbacks.append(
                KNNOnlineEvaluator(
                    bank_dataloader=eval_datamodule.get_train_dataloader(),
                    query_dataloader=eval_datamodule.get_val_dataloader(),
                    num_classes=knn_bank_ds.num_classes,
                    k=config.knn.k,
                    temperature=config.knn.temperature,
                )
            )

        if config.online_evaluator is not None:
            callbacks.append(
                SSLOnlineEvaluator(
                    val_dataloader=eval_datamodule.get_val_dataloader(),
                    num_classes=eval_ds.num_classes,
                    lr=config.online_evaluator.optimizer.lr,
                    weight_decay=config.online_evaluator.optimizer.weight_decay,
                )
            )
        if config.representation_plot is not None:
            callbacks.append(
                RepresentationPlotCallback(
                    val_dataloader=eval_datamodule.get_val_dataloader(),
                    class_names=eval_ds.classes_int2str,
                    projection_method=config.representation_plot.projection_method,
                    every_n_epochs=config.representation_plot.every_n_epochs,
                    num_samples=config.representation_plot.num_samples,
                    seed=config.seed,
                )
            )
    if loggers:
        callbacks.append(L.pytorch.callbacks.LearningRateMonitor("epoch"))
    callbacks.extend(
        [
            ModuleSummaryCallback(),
            RichModelSummaryCallback(max_depth=2),
            RichProgressBarCallback(),
        ]
    )
    if config.logging.csv:
        callbacks.append(MetricsPlotCallback())
    best_checkpoint = L.pytorch.callbacks.ModelCheckpoint(
        dirpath=run_dirpath / "checkpoints",
        filename="best-{epoch}-{step}",
        monitor="val_knn_acc" if config.knn is not None else "val_loss",
        mode="max" if config.knn is not None else "min",
        save_top_k=1,
        enable_version_counter=False,
    )
    callbacks.extend(
        [
            FinalMetricsCallback(),
            best_checkpoint,
            L.pytorch.callbacks.ModelCheckpoint(
                dirpath=run_dirpath / "checkpoints",
                filename="last",
                monitor=None,
                save_top_k=1,
                every_n_epochs=1,
                save_on_train_epoch_end=True,
                enable_version_counter=False,
            ),
        ]
    )

    model = MODEL_CLS()
    module = DINOLightningModule(
        model=model,
        optimizer_config=config.optimizer,
        scheduler_config=config.scheduler,
    )

    trainer = L.Trainer(
        default_root_dir=run_dirpath,
        callbacks=callbacks,
        logger=loggers or False,
        **config.trainer.model_dump(),
    )
    logger.info(f"Using device: `{trainer.strategy.root_device}`")

    logger.info(f"Starting training for module `{module.name}` with model `{module.model.name}`")
    trainer.fit(
        module,
        train_dataloaders=datamodule.get_train_dataloader(),
        val_dataloaders=datamodule.get_val_dataloader(),
    )

    test_dataloader = datamodule.get_test_dataloader()
    if test_dataloader is not None and best_checkpoint.best_model_path:
        logger.info(f"Starting evaluation for module `{module.name}` with model `{module.model.name}`")
        trainer.test(
            model=module,
            dataloaders=test_dataloader,
            ckpt_path=best_checkpoint.best_model_path,
        )
