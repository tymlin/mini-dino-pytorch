import matplotlib.pyplot as plt

from mini_dino.data import CIFAR10Dataset, DatasetSplit, DINOTransform
from mini_dino.loggers import logger
from mini_dino.utils.torch_utils import seed_everything

SEED: int = 42
SPLIT: DatasetSplit = DatasetSplit.TRAIN
SHOW_PLOT: bool = True
NUM_IMAGES: int = 10

if __name__ == "__main__":
    seed_everything(SEED)
    transform = DINOTransform(normalize=False)
    dataset = CIFAR10Dataset(split=SPLIT, transform=transform, seed=SEED)

    num_local_views = len(transform.transforms) - 2
    titles = ["Original", "Global 1", "Global 2"] + [f"Local {i + 1}" for i in range(num_local_views)]
    fig, axes = plt.subplots(len(titles), NUM_IMAGES, figsize=(3 * NUM_IMAGES, 3 * len(titles)), squeeze=False)
    for index in range(NUM_IMAGES):
        original, target = dataset.get_raw_sample(index)
        views, _ = dataset[index]
        view_shapes = [tuple(view.shape) for view in views]
        logger.info(f"Sample {index}: view shapes {view_shapes}; label: {target}")

        images = [original] + [view.permute(1, 2, 0).numpy() for view in views]
        for row, (image, title) in enumerate(zip(images, titles, strict=True)):
            axes[row, index].imshow(image)
            axes[row, index].set_title(f"{dataset.classes_int2str[target]}\n{title}")
            axes[row, index].axis("off")

    fig.tight_layout()
    if SHOW_PLOT:
        plt.show()
    plt.close(fig)
