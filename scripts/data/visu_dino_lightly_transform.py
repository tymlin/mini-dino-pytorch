import matplotlib.pyplot as plt
from lightly.transforms.dino_transform import DINOTransform
from lightly.utils.debug import plot_augmented_images
from PIL import Image

from mini_dino.data import CIFAR10Dataset, DatasetSplit
from mini_dino.loggers import logger
from mini_dino.utils.torch_utils import seed_everything

SEED: int = 42
SPLIT: DatasetSplit = DatasetSplit.TRAIN
SHOW_PLOT: bool = True
NUM_IMAGES: int = 10

if __name__ == "__main__":
    seed_everything(SEED)
    transform = DINOTransform(
        global_crop_size=32,
        global_crop_scale=(0.7, 1.0),
        local_crop_size=16,
        local_crop_scale=(0.2, 0.5),
        n_local_views=8,
        normalize=None,
    )
    dataset = CIFAR10Dataset(split=SPLIT, transform=transform, seed=SEED)

    input_images = [Image.fromarray(dataset.get_raw_image(index)) for index in range(NUM_IMAGES)]
    views = [[view_transform(image) for image in input_images] for view_transform in transform.transforms]

    num_local_views = len(transform.transforms) - 2
    titles = ["Original", "Global 1", "Global 2"] + [f"Local {i + 1}" for i in range(num_local_views)]
    fig, axes = plt.subplots(len(titles), NUM_IMAGES, figsize=(3 * NUM_IMAGES, 3 * len(titles)), squeeze=False)
    for index, original in enumerate(input_images):
        target = dataset.get_raw_target(index)
        sample_views = [view[index] for view in views]
        view_shapes = [tuple(view.shape) for view in sample_views]
        logger.info(f"Sample {index}: view shapes {view_shapes}; label: {target}")

        images = [original] + [view.permute(1, 2, 0).numpy() for view in sample_views]
        for row, (image, title) in enumerate(zip(images, titles, strict=True)):
            axes[row, index].imshow(image)
            axes[row, index].set_title(f"{dataset.classes_int2str[target]}\n{title}")
            axes[row, index].axis("off")

    fig.tight_layout()
    if SHOW_PLOT:
        plt.show()
    plt.close(fig)

    seed_everything(SEED)
    lightly_fig = plot_augmented_images(input_images, transform)
    if SHOW_PLOT:
        plt.show()
    plt.close(lightly_fig)
