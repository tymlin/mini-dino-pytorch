import matplotlib.pyplot as plt
from lightly.transforms.dino_transform import DINOTransform as DINOTransformLightly
from PIL import Image

from mini_dino.data import CIFAR10Dataset, DatasetSplit, DINOTransform
from mini_dino.utils.torch_utils import seed_everything

SEED: int = 42
SPLIT: DatasetSplit = DatasetSplit.TRAIN
SHOW_PLOT: bool = True
NUM_IMAGES: int = 10

if __name__ == "__main__":
    dataset = CIFAR10Dataset(split=SPLIT, seed=SEED)
    input_images = [Image.fromarray(dataset.get_raw_image(index)) for index in range(NUM_IMAGES)]

    dino_transform = DINOTransform(normalize=False)

    lightly_transform = DINOTransformLightly(
        global_crop_size=32,
        global_crop_scale=(0.7, 1.0),
        local_crop_size=16,
        local_crop_scale=(0.2, 0.5),
        n_local_views=8,
        normalize=None,
    )
    seed_everything(SEED)
    dino_views = [dino_transform(original) for original in input_images]

    seed_everything(SEED)
    lightly_views = [lightly_transform(original) for original in input_images]

    num_local_views = len(dino_transform.transforms) - 2
    titles = ["Original", "Global 1", "Global 2"] + [f"Local {i + 1}" for i in range(num_local_views)]
    for name, views in (("mini-dino", dino_views), ("Lightly", lightly_views)):
        fig, axes = plt.subplots(len(titles), NUM_IMAGES, figsize=(3 * NUM_IMAGES, 3 * len(titles)), squeeze=False)
        fig.suptitle(f"DINO transforms — {name}")
        for index, (original, sample_views) in enumerate(zip(input_images, views, strict=True)):
            target = dataset.get_raw_target(index)
            class_name = dataset.classes_int2str[target]
            images = [original] + [view.permute(1, 2, 0).numpy() for view in sample_views]
            for row, (image, title) in enumerate(zip(images, titles, strict=True)):
                ax = axes[row, index]
                ax.imshow(image)
                ax.set_title(f"{class_name}\n{title}")
                ax.axis("off")

        fig.tight_layout()
        if SHOW_PLOT:
            plt.show()
        plt.close(fig)
