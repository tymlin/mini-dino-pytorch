from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import umap
from sklearn.manifold import TSNE

from mini_dino.loggers import logger
from mini_dino.utils.files import create_directory
from mini_dino.visualization.types import ProjectionMethod


def project_latents(
    latents: np.ndarray,
    random_state: int = 42,
    method: ProjectionMethod = ProjectionMethod.UMAP,
) -> np.ndarray:
    """Project representations to two dimensions using UMAP or t-SNE.

    :param latents: Representations of shape (N, D) or (N, C, H, W).
    :param random_state: Seed used by the projection algorithm.
    :param method: Projection algorithm.
    :return: Coordinates of shape (N, 2).
    """
    if latents.ndim > 2:
        latents = latents.reshape(latents.shape[0], -1)

    if latents.ndim != 2 or latents.shape[1] < 2:
        msg = "Expected latents with shape (N, D), where D >= 2."
        logger.error(msg)
        raise ValueError(msg)

    if latents.shape[1] == 2:
        return latents

    if len(latents) < 4:
        msg = "Latent projection requires at least four samples."
        logger.error(msg)
        raise ValueError(msg)

    if method == ProjectionMethod.UMAP:
        reducer = umap.UMAP(
            n_components=2,
            n_neighbors=min(15, len(latents) - 1),
            min_dist=0.1,
            random_state=random_state,
            n_jobs=1,
            compatibility_layout=True,
        )
    elif method == ProjectionMethod.TSNE:
        reducer = TSNE(
            n_components=2,
            perplexity=min(30.0, len(latents) - 1),
            init="pca",
            learning_rate="auto",
            random_state=random_state,
        )
    else:
        msg = f"Unsupported latent projection method: {method}."
        logger.error(msg)
        raise ValueError(msg)

    reduced = reducer.fit_transform(latents)
    return reduced


def plot_latents(
    latents: np.ndarray,
    labels: np.ndarray,
    class_names: dict[int, str],
    title: str = "Encoder representations",
    save_filepath: str | Path | None = None,
    show_plot: bool = False,
    projection_method: ProjectionMethod = ProjectionMethod.UMAP,
    random_state: int = 42,
) -> plt.Figure:
    """Plot a two-dimensional projection with a fixed color for each class.

    Labels are used only to color the points and are not passed to the projection algorithm.

    :param latents: Representations of shape (N, D) or (N, C, H, W).
    :param labels: Class labels of shape (N,).
    :param class_names: Mapping from class indices to names.
    :param title: Figure title.
    :param save_filepath: Output image path. None disables saving.
    :param show_plot: Whether to display the figure.
    :param projection_method: Projection algorithm.
    :param random_state: Seed used by the projection algorithm.
    :return: Figure containing the projection.
    """
    points = project_latents(latents, random_state=random_state, method=projection_method)

    if points.ndim != 2 or points.shape[1] != 2 or len(points) != len(labels):
        msg = "Expected points with shape (N, 2) and matching labels."
        logger.error(msg)
        raise ValueError(msg)

    fig, ax = plt.subplots(figsize=(10, 8), layout="constrained")

    num_classes = len(class_names)
    if num_classes <= 20:
        cmap_name = "tab10" if num_classes <= 10 else "tab20"
        cmap = plt.get_cmap(cmap_name, num_classes)
    else:
        cmap = plt.get_cmap(lut=num_classes)

    for color_index, (label, class_name) in enumerate(class_names.items()):
        mask = labels == label
        if not mask.any():
            continue

        ax.scatter(
            points[mask, 0],
            points[mask, 1],
            color=cmap(color_index),
            label=class_name,
            s=10,
            alpha=0.8,
        )

    ax.set_title(title)
    ax.set_xlabel("Dimension 1")
    ax.set_ylabel("Dimension 2")
    ax.legend(title="Class")

    if save_filepath is not None:
        save_filepath = Path(save_filepath)
        create_directory(save_filepath.parent, parents=True, exist_ok=True)
        fig.savefig(save_filepath, dpi=200, bbox_inches="tight")
        logger.debug(f"Saved figure to '{save_filepath}'")

    if show_plot:
        plt.show()

    plt.close(fig)
    return fig
