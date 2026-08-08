from pathlib import PurePosixPath

import mlflow
import numpy as np


def log_matrix(
    matrix,
    artifact_file,
    step=None,
    cmap="viridis",
    title=None,
    num_rows=20,
    num_cols=20,
    random_state=None,
):
    """Log a matrix as a heatmap to the active MLflow run.

    Higher-dimensional arrays are converted to 2D by preserving the final
    dimension as columns and flattening all preceding dimensions into rows.

    Args:
        matrix:
            NumPy array, PyTorch tensor, or array-like object.
        artifact_file:
            MLflow artifact path, such as ``"weights/fc1.png"``.
        step:
            Optional training step appended to the artifact filename.
        cmap:
            Matplotlib colormap name.
        title:
            Optional plot title.
        num_rows:
            Maximum number of rows to sample without replacement. Set to
            ``None`` to display every row.
        num_cols:
            Maximum number of columns to sample without replacement. Set to
            ``None`` to display every column.
        random_state:
            Optional seed for reproducible row and column sampling.

    Raises:
        ValueError:
            If the matrix is empty or a sampling argument is invalid.
    """
    try:
        import torch

        if isinstance(matrix, torch.Tensor):
            matrix = matrix.detach().cpu().float().numpy()
    except ImportError:
        pass

    arr = np.asarray(matrix)

    if arr.ndim == 0:
        arr = arr.reshape(1, 1)
    elif arr.ndim == 1:
        arr = arr.reshape(1, -1)
    elif arr.ndim > 2:
        arr = arr.reshape(-1, arr.shape[-1])

    if arr.size == 0 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError("Cannot log an empty matrix.")

    for name, value in (("num_rows", num_rows), ("num_cols", num_cols)):
        if value is not None and (
            not isinstance(value, (int, np.integer))
            or isinstance(value, bool)
            or value <= 0
        ):
            raise ValueError(f"{name} must be a positive integer or None.")

    rng = np.random.default_rng(random_state)

    if num_rows is not None and arr.shape[0] > num_rows:
        row_indices = np.sort(
            rng.choice(arr.shape[0], size=num_rows, replace=False)
        )
        arr = arr[row_indices, :]

    if num_cols is not None and arr.shape[1] > num_cols:
        col_indices = np.sort(
            rng.choice(arr.shape[1], size=num_cols, replace=False)
        )
        arr = arr[:, col_indices]

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_width = min(18, max(4, arr.shape[1] / 5))
    figure_height = min(12, max(3, arr.shape[0] / 5))

    fig, ax = plt.subplots(
        figsize=(figure_width, figure_height),
        constrained_layout=True,
    )

    image = ax.imshow(
        arr,
        cmap=cmap,
        aspect="auto",
        interpolation="nearest",
    )

    ax.set_xlabel("Sampled column" if num_cols is not None else "Column")
    ax.set_ylabel("Sampled row" if num_rows is not None else "Row")

    if title is not None:
        ax.set_title(title)

    fig.colorbar(image, ax=ax)

    if step is not None:
        path = PurePosixPath(artifact_file)

        if path.suffix:
            filename = f"{path.stem}_step{step}{path.suffix}"
        else:
            filename = f"{path.name}_step{step}"

        artifact_file = str(path.with_name(filename))

    try:
        mlflow.log_figure(fig, artifact_file)
    finally:
        plt.close(fig)
