from .dataset import Dataset, load_builtin, preprocess, MAX_SAMPLES_DEFAULT
from .openml import OPENML_CATALOG, load_openml, load_all_openml


def load_dataset(name: str, max_samples: int = MAX_SAMPLES_DEFAULT) -> Dataset:
    """Unified loader: sklearn built-ins first, then the OpenML catalog."""
    from .dataset import _BUILTIN

    if name in _BUILTIN:
        return load_builtin(name, max_samples=max_samples)
    return load_openml(name, max_samples=max_samples)


__all__ = [
    "Dataset", "load_builtin", "preprocess", "load_dataset",
    "OPENML_CATALOG", "load_openml", "load_all_openml",
]
