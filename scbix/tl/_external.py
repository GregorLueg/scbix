"""Lazy re-exports from the sibling wheels.

The function handed back is the sibling's own object, so its signature and
docstring are the ones maintained there. A missing wheel raises an ImportError
naming the extra.
"""

from collections.abc import Callable
from importlib import import_module

from beartype import beartype

###########
# Globals #
###########

# name -> (module, extra)
EXTERNAL: dict[str, tuple[str, str]] = {
    "tsne": ("manifolds_rs", "manifolds"),
    "umap": ("manifolds_rs", "manifolds"),
}


#############
# Functions #
#############


@beartype
def lazy(name: str) -> Callable[..., object]:
    """Import `name` from the wheel that owns it.

    Args:
        name: A key of `EXTERNAL`.

    Returns:
        The sibling wheel's function.

    Raises:
        ImportError: If the wheel or its `anndata` extra is not installed.
    """
    module, extra = EXTERNAL[name]
    try:
        return getattr(import_module(module), name)
    except ImportError as e:
        raise ImportError(
            f"scbix.tl.{name} needs {module}: uv add 'scbix[{extra}]'"
        ) from e
