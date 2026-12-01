---
name: python-style
description: Python coding rules for the scbix package. Use whenever writing, editing or reviewing .py files in this repo, including tests and vignettes. Covers the astral toolchain (uv, ruff, ty), type annotations and beartype, functions over classes, parameter dataclasses, AnnData conventions, imports and docstrings. Apply even when style is not mentioned.
---

# Python style (scbix)

The Python layer is a validated wrapper: resolve AnnData inputs, build params,
call `scbix._scbix`, write results back. Heavy work belongs in Rust upstream.

## Hard rules

- Toolchain: `uv` for env and deps, `ruff` for lint and format, `ty` for type
  checks. No `pip`, `poetry`, `black`, `isort` or `mypy`.
- Type annotations on every function, private ones included. PEP 604 unions
  (`str | None`), built-in generics (`list[str]`). No `Optional`, `Union`,
  `List`, `Dict`.
- `@beartype` on public entry points and params dataclasses. It replaces
  hand-written `isinstance` checks.
- Keyword-only arguments (`*`) for everything after `adata`.
- British English in docstrings and comments.

## Imports

- At the top of the module: stdlib, third-party, first-party, as `ruff`
  sorts them.
- No imports inside functions. `numpy`, `scipy`, `pandas` and `anndata` are
  required dependencies of an AnnData package: declare them in `pyproject.toml`
  and import them normally.
- The exception is an optional sibling wheel (`manifolds-rs`), which goes
  through `scbix/tl/_external.py`.
- `if TYPE_CHECKING:` imports are fine for names used only in annotations.

## Functions over classes

Write functions. A class earns its place only if it carries state several
methods need, or it is a structured record. A class with one method, an
`__init__` that only assigns, or more than one `@staticmethod` should be a
function or a module. No `*Manager`, `*Handler`, `*Helper`, `*Factory`.

## Parameters

- Algorithm parameters live in a frozen dataclass that mirrors the bixverse
  one: `@beartype` then `@dataclass(frozen=True, kw_only=True, slots=True)`.
  Field names and defaults match bixverse; a test checks parity against
  `bixverse.params`.
- Type checks come from beartype and `Literal[...]`. `__post_init__` only does
  range checks.
- The entry point takes `xxx_params: XxxParams | None = None` and resolves
  `None` to the defaults. One way to set a parameter, not two.
- The dict handed to Rust is `dataclasses.asdict(params)`, plus any derived
  values. That same dict is what gets stored in `uns`.

## AnnData conventions

- Entry points live in `scbix/tl/` and look like scanpy tools:
  `fn(adata, *, ..., key_added=..., copy=False, seed=42, verbose=...)`.
- Results go into `obs[key_added]`, `obs[f"{key_added}_<suffix>"]`,
  `obsm[...]`, and run metadata plus params into `uns[key_added]`.
- `copy=True` returns the modified copy, otherwise mutate and return `None`.
- Validate inputs once, in Python, before calling Rust (shared checks in
  `scbix/_validate.py`). Don't re-check what Rust returns.

### Accessors

Parameters that point into AnnData (`layer=`, `use_rep=`, later `obsp`
graphs) accept both the scanpy string and the anndata >= 0.13 accessor
(`from anndata.acc import A`): `layer="counts"` or `layer=A.layers["counts"]`,
`use_rep="X_pca"` or `use_rep=A.obsm["X_pca"]`.

- One parameter, two spellings. No second parameter for the accessor form.
- Feature-detect with `try: from anndata.acc import LayerAcc, MultiAcc`, not a
  version check. Python < 3.12 and anndata < 0.13 stay on strings.
- Type the parameter with the aliases from `scbix/_validate.py` (`LayerRef`,
  `RepRef`), which include the accessor types only when they import. Beartype
  then checks both forms.
- Normalise to the plain key (`acc.k`, `None` for `A.X`) at the top of the
  entry point. Everything downstream, including what goes into `uns`, works on
  the key.
- No warning for strings yet: scanpy still uses them. When scanpy deprecates
  strings, warn with `FutureWarning` (not `DeprecationWarning`, which is hidden
  by default), and only for strings the user passed, never for a default.

## Control flow and errors

- `match`/`case` for dispatch over three or more string tags, with a
  `case _:` arm that raises.
- Raise `ValueError` for bad values and `TypeError` for wrong types, with a
  message naming the argument. Catch narrow exception types; never swallow
  one silently.
- No `print()` in library code. Use `warnings.warn` for user-facing warnings.

## Docstrings

Google style. Every public function gets `Args`, `Returns` and `Raises` where
they apply; private helpers get a one-line summary minimum.

```python
def scdblfinder(
    adata: AnnData, *, key_added: str = "scDblFinder", copy: bool = False
) -> AnnData | None:
    """Call doublets on raw counts with scDblFinder.

    Args:
        adata: In-memory AnnData with raw integer counts.
        key_added: Prefix for the `obs` columns and the `uns` entry.
        copy: Return a modified copy instead of mutating `adata`.

    Returns:
        The modified copy when `copy=True`, otherwise `None`.

    Raises:
        ValueError: If the selected matrix does not hold integer counts.
    """
```

## Sectioning

Module-level globals under `#` boxes, as in `scbix/tl/_external.py`:

```python
###########
# Globals #
###########
```

## Tests

pytest in `tests/`, one file per module. Mark tests that need the compiled
extension with `@pytest.mark.native`. Parity tests against the bixverse wheel
use `pytest.importorskip("bixverse")`. Test behaviour, not implementation
details (no monkeypatching `np.array` to check how Rust allocates).

## Things to refuse to write

- Imports inside functions (except the `_external` lazy path)
- The same parameter settable both through a dataclass and a keyword
- Hand-rolled type-check tables where beartype does the job
- Validation of the Rust engine's own output
- Functions without type annotations, `Optional`/`Union`, untyped `**kwargs`
- One-method classes, `*Manager`/`*Helper`/`*Factory` classes
- `print()` in library code, bare `except:`
- American spellings
