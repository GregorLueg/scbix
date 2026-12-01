# Type stub for the compiled `_scbix` extension. Mirrors src/lib.rs.

from scipy.sparse import csc_array, csc_matrix, csr_array, csr_matrix

__version__: str

def scdblfinder(
    counts: csr_matrix | csc_matrix | csr_array | csc_array,
    params: dict[str, object],
    return_features: bool,
    seed: int,
    verbose: int,
) -> dict[str, object]: ...
