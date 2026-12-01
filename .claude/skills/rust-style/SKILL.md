---
name: rust-style
description: Rust coding rules for scbix's PyO3 extension in src/. Use whenever writing, editing or reviewing .rs files in this repo. Covers the binding pattern (borrowing NumPy buffers, params via pythonize, releasing the GIL), error mapping, documentation format and tests. Apply even when style is not mentioned.
---

# Rust style (scbix bindings)

`src/` is a binding layer. The algorithms live in bixverse-rs and manifolds-rs.
A binding takes Python objects, borrows or converts them, calls upstream with
the GIL released, and hands the result back. Anything beyond that is suspect.

## Hard rules

- British English in docs and comments: `normalise`, `centred`, `behaviour`.
- Every function, struct, enum and trait, public or private, has a doc comment
  in the format below. Struct fields get `///` comments too.
- No `unwrap()` outside tests. `expect("why this cannot fail")` is fine for
  invariants that hold by construction.
- No magic numbers in function bodies. Named `const` at the top of the module,
  with a doc comment saying why the value exists.
- No `Box<dyn Error>`, no `anyhow`.

## Bindings

- **Borrow, don't copy.** Take `PyReadonlyArray1<T>` / `PyReadonlyArray2<T>`
  and pass `as_slice()?` straight upstream. Don't snapshot buffers before
  `py.detach`: the extension is built for abi3 (no free-threaded build), and
  the docstring can say "don't mutate the input during the call". If Python
  needs a specific dtype or layout, convert it on the Python side
  (`np.ascontiguousarray(x, dtype=np.float32)`), so the copy only happens when
  it has to.
- **One dtype per argument.** Let Python cast to the dtype the upstream API
  wants. A macro that monomorphises over six dtypes is a sign the cast belongs
  in Python.
- **Params via serde.** Upstream params structs derive `Deserialize`. Convert
  the Python dict with `pythonize::depythonize`. No JSON round trip, no
  hand-written field-by-field copying, no rebuilding the effective params dict
  with `set_item` (Python already has the dataclass).
- **Release the GIL** around the upstream call with `py.detach(|| ...)`.
  Nothing that touches Python objects goes inside the closure.
- **Trust upstream.** Don't re-validate what bixverse already validates
  (`InMemoryCounts::new` checks the sparse buffers, for example), and don't
  check its output. If upstream misses a check or panics on valid input, open
  an issue or PR on bixverse-rs.
- **Panics.** PyO3 already turns a panic into `PanicException`. No
  `catch_unwind` wrappers.
- **Don't reimplement upstream logic** (convergence rules, defaults like
  `n_centroids`). If the result lacks something, add it upstream.

## Errors

Upstream errors become Python exceptions at the boundary, mapped in
`src/error.rs`: bad input is `ValueError`, wrong type is `TypeError`. Add a
crate-level `thiserror` enum only if scbix grows errors of its own; variants
then carry named, documented fields.

## Documentation

```rust
/// One-line summary.
///
/// Longer description only if the behaviour is non-obvious.
///
/// ### Params
///
/// * `counts` - Description, including expected layout
/// * `seed` - Description
///
/// ### Returns
///
/// What comes back and its layout.
```

Each file opens with a short `//!` module doc: what is inside and any
non-obvious design choice. Keep it short.

Doc comments say why, not where it was measured. No dataset names, timings,
machines or dates in code. Those belong in the PR.

## Sectioning

```rust
/////////////
// Helpers //
/////////////

///////////
// Tests //
///////////
```

## Tests

Inline `#[cfg(test)] mod tests` at the bottom of the module. Use
`approx::assert_relative_eq!` for floats. Name tests after the scenario:
`test_compaction_drops_empty_groups`. Parity with the bixverse Python wheel
belongs in the pytest suite, not here.

## Things to refuse to write

- Defensive copies of NumPy buffers
- `serde_json` round trips for params
- Re-validation of upstream inputs or outputs
- `catch_unwind` around upstream calls
- Algorithm code in `src/`: it goes upstream
- Undocumented items, magic numbers, American spellings
