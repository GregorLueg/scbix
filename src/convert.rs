//! Zero-copy views over NumPy buffers handed in from AnnData.
//!
//! - f32 C-ordered dense (`obsm["X_pca"]`) as a faer `MatRef`
//! - CSR parts (data, indices, indptr) as a borrowed sparse view, once the
//!   borrowed `SingleCellReading` lands in bixverse-rs (proposal Phase 4)
