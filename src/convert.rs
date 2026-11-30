//! A reader over borrowed cell-major counts and a single owned gene-major copy.

use bixverse_sc_data::prelude::{BixverseNumeric, ScDataErrors};
use bixverse_sc_data::store::chunk::{
    CscGeneChunk, CsrCellChunk, DataLayerReturn, RawCounts, from_cell_chunks, from_gene_chunks,
    norm_value,
};
use bixverse_sc_data::store::reader::{SingleCellReading, StoreDims};
use bixverse_sparse::sparse::CompressedSparseData2;
use indexmap::IndexSet;
use num_traits::{FromPrimitive, ToPrimitive};
use rayon::prelude::*;

pub(crate) struct BorrowedSparseReader<'a, T, I> {
    matrix: &'a BorrowedCsr<'a, T, I>,
    cell_based: bool,
}

pub(crate) struct BorrowedCsr<'a, T, I> {
    values: &'a [T],
    indices: &'a [I],
    offsets: Vec<usize>,
    n_genes: usize,
    totals: Vec<usize>,
    norm_totals: Vec<f32>,
    gene_offsets: Vec<usize>,
    gene_cells: Vec<u32>,
    gene_counts: Vec<u32>,
    target: f32,
}

impl<'a, T: Copy + ToPrimitive, I: Copy + TryInto<usize>> BorrowedCsr<'a, T, I> {
    pub(crate) fn new(
        values: &'a [T],
        indices: &'a [I],
        offsets: impl IntoIterator<Item = Option<usize>>,
        shape: (usize, usize),
        target: f32,
    ) -> Result<Self, &'static str> {
        let (n_cells, n_genes) = shape;
        let offsets: Vec<usize> = offsets
            .into_iter()
            .collect::<Option<_>>()
            .ok_or("invalid CSR offset")?;
        if n_cells == 0
            || n_genes == 0
            || n_cells > u32::MAX as usize
            || n_genes > u32::MAX as usize
            || values.len() > u32::MAX as usize
            || offsets.len() != n_cells + 1
            || offsets.first() != Some(&0)
            || offsets.last() != Some(&values.len())
            || indices.len() != values.len()
            || !offsets.is_sorted()
        {
            return Err("inconsistent CSR shape or buffers");
        }
        let mut totals = Vec::with_capacity(n_cells);
        let mut norm_totals = Vec::with_capacity(n_cells);
        let mut gene_offsets = vec![0usize; n_genes + 1];
        for row in offsets.windows(2) {
            let mut total = 0usize;
            let mut norm_total = 0.0_f32;
            let mut previous = None;
            for i in row[0]..row[1] {
                let gene: usize = indices[i].try_into().map_err(|_| "invalid CSR index")?;
                if gene >= n_genes || previous.is_some_and(|prev| prev >= gene) {
                    return Err("CSR indices must be in bounds and strictly increasing");
                }
                previous = Some(gene);
                let count = values[i].to_f64().ok_or("invalid count")?;
                if !count.is_finite()
                    || count < 0.0
                    || count > u32::MAX as f64
                    || count.fract() != 0.0
                {
                    return Err("counts must be nonnegative integers that fit u32");
                }
                total = total
                    .checked_add(count as usize)
                    .ok_or("library size overflow")?;
                // Match the store’s sequential f32 accumulator for normalization.
                norm_total += count as f32;
                if count != 0.0 {
                    gene_offsets[gene + 1] += 1;
                }
            }
            totals.push(total);
            norm_totals.push(norm_total);
        }
        for gene in 0..n_genes {
            gene_offsets[gene + 1] += gene_offsets[gene];
        }
        let nnz = gene_offsets[n_genes];
        let mut gene_counts = vec![0; nnz];
        let mut gene_cells = vec![0; nnz];
        let mut next = gene_offsets[..n_genes].to_vec();
        for (cell, row) in offsets.windows(2).enumerate() {
            for i in row[0]..row[1] {
                let count = values[i].to_u32().expect("validated count");
                if count != 0 {
                    let gene = indices[i].try_into().ok().expect("validated index");
                    let slot = next[gene];
                    gene_counts[slot] = count;
                    gene_cells[slot] = cell as u32;
                    next[gene] += 1;
                }
            }
        }
        Ok(Self {
            values,
            indices,
            offsets,
            n_genes,
            totals,
            norm_totals,
            gene_offsets,
            gene_cells,
            gene_counts,
            target,
        })
    }

    pub(crate) fn reader(&self, cell_based: bool) -> BorrowedSparseReader<'_, T, I> {
        BorrowedSparseReader {
            matrix: self,
            cell_based,
        }
    }
}

impl<T: Copy + ToPrimitive, I: Copy + TryInto<usize>> BorrowedSparseReader<'_, T, I> {
    fn cell(&self, cell: usize, norm: bool) -> Result<CsrCellChunk, ScDataErrors> {
        let m = self.matrix;
        let &library_size = m
            .totals
            .get(cell)
            .ok_or(ScDataErrors::ChunkIndexNotFound(cell))?;
        let mut raw = Vec::new();
        let mut indices = Vec::new();
        for i in m.offsets[cell]..m.offsets[cell + 1] {
            let value = m.values[i].to_u32().expect("validated count");
            if value != 0 {
                raw.push(value);
                indices.push(m.indices[i].try_into().ok().expect("validated index") as u32);
            }
        }
        let data_norm = if norm {
            raw.iter()
                .map(|&v| norm_value(v as f32, m.norm_totals[cell], m.target))
                .collect()
        } else {
            Vec::new()
        };
        Ok(CsrCellChunk {
            data_raw: RawCounts::U32(raw),
            data_norm,
            library_size,
            indices,
            original_index: cell,
            to_keep: true,
        })
    }

    fn gene(&self, gene: usize, norm: bool) -> Result<CscGeneChunk, ScDataErrors> {
        let m = self.matrix;
        if gene >= m.n_genes {
            return Err(ScDataErrors::ChunkIndexNotFound(gene));
        }
        let range = m.gene_offsets[gene]..m.gene_offsets[gene + 1];
        let raw = &m.gene_counts[range.clone()];
        let cells = &m.gene_cells[range];
        let data_norm = if norm {
            raw.iter()
                .zip(cells)
                .map(|(&v, &cell)| norm_value(v as f32, m.norm_totals[cell as usize], m.target))
                .collect()
        } else {
            Vec::new()
        };
        Ok(CscGeneChunk {
            data_raw: RawCounts::from_u32_auto(raw),
            data_norm,
            nnz: raw.len(),
            indices: cells.to_vec(),
            original_index: gene,
            to_keep: true,
        })
    }
}

impl<T: Copy + ToPrimitive + Sync, I: Copy + TryInto<usize> + Sync> SingleCellReading
    for BorrowedSparseReader<'_, T, I>
{
    fn dims(&self) -> StoreDims {
        StoreDims {
            total_cells: self.matrix.totals.len(),
            total_genes: self.matrix.n_genes,
            cell_based: self.cell_based,
        }
    }

    fn is_cell_based(&self) -> bool {
        self.cell_based
    }

    fn target_size(&self) -> Option<f32> {
        Some(self.matrix.target)
    }

    fn read_cell_library_sizes(&self, indices: &[usize]) -> Result<Vec<usize>, ScDataErrors> {
        indices
            .iter()
            .map(|&i| {
                self.matrix
                    .totals
                    .get(i)
                    .copied()
                    .ok_or(ScDataErrors::ChunkIndexNotFound(i))
            })
            .collect()
    }

    fn read_cells_parallel(&self, indices: &[usize]) -> Result<Vec<CsrCellChunk>, ScDataErrors> {
        indices.par_iter().map(|&i| self.cell(i, true)).collect()
    }

    fn read_gene_parallel(&self, indices: &[usize]) -> Result<Vec<CscGeneChunk>, ScDataErrors> {
        indices.par_iter().map(|&i| self.gene(i, true)).collect()
    }

    fn read_gene_parallel_raw(&self, indices: &[usize]) -> Result<Vec<CscGeneChunk>, ScDataErrors> {
        indices.par_iter().map(|&i| self.gene(i, false)).collect()
    }

    fn read_cells_sparse<V: BixverseNumeric + FromPrimitive>(
        &self,
        indices: &[usize],
        layer: &DataLayerReturn,
    ) -> Result<CompressedSparseData2<V, f32>, ScDataErrors> {
        let chunks: Vec<_> = indices
            .par_iter()
            .map(|&i| self.cell(i, !matches!(layer, DataLayerReturn::Raw)))
            .collect::<Result<_, _>>()?;
        from_cell_chunks(&chunks, layer, self.matrix.n_genes)
    }

    fn read_genes_sparse<V: BixverseNumeric + FromPrimitive>(
        &self,
        indices: &[usize],
        keep: Option<&IndexSet<u32>>,
        layer: &DataLayerReturn,
    ) -> Result<CompressedSparseData2<V, f32>, ScDataErrors> {
        // Bixverse's chunk filter requires a populated norm vector.
        let chunks = indices
            .par_iter()
            .map(|&i| {
                let mut chunk =
                    self.gene(i, keep.is_some() || !matches!(layer, DataLayerReturn::Raw))?;
                if let Some(keep) = keep {
                    chunk.filter_selected_cells(keep);
                }
                Ok(chunk)
            })
            .collect::<Result<Vec<_>, ScDataErrors>>()?;
        from_gene_chunks(
            chunks,
            layer,
            keep.map_or(self.matrix.totals.len(), IndexSet::len),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bixverse_sc_data::store::in_memory::InMemorySparseReader;
    use bixverse_sparse::sparse::CompressedSparseFormat;

    #[test]
    fn borrowed_reads_match_in_memory() {
        let backing = BorrowedCsr::new(
            &[2.0_f64, 3., 4.],
            &[0_i64, 1, 0],
            [Some(0), Some(2), Some(3)],
            (2, 2),
            10_000.,
        )
        .unwrap();
        let csc = CompressedSparseData2 {
            data: vec![2, 4, 3],
            indices: vec![0, 1, 0],
            indptr: vec![0, 2, 3],
            cs_type: CompressedSparseFormat::Csc,
            data_2: Some(vec![
                norm_value(2., 5., 10_000.),
                norm_value(4., 4., 10_000.),
                norm_value(3., 5., 10_000.),
            ]),
            shape: (2, 2),
        };
        let cell_ref = InMemorySparseReader::new_cell_major(&csc, Some(10_000.)).unwrap();
        let gene_ref = InMemorySparseReader::new(&csc, Some(10_000.)).unwrap();
        let cells = backing.reader(true);
        let genes = backing.reader(false);
        assert_eq!(cells.read_cell_library_sizes(&[1, 0]).unwrap(), vec![4, 5]);
        let keep = IndexSet::from([1, 0]);
        for layer in [
            DataLayerReturn::Raw,
            DataLayerReturn::Norm,
            DataLayerReturn::BothLayers,
        ] {
            let got = cells.read_cells_sparse::<u32>(&[1, 0], &layer).unwrap();
            let want = cell_ref.read_cells_sparse::<u32>(&[1, 0], &layer).unwrap();
            assert_eq!(got.data, want.data);
            assert_eq!(got.data_2, want.data_2);
            assert_eq!(got.indices, want.indices);
            assert_eq!(got.indptr, want.indptr);

            let got = genes
                .read_genes_sparse::<u32>(&[1, 0], Some(&keep), &layer)
                .unwrap();
            let want = gene_ref
                .read_genes_sparse::<u32>(&[1, 0], Some(&keep), &layer)
                .unwrap();
            assert_eq!(got.data, want.data);
            assert_eq!(got.data_2, want.data_2);
            assert_eq!(got.indices, want.indices);
            assert_eq!(got.indptr, want.indptr);
        }
    }
}
