//! Immutable boundary RAM. The scout owns the live frontier, and the writer
//! applies only the stores in disjoint, already chosen prefixes.

use std::sync::Arc;

use binary_jolt_arith::{Bytecode, Variant, WORD_BYTES};
use binary_jolt_pcs::par_concat_into;
use binary_jolt_tracer::segment::RamVersion;
use rayon::iter::IndexedParallelIterator;
use rayon::prelude::{IntoParallelIterator, ParallelIterator, ParallelSliceMut};

use super::{ChunkingError, CutChunk};

const PAGE: usize = 4096;
type Page = Arc<Vec<u64>>;

#[derive(Clone)]
pub(super) struct Image {
    genesis: RamVersion,
    pages: Arc<Vec<Option<Page>>>,
    end: usize,
}

impl Image {
    pub(super) fn new(genesis: RamVersion) -> Result<Self, ChunkingError> {
        let end =
            usize::try_from(genesis.nonzero_extent()).map_err(|_| ChunkingError::Dimension)?;
        Ok(Self {
            genesis,
            pages: Arc::default(),
            end,
        })
    }

    pub(super) fn nonzero_extent(&self) -> usize {
        self.end
    }

    pub(super) fn words_from(&self, index: usize) -> &[u64] {
        match self.pages.get(index / PAGE).and_then(Option::as_ref) {
            Some(page) => &page[index % PAGE..],
            None => self.genesis.words_from(index),
        }
    }

    #[cfg(test)]
    pub(super) fn copy_into_zeroed_and_sparse(
        &self,
        target: &mut [u64],
    ) -> Result<Vec<(u64, u64)>, ChunkingError> {
        let mut sparse = Vec::new();
        self.copy_into_zeroed_and_sparse_reusing(target, &mut sparse)?;
        Ok(sparse)
    }

    pub(super) fn copy_into_zeroed_and_sparse_reusing(
        &self,
        target: &mut [u64],
        sparse: &mut Vec<(u64, u64)>,
    ) -> Result<(), ChunkingError> {
        const STRIPE_PAGES: usize = 64;
        if self.pages.is_empty() {
            self.genesis
                .copy_into_zeroed_and_sparse_reusing(target, sparse)?;
            return Ok(());
        }
        sparse.clear();
        if target.len() < self.end {
            return Err(ChunkingError::Dimension);
        }
        if self.end == 0 {
            return Ok(());
        }
        let stripe_words = STRIPE_PAGES * PAGE;
        let parts: Vec<Vec<(u64, u64)>> = target[..self.end]
            .par_chunks_mut(stripe_words)
            .enumerate()
            .map(|(stripe, dst)| {
                let first_page = stripe * STRIPE_PAGES;
                let mut sparse = Vec::new();
                for (offset_page, page_dst) in dst.chunks_mut(PAGE).enumerate() {
                    let page = first_page + offset_page;
                    let src = self.words_from(page * PAGE);
                    if src.is_empty() {
                        continue;
                    }
                    let n = src.len().min(page_dst.len());
                    page_dst[..n].copy_from_slice(&src[..n]);
                    let base = (page * PAGE) as u64;
                    for (offset, &word) in src[..n].iter().enumerate() {
                        if word != 0 {
                            sparse.push((base + offset as u64, word));
                        }
                    }
                }
                sparse
            })
            .collect();
        let total: usize = parts.iter().map(Vec::len).sum();
        if total == 0 {
            return Ok(());
        }
        if total < (1 << 16) || parts.len() <= 1 {
            if sparse.capacity() < total {
                sparse.reserve_exact(total);
            }
            for part in parts {
                sparse.extend_from_slice(&part);
            }
            return Ok(());
        }
        par_concat_into(&parts, sparse);
        Ok(())
    }

    pub(super) fn sparse(&self) -> Vec<(u64, u64)> {
        if self.pages.is_empty() {
            return self.genesis.par_nonzero_words().collect();
        }
        (0..self.end.div_ceil(PAGE))
            .into_par_iter()
            .flat_map_iter(|page| {
                let base = page * PAGE;
                self.words_from(base)
                    .iter()
                    .enumerate()
                    .filter_map(move |(offset, &word)| {
                        (word != 0).then_some(((base + offset) as u64, word))
                    })
            })
            .collect()
    }

    fn store(&mut self, index: u64, value: u64, copies: &mut usize) -> Result<(), ChunkingError> {
        let index = usize::try_from(index).map_err(|_| ChunkingError::Dimension)?;
        let number = index / PAGE;
        let pages = Arc::make_mut(&mut self.pages);
        if pages.len() <= number {
            pages
                .try_reserve(number + 1 - pages.len())
                .map_err(|_| ChunkingError::HostMemory)?;
            pages.resize_with(number + 1, || None);
        }
        let page = pages[number].get_or_insert_with(|| {
            let initial = self.genesis.words_from(number * PAGE);
            let mut page = vec![0; PAGE];
            page[..initial.len()].copy_from_slice(initial);
            *copies += 1;
            Arc::new(page)
        });
        *copies += usize::from(Arc::strong_count(page) > 1);
        Arc::make_mut(page)[index % PAGE] = value;
        if value != 0 {
            self.end = self.end.max(index + 1);
        }
        Ok(())
    }

    fn trim(&mut self) {
        while self.end != 0 {
            let start = (self.end - 1) / PAGE * PAGE;
            if let Some(last) = self.words_from(start).iter().rposition(|&word| word != 0) {
                self.end = start + last + 1;
                return;
            }
            self.end = start;
        }
    }

    #[cfg(test)]
    pub(super) fn publish(
        &mut self,
        bytecode: &Bytecode,
        cut: &CutChunk,
    ) -> Result<usize, ChunkingError> {
        self.publish_from(bytecode, cut, 0)
    }

    pub(super) fn publish_from(
        &mut self,
        bytecode: &Bytecode,
        cut: &CutChunk,
        skip_rows: usize,
    ) -> Result<usize, ChunkingError> {
        if skip_rows > cut.rows.len() {
            return Err(ChunkingError::Dimension);
        }
        let mut copies = 0;
        let mut ports = cut
            .port_events
            .iter()
            .skip_while(|event| event.adapted_cycle() < skip_rows)
            .peekable();
        for (i, fact) in cut.rows.iter().enumerate().skip(skip_rows) {
            if let Some(event) = ports.next_if(|event| event.adapted_cycle() == i) {
                for words in event.words() {
                    // Loads expose the second word too, but have no writer.
                    let Some(delta) = &words.xor_deltas else {
                        continue;
                    };
                    if delta.len() != words.pre_words.len() {
                        return Err(ChunkingError::Dimension);
                    }
                    let base = words
                        .first_address
                        .checked_sub(bytecode.lowest_address())
                        .ok_or(ChunkingError::Dimension)?
                        / WORD_BYTES;
                    for (offset, (pre, xor)) in words.pre_words.iter().zip(delta).enumerate() {
                        self.store(base + offset as u64, pre ^ xor, &mut copies)?;
                    }
                }
            } else if bytecode.rows()[fact.bytecode_index as usize]
                .variant
                .is_some_and(Variant::is_store)
            {
                self.store(fact.ram_word_index, fact.ram_post_value, &mut copies)?;
            }
        }
        if ports.next().is_some() {
            return Err(ChunkingError::Dimension);
        }
        self.trim();
        Ok(copies)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // keep: (c) Repeated stores and clearing a high word leave the previous cut immutable.
    #[test]
    fn versions_share_untouched_pages_and_shrink_independently() -> Result<(), ChunkingError> {
        let mut image = Image::new(RamVersion::default())?;
        let mut copies = 0;
        image.store(0, 11, &mut copies)?;
        image.store(PAGE as u64, 22, &mut copies)?;
        let first = image.clone();
        image.store(PAGE as u64, 33, &mut copies)?;
        image.store(PAGE as u64, 0, &mut copies)?;
        image.trim();
        assert_eq!(copies, 3);
        assert_eq!(first.sparse(), [(0, 11), (PAGE as u64, 22)]);
        assert_eq!(image.sparse(), [(0, 11)]);
        assert_eq!(image.nonzero_extent(), 1);
        let mut dense = [0; 4];
        let sparse = image.copy_into_zeroed_and_sparse(&mut dense)?;
        assert_eq!(dense, [11, 0, 0, 0]);
        assert_eq!(sparse, [(0, 11)]);
        Ok(())
    }
}
