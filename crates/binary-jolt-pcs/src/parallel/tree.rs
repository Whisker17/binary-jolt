//! Subtree Merkle initialization and tiled coset-buffer initialization over
//! uninitialized backing storage.

use super::{run_writer, SliceWriter};
use binary_jolt_verifier::whir::{
    error::{try_vec, WhirError, WhirPart},
    merkle::Digest,
};
use rayon::prelude::*;
use std::mem::MaybeUninit;

pub(crate) const MAX_SUBTREE_LOG: usize = 12;
const MAX_SUBTREE_LAYERS: usize = MAX_SUBTREE_LOG + 1;

struct SubtreeSlots<'a> {
    layers: [&'a mut [MaybeUninit<Digest>]; MAX_SUBTREE_LAYERS],
    depth: usize,
}

impl SubtreeSlots<'_> {
    #[expect(
        unsafe_code,
        reason = "each layer h-1 was verified completely initialized by run_writer before layer h reads it"
    )]
    fn fill_with(
        &mut self,
        fill_leaves: impl FnOnce(&mut SliceWriter<'_, Digest>) -> Result<(), WhirError>,
        hash_parents: impl Fn(&[Digest], &mut SliceWriter<'_, Digest>) -> Result<(), WhirError>,
    ) -> Result<(), WhirError> {
        run_writer(self.layers[0], WhirPart::Digests, fill_leaves)?;
        for h in 1..=self.depth {
            let (prev_layers, next_layers) = self.layers.split_at_mut(h);
            let prev = &prev_layers[h - 1];
            // SAFETY: `prev` was verified completely written by `run_writer` at layer `h - 1`.
            let read =
                unsafe { std::slice::from_raw_parts(prev.as_ptr().cast::<Digest>(), prev.len()) };
            run_writer(next_layers[0], WhirPart::Digests, |out| {
                hash_parents(read, out)
            })?;
        }
        Ok(())
    }
}

/// Disjoint per-subtree write view over layers `0..=subtree_log` of an [`super::UninitTreeBuf`].
pub(crate) struct TreeSubtrees<'a> {
    initialized: &'a mut usize,
    prefix_len: usize,
    subtrees: Vec<SubtreeSlots<'a>>,
    filled: usize,
}

impl<'a> TreeSubtrees<'a> {
    pub(super) fn new(
        nodes: &'a mut [MaybeUninit<Digest>],
        initialized: &'a mut usize,
        num_leaves: usize,
        subtree_log: usize,
    ) -> Result<Self, WhirError> {
        if *initialized != 0
            || !num_leaves.is_power_of_two()
            || subtree_log > MAX_SUBTREE_LOG
            || (1usize << subtree_log) > num_leaves
            || num_leaves.checked_mul(2).and_then(|n| n.checked_sub(1)) != Some(nodes.len())
        {
            return Err(WhirError::Shape {
                part: WhirPart::Digests,
                expected: nodes.len(),
                actual: *initialized,
            });
        }
        let num_subtrees = num_leaves >> subtree_log;
        let prefix_len = 2 * num_leaves - num_subtrees;
        let mut rest = &mut nodes[..prefix_len];
        let mut subtrees = try_vec(WhirPart::Digests, num_subtrees)?;
        for _ in 0..num_subtrees {
            subtrees.push(SubtreeSlots {
                layers: std::array::from_fn(|_| &mut [][..]),
                depth: subtree_log,
            });
        }
        for h in 0..=subtree_log {
            let layer_width = num_leaves >> h;
            let (layer, tail) = rest.split_at_mut(layer_width);
            rest = tail;
            let chunk_len = 1usize << (subtree_log - h);
            for (slot, chunk) in subtrees.iter_mut().zip(layer.chunks_exact_mut(chunk_len)) {
                slot.layers[h] = chunk;
            }
        }
        Ok(Self {
            initialized,
            prefix_len,
            subtrees,
            filled: 0,
        })
    }

    pub(crate) fn fill_next_par_zip<U: Send>(
        &mut self,
        count: usize,
        data: &mut [U],
        data_chunk: usize,
        fill_leaves: impl Fn(usize, &mut [U], &mut SliceWriter<'_, Digest>) -> Result<(), WhirError>
            + Sync,
        hash_parents: impl Fn(&[Digest], &mut SliceWriter<'_, Digest>) -> Result<(), WhirError> + Sync,
    ) -> Result<(), WhirError> {
        let end = self
            .filled
            .checked_add(count)
            .filter(|&end| end <= self.subtrees.len())
            .ok_or(WhirError::Shape {
                part: WhirPart::Digests,
                expected: self.subtrees.len().saturating_sub(self.filled),
                actual: count,
            })?;
        if data_chunk == 0 {
            return Err(WhirError::Shape {
                part: WhirPart::Leaves,
                expected: 1,
                actual: 0,
            });
        }
        let expected = count
            .checked_mul(data_chunk)
            .ok_or(WhirError::LengthOverflow {
                part: WhirPart::Leaves,
            })?;
        if data.len() != expected {
            return Err(WhirError::Shape {
                part: WhirPart::Leaves,
                expected,
                actual: data.len(),
            });
        }
        self.subtrees[self.filled..end]
            .par_iter_mut()
            .zip(data.par_chunks_exact_mut(data_chunk))
            .enumerate()
            .try_for_each(|(i, (slot, chunk))| {
                slot.fill_with(|out| fill_leaves(i, chunk, out), &hash_parents)
            })?;
        self.filled = end;
        Ok(())
    }

    pub(crate) fn fill_next_par_with_init<S>(
        &mut self,
        count: usize,
        init_state: impl Fn() -> S + Sync + Send,
        fill_leaves: impl Fn(&mut S, usize, &mut SliceWriter<'_, Digest>) -> Result<(), WhirError>
            + Sync,
        hash_parents: impl Fn(&[Digest], &mut SliceWriter<'_, Digest>) -> Result<(), WhirError> + Sync,
    ) -> Result<(), WhirError> {
        let end = self
            .filled
            .checked_add(count)
            .filter(|&end| end <= self.subtrees.len())
            .ok_or(WhirError::Shape {
                part: WhirPart::Digests,
                expected: self.subtrees.len().saturating_sub(self.filled),
                actual: count,
            })?;
        self.subtrees[self.filled..end]
            .par_iter_mut()
            .enumerate()
            .try_for_each_init(init_state, |state, (i, slot)| {
                slot.fill_with(|out| fill_leaves(state, i, out), &hash_parents)
            })?;
        self.filled = end;
        Ok(())
    }

    pub(crate) fn finish(self) -> Result<(), WhirError> {
        if self.filled != self.subtrees.len() {
            return Err(WhirError::Shape {
                part: WhirPart::Digests,
                expected: self.subtrees.len(),
                actual: self.filled,
            });
        }
        *self.initialized = self.prefix_len;
        Ok(())
    }
}

/// Initializes a `(coset_count, num_rows, row_len)` tensor in `reuse` (or a fresh
/// `Vec<T>`) by splitting `0..row_len` into `chunk_cols`-wide column chunks and
/// invoking `fill_chunk(state, col_base, col_len, coset_row_slices)` in parallel.
#[expect(
    unsafe_code,
    clippy::too_many_arguments,
    reason = "verifies every (coset, row) destination slice is written before set_len"
)]
pub(crate) fn par_init_coset_tiles_reuse<T: Copy + Send, S>(
    part: WhirPart,
    coset_count: usize,
    num_rows: usize,
    row_len: usize,
    chunk_cols: usize,
    reuse: Option<Vec<T>>,
    init_state: impl Fn() -> S + Sync + Send,
    fill_chunk: impl Fn(&mut S, usize, usize, &mut [Vec<SliceWriter<'_, T>>]) -> Result<(), WhirError>
        + Sync,
) -> Result<Vec<T>, WhirError> {
    let message_len = num_rows
        .checked_mul(row_len)
        .ok_or(WhirError::LengthOverflow { part })?;
    let total_len = coset_count
        .checked_mul(message_len)
        .ok_or(WhirError::LengthOverflow { part })?;
    if chunk_cols == 0 || coset_count == 0 || num_rows == 0 || row_len == 0 {
        return Err(WhirError::Shape {
            part,
            expected: 1,
            actual: 0,
        });
    }
    #[cfg(all(feature = "arch", target_os = "linux", target_arch = "x86_64"))]
    let fresh = reuse.as_ref().is_none_or(|b| b.capacity() < total_len);
    let mut out = match reuse {
        Some(mut buf) if buf.capacity() >= total_len => {
            buf.clear();
            buf
        }
        _ => try_vec::<T>(part, total_len)?,
    };
    #[cfg(all(feature = "arch", target_os = "linux", target_arch = "x86_64"))]
    if fresh {
        crate::arch::prefault_capacity(&mut out);
    }

    type CosetTileTarget<'a, U> = (usize, usize, Vec<Vec<&'a mut [MaybeUninit<U>]>>);
    let num_chunks = row_len.div_ceil(chunk_cols);
    let spare = &mut out.spare_capacity_mut()[..total_len];
    let mut targets: Vec<CosetTileTarget<'_, T>> = (0..num_chunks)
        .map(|c| {
            let start = c * chunk_cols;
            let len = chunk_cols.min(row_len - start);
            let cosets = (0..coset_count)
                .map(|_| Vec::with_capacity(num_rows))
                .collect();
            (start, len, cosets)
        })
        .collect();
    for (q, coset_buf) in spare.chunks_exact_mut(message_len).enumerate() {
        for row_buf in coset_buf.chunks_exact_mut(row_len) {
            for (c, chunk) in row_buf.chunks_mut(chunk_cols).enumerate() {
                targets[c].2[q].push(chunk);
            }
        }
    }

    targets.into_par_iter().try_for_each_init(
        init_state,
        |state, (col_base, col_len, cosets)| {
            let expected: Vec<Vec<(*const MaybeUninit<T>, usize)>> = cosets
                .iter()
                .map(|rows| rows.iter().map(|s| (s.as_ptr(), s.len())).collect())
                .collect();
            let mut writers: Vec<Vec<SliceWriter<'_, T>>> = cosets
                .into_iter()
                .map(|rows| rows.into_iter().map(SliceWriter::new).collect())
                .collect();
            fill_chunk(state, col_base, col_len, &mut writers)?;
            if writers.len() != expected.len() {
                return Err(WhirError::Shape {
                    part,
                    expected: expected.len(),
                    actual: writers.len(),
                });
            }
            for (coset_w, coset_e) in writers.iter().zip(&expected) {
                if coset_w.len() != coset_e.len() {
                    return Err(WhirError::Shape {
                        part,
                        expected: coset_e.len(),
                        actual: coset_w.len(),
                    });
                }
                for (w, &(ptr, len)) in coset_w.iter().zip(coset_e) {
                    if !w.is_complete_for(ptr, len) {
                        return Err(WhirError::Shape {
                            part,
                            expected: len,
                            actual: 0,
                        });
                    }
                }
            }
            Ok(())
        },
    )?;
    // SAFETY: `targets` partitioned all `coset_count * num_rows * row_len` slots into disjoint
    // slices, and every `SliceWriter` was verified complete for its original pointer and length.
    unsafe {
        out.set_len(total_len);
    }
    Ok(out)
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "safety regression tests")]
mod tests {
    use super::{par_init_coset_tiles_reuse, WhirError, WhirPart};
    use crate::parallel::UninitTreeBuf;

    // keep: (b) dropping a coset writer vector must return Shape instead of exposing uninit memory
    #[test]
    fn coset_tile_callback_dropping_writer_fails_with_shape() {
        let err = par_init_coset_tiles_reuse::<u8, ()>(
            WhirPart::Leaves,
            1,
            1,
            1,
            1,
            None,
            || (),
            |(), _, _, writers| {
                writers[0].clear();
                Ok(())
            },
        )
        .unwrap_err();
        assert_eq!(
            err,
            WhirError::Shape {
                part: WhirPart::Leaves,
                expected: 1,
                actual: 0,
            }
        );
    }

    // keep: (b) overflowing count * data_chunk on a ZST slice must fail before advancing subtree prefix
    #[test]
    fn tree_subtrees_overflow_chunk_count_fails_before_advancing_prefix() {
        let mut buf = UninitTreeBuf::new(3).unwrap();
        let mut subtrees = buf.begin_subtrees(2, 0).unwrap();
        let mut zst = vec![(); usize::MAX];
        let err = subtrees
            .fill_next_par_zip(
                2,
                &mut zst,
                usize::MAX,
                |_, _, out| {
                    out.write_one([0u8; 32]);
                    Ok(())
                },
                |_, _| Ok(()),
            )
            .unwrap_err();
        assert_eq!(
            err,
            WhirError::LengthOverflow {
                part: WhirPart::Leaves,
            }
        );
        assert_eq!(
            subtrees.finish().unwrap_err(),
            WhirError::Shape {
                part: WhirPart::Digests,
                expected: 2,
                actual: 0,
            }
        );
    }
}
