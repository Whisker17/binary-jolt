//! Fused NTT + cache-resident Merkle subtree building and streaming coset commit.

use super::{CodeSymbol, Encoder, EncodingWindow, HASH_WINDOW_LOG};
use crate::merkle::{MerkleBuilder, MerkleTree};
use crate::parallel::{par_init_chunks_exact_reuse, SliceWriter, MAX_SUBTREE_LOG};
use binary_jolt_verifier::whir::error::{checked_product, try_vec, WhirError, WhirPart};
use binary_jolt_verifier::whir::field::{pack, OpeningField};
use binary_jolt_verifier::whir::merkle::Digest;
use jolt_field::{CanonicalBytes, F128};
use std::any::TypeId;
use std::ops::Range;

impl<F: OpeningField> Encoder<'_, F> {
    /// Encodes `message` into `out` (reusing capacity if sufficient) while
    /// fusing leaf hashing and bottom Merkle subtree layers into `builder`.
    pub(crate) fn encode_extension_with_tree_into(
        &self,
        message: &[F],
        builder: &mut MerkleBuilder,
        out: Vec<F>,
    ) -> Result<Vec<F>, WhirError> {
        if message.len() != self.message_len {
            return Err(WhirError::Shape {
                part: WhirPart::FinalValues,
                expected: self.message_len,
                actual: message.len(),
            });
        }
        let leaf_bytes = checked_product(WhirPart::Leaves, &[self.lanes, F::NUM_BYTES])?;
        if leaf_bytes > 512 {
            return Err(WhirError::Shape {
                part: WhirPart::Leaves,
                expected: 512,
                actual: leaf_bytes,
            });
        }
        let reuse = if out.capacity() >= self.code_len {
            Some(out)
        } else {
            drop(out);
            None
        };
        let skip_layers = builder.skip_layers();
        if self.code_len <= F::SERIAL_ELEMENTS && skip_layers == 0 {
            return builder.fill_leaves(|leaves| self.encode_windows(message, Some(leaves), reuse));
        }
        let local_layers = self.local_layers_for(self.lanes, self.c);
        if local_layers > MAX_SUBTREE_LOG + skip_layers && skip_layers == 0 {
            return builder.fill_leaves(|leaves| self.encode_windows(message, Some(leaves), reuse));
        }
        let passes: Vec<Range<usize>> = Self::fused_passes(local_layers..self.c).collect();
        let num_cosets = self.code_positions / self.message_positions;
        let top = tracing::info_span!("ntt.top_layers").entered();
        let (mut data, rest) = match passes.split_first() {
            Some((first, rest)) if num_cosets <= 16 => {
                let data =
                    self.fused_first_pass_from_slice(message, reuse, 0, num_cosets, first.clone())?;
                (data, rest)
            }
            _ => {
                drop(top);
                let mut data = self.replicate_slice(reuse, message)?;
                let top = tracing::info_span!("ntt.top_layers").entered();
                for pass in &passes {
                    self.fused_layers(&mut data, self.lanes, pass.clone());
                }
                drop(top);
                return self.finish_local_with_tree(data, local_layers, builder);
            }
        };
        for pass in rest {
            self.fused_layers(&mut data, self.lanes, pass.clone());
        }
        drop(top);
        self.finish_local_with_tree(data, local_layers, builder)
    }

    pub(super) fn finish_local_with_tree(
        &self,
        mut data: Vec<F>,
        local_layers: usize,
        builder: &mut MerkleBuilder,
    ) -> Result<Vec<F>, WhirError> {
        let _local = tracing::info_span!("ntt.local_layers").entered();
        let skip_layers = builder.skip_layers();
        let window_positions = 1usize << local_layers;
        let subtree_log = local_layers
            .max(10)
            .min(self.code_log())
            .min(MAX_SUBTREE_LOG + skip_layers);
        let top_subtree_log = subtree_log.saturating_sub(skip_layers);
        let subtree_positions = 1usize << subtree_log;
        let subtree_count = self.code_positions >> subtree_log;
        let low_delta = self.table.w_hat(0, 2);
        let suite = self.suite;
        #[cfg(feature = "test-utils")]
        let hash_work = binary_jolt_verifier::whir::work::capture();

        builder.fill_subtrees(top_subtree_log, |subtrees| {
            subtrees.fill_next_par_zip(
                subtree_count,
                &mut data,
                subtree_positions * self.lanes,
                |window, chunk, outputs| {
                    #[cfg(feature = "test-utils")]
                    let _hash_work = hash_work.enter();
                    self.complete_window_leaves(
                        chunk,
                        outputs,
                        window * subtree_positions,
                        window_positions,
                        local_layers,
                        skip_layers,
                        low_delta,
                    )
                },
                |layer, out| {
                    #[cfg(feature = "test-utils")]
                    let _hash_work = hash_work.enter();
                    MerkleBuilder::hash_parent_slice(suite, layer, out)
                },
            )
        })?;
        Ok(data)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "window slice, output writer, position offset, and local NTT/pruning dimensions"
    )]
    pub(super) fn complete_window_leaves(
        &self,
        data: &mut [F],
        outputs: &mut SliceWriter<'_, Digest>,
        base_pos: usize,
        window_positions: usize,
        local_layers: usize,
        skip_layers: usize,
        low_delta: F,
    ) -> Result<(), WhirError> {
        let is_f128 = cfg!(feature = "arch") && TypeId::of::<F>() == TypeId::of::<F128>();
        let mut bytes = if is_f128 {
            Vec::new()
        } else {
            let bytes_len = checked_product(WhirPart::Leaves, &[16, self.lanes, F::NUM_BYTES])?;
            let mut bytes = try_vec(WhirPart::Leaves, bytes_len)?;
            bytes.resize(bytes_len, 0);
            bytes
        };
        let mut complete = |data: &[F], outputs: &mut SliceWriter<'_, Digest>| {
            MerkleBuilder::fold_pruned_leaves(self.suite, skip_layers, outputs, |leaf_out| {
                #[cfg(feature = "arch")]
                if let Some(f128_data) = crate::arch::as_f128_slice(data) {
                    return crate::arch::hash_f128_leaves(
                        self.suite, f128_data, self.lanes, leaf_out,
                    );
                }
                MerkleTree::hash_canonical_into(self.suite, data, self.lanes, leaf_out, &mut bytes)
            })
        };
        if local_layers <= HASH_WINDOW_LOG {
            for (local, block) in data.chunks_mut(window_positions * self.lanes).enumerate() {
                let base = base_pos + local * window_positions;
                self.local_layers(block, self.lanes, base, local_layers, low_delta);
            }
            if skip_layers == 0 {
                complete(data, outputs)
            } else {
                let full_positions = data.len() / self.lanes;
                let batch_pos = (1usize << HASH_WINDOW_LOG).min(full_positions);
                outputs.zip_chunks(
                    data,
                    batch_pos * self.lanes,
                    batch_pos >> skip_layers,
                    |_, chunk, out| complete(chunk, out),
                )
            }
        } else {
            outputs.zip_chunks(
                data,
                window_positions * self.lanes,
                window_positions >> skip_layers,
                |local, data, leaves| {
                    self.complete_local_layers(
                        EncodingWindow {
                            data,
                            leaves,
                            base: base_pos + local * window_positions,
                        },
                        self.lanes,
                        local_layers,
                        skip_layers,
                        low_delta,
                        &mut complete,
                    )
                },
            )
        }
    }
}

impl Encoder<'_, F128> {
    /// Encodes packed rows into a full codeword while fusing leaf hashing and
    /// cache-resident Merkle subtree building into `builder`.
    pub(crate) fn encode_rows_with_tree(
        &self,
        rows: &[[u64; 4]],
        builder: &mut MerkleBuilder,
    ) -> Result<Vec<F128>, WhirError> {
        self.check_packed_rows(rows)?;
        let leaf_bytes = checked_product(WhirPart::Leaves, &[self.lanes, F128::NUM_BYTES])?;
        if leaf_bytes > 512 {
            return Err(WhirError::Shape {
                part: WhirPart::Leaves,
                expected: 512,
                actual: leaf_bytes,
            });
        }
        let skip_layers = builder.skip_layers();
        if self.code_len <= F128::SERIAL_ELEMENTS && skip_layers == 0 {
            return builder.fill_leaves(|leaves| self.encode_rows_with_leaves(rows, leaves));
        }
        let local_layers = self.local_layers_for(self.lanes, self.c);
        if local_layers > MAX_SUBTREE_LOG + skip_layers && skip_layers == 0 {
            return builder.fill_leaves(|leaves| self.encode_rows_with_leaves(rows, leaves));
        }
        let passes: Vec<Range<usize>> = Self::fused_passes(local_layers..self.c).collect();
        let num_cosets = self.code_positions / self.message_positions;
        let top = tracing::info_span!("ntt.top_layers").entered();
        let (mut data, rest) = match passes.split_first() {
            Some((first, rest))
                if num_cosets <= 4 && (self.lanes << first.start).is_multiple_of(2) =>
            {
                let data =
                    self.fused_first_pass_from_rows(rows, None, 0, num_cosets, first.clone())?;
                (data, rest)
            }
            _ => {
                drop(top);
                let mut data = self.replicate_rows(rows)?;
                let top = tracing::info_span!("ntt.top_layers").entered();
                for pass in &passes {
                    self.fused_layers(&mut data, self.lanes, pass.clone());
                }
                drop(top);
                return self.finish_local_with_tree(data, local_layers, builder);
            }
        };
        for pass in rest {
            self.fused_layers(&mut data, self.lanes, pass.clone());
        }
        drop(top);
        self.finish_local_with_tree(data, local_layers, builder)
    }

    /// Streams one coset at a time through a single reused `message_len` buffer,
    /// fusing top passes with local layers and cache-resident (optionally pruned)
    /// Merkle subtree building without per-subblock Rayon barriers.
    pub(crate) fn encode_rows_tree_only(
        &self,
        rows: &[[u64; 4]],
        builder: &mut MerkleBuilder,
    ) -> Result<(), WhirError> {
        self.check_packed_rows(rows)?;
        let leaf_bytes = checked_product(WhirPart::Leaves, &[self.lanes, F128::NUM_BYTES])?;
        if leaf_bytes > 512 {
            return Err(WhirError::Shape {
                part: WhirPart::Leaves,
                expected: 512,
                actual: leaf_bytes,
            });
        }
        let skip_layers = builder.skip_layers();
        let num_cosets = self.code_positions / self.message_positions;
        let local_layers = self.local_layers_for(self.lanes, self.c);
        if self.code_len <= F128::SERIAL_ELEMENTS
            || num_cosets <= 1
            || local_layers > MAX_SUBTREE_LOG + skip_layers
            || self.c < local_layers
            || skip_layers > local_layers
            || skip_layers > HASH_WINDOW_LOG
        {
            let _ = self.encode_rows_with_tree(rows, builder)?;
            return Ok(());
        }
        let repeated = self.repeated_rows(rows);
        let local_layers = repeated.as_ref().map_or(local_layers, |r| r.layers);
        let passes: Vec<Range<usize>> = Self::fused_passes(local_layers..self.c).collect();
        let subtree_log = local_layers
            .max(10)
            .min(self.c)
            .min(MAX_SUBTREE_LOG + skip_layers);
        let top_subtree_log = subtree_log - skip_layers;
        let subtree_positions = 1usize << subtree_log;
        let coset_subtrees = self.message_positions >> subtree_log;
        let window_positions = 1usize << local_layers;
        let low_delta = self.table.w_hat(0, 2);
        let suite = self.suite;
        let chunk_elems = subtree_positions * self.lanes;
        #[cfg(feature = "test-utils")]
        let hash_work = binary_jolt_verifier::whir::work::capture();

        let mut coset_buf: Option<Vec<F128>> = None;
        builder.fill_subtrees(top_subtree_log, |subtrees| {
            for coset in 0..num_cosets {
                let coset_base = coset << self.c;
                let mut buf = match (&repeated, passes.split_first()) {
                    (Some(repeated), _) => {
                        let _top = tracing::info_span!("ntt.top_layers").entered();
                        par_init_chunks_exact_reuse(
                            WhirPart::Leaves,
                            self.message_len,
                            coset_buf.take(),
                            window_positions * self.lanes,
                            1,
                            |window, dst| {
                                let base = coset_base + window * window_positions;
                                dst.fill_pairs(repeated.head, self.window_packer(repeated, base))
                            },
                        )?
                    }
                    (None, Some((first, rest)))
                        if (self.lanes << first.start).is_multiple_of(2) =>
                    {
                        let _top = tracing::info_span!("ntt.top_layers").entered();
                        let mut buf = self.fused_first_pass_from_rows(
                            rows,
                            coset_buf.take(),
                            coset,
                            1,
                            first.clone(),
                        )?;
                        for pass in rest {
                            self.fused_layers_at(&mut buf, self.lanes, pass.clone(), coset_base);
                        }
                        buf
                    }
                    _ => {
                        let mut buf = self.replicate_rows_one_coset(rows, coset_buf.take())?;
                        if !passes.is_empty() {
                            let _top = tracing::info_span!("ntt.top_layers").entered();
                            for pass in &passes {
                                self.fused_layers_at(
                                    &mut buf,
                                    self.lanes,
                                    pass.clone(),
                                    coset_base,
                                );
                            }
                        }
                        buf
                    }
                };
                {
                    let _local = tracing::info_span!("ntt.local_layers").entered();
                    subtrees.fill_next_par_zip(
                        coset_subtrees,
                        &mut buf,
                        chunk_elems,
                        |local_window, chunk, outputs| {
                            #[cfg(feature = "test-utils")]
                            let _hash_work = hash_work.enter();
                            self.complete_window_leaves(
                                chunk,
                                outputs,
                                coset_base + local_window * subtree_positions,
                                window_positions,
                                local_layers,
                                skip_layers,
                                low_delta,
                            )
                        },
                        |layer, out| {
                            #[cfg(feature = "test-utils")]
                            let _hash_work = hash_work.enter();
                            MerkleBuilder::hash_parent_slice(suite, layer, out)
                        },
                    )?;
                }
                buf.clear();
                coset_buf = Some(buf);
            }
            Ok(())
        })?;
        drop(coset_buf);
        Ok(())
    }

    fn replicate_rows_one_coset(
        &self,
        rows: &[[u64; 4]],
        reuse: Option<Vec<F128>>,
    ) -> Result<Vec<F128>, WhirError> {
        let _gather = tracing::info_span!("ntt.gather").entered();
        let message_len = self.message_len;
        let chunk = self.lanes.max(4096).min(message_len);
        par_init_chunks_exact_reuse(
            WhirPart::Leaves,
            message_len,
            reuse,
            chunk,
            1,
            |chunk_idx, dst| {
                let src = chunk_idx * chunk;
                if src.is_multiple_of(2) && chunk.is_multiple_of(2) {
                    let pair_rows = &rows[src / 2..src / 2 + chunk / 2];
                    dst.fill_pairs(pair_rows, |row| {
                        [pack(row[0], row[1]), pack(row[2], row[3])]
                    })
                } else {
                    dst.fill_iter((0..chunk).map(|i| Self::packed_symbol(rows, src + i)))
                }
            },
        )
    }
}
