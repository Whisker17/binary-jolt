// CREDIT: https://github.com/succinctlabs/flock (flock-core), MIT OR Apache-2.0.
// Copyright (c) 2026 Bain Capital Crypto, LP and Ron Rothblum
// Modifications copyright 2026 Succinct Labs, Benedikt Bunz, William Wang
// SPDX-License-Identifier: Apache-2.0 OR MIT
// Modified from leanVM crates/pcs/src/ntt/additive_ntt_f64.rs,
// crates/pcs/src/whir_ntt_ext.rs and crates/pcs/src/whir_induce.rs at
// revision 48a904208d682848dac0e18ef8b01ebfc40df9ad.
// Notices: crates/binary-jolt-pcs/THIRD_PARTY_NOTICES.md.

//! Position-major additive encoding and its transpose, as specified in
//! `docs/book/src/02-commitment.md`. Lanes are low variables.

#[cfg(feature = "arch")]
use crate::arch::ntt::{FullTwiddle, PreparedTwiddle};
use crate::merkle::{MerkleTree, HASH_WINDOW_LOG};
use crate::parallel::{par_init_chunks_exact_reuse, SliceWriter};
use binary_jolt_verifier::hash_suite::HashSuite;
use binary_jolt_verifier::whir::code::DomainTable;
use binary_jolt_verifier::whir::error::{checked_product, try_vec, WhirError, WhirPart};
use binary_jolt_verifier::whir::field::{pack, OpeningElement, OpeningField};
use binary_jolt_verifier::whir::merkle::Digest;
use jolt_field::{Zero, F128};
use rayon::prelude::*;
use std::any::TypeId;
use std::ops::Range;

mod fused;
mod repeated;
mod tree;
pub(crate) use fused::FUSED_LAYERS;

const APPLE_ARM64: bool = cfg!(all(
    feature = "arch",
    target_arch = "aarch64",
    target_vendor = "apple"
));
// Wider tiles amortize strided row reads in the large shared L2 on Apple silicon.
pub(crate) const STRIDED_TILE_BYTES: usize = if APPLE_ARM64 { 512 << 10 } else { 64 << 10 };
#[cfg(test)]
use fused::{FusedPart, FusedShape, FusedSpan, FUSED_PIECES_PER_THREAD};

struct EncodingWindow<'a, 'b, F> {
    data: &'a mut [F],
    leaves: &'a mut SliceWriter<'b, Digest>,
    base: usize,
}

trait CodeSymbol: OpeningField {
    const SERIAL_ELEMENTS: usize = 4096;
}
impl<F: OpeningField> CodeSymbol for F {}

/// A checked encoding shape borrowing the call's domain constants. Construct
/// the table once per commit/open call; subsequent levels borrow that same table.
/// Input and output indices are `position * lanes + lane`. Leaf digests use
/// SHA3-256 unless [`Self::with_hash_suite`] selects another suite.
#[derive(Debug)]
pub struct Encoder<'a, F: OpeningField = OpeningElement> {
    table: &'a DomainTable<F>,
    suite: HashSuite,
    c: usize,
    lanes: usize,
    message_positions: usize,
    code_positions: usize,
    message_len: usize,
    code_len: usize,
}
impl<'a, F: OpeningField> Encoder<'a, F> {
    /// Accepts power-of-two lane counts and a subdomain covered by `table`.
    pub fn new(
        table: &'a DomainTable<F>,
        c: usize,
        d: usize,
        lanes: usize,
    ) -> Result<Self, WhirError> {
        table.validate_dimensions(c, d)?;
        if !lanes.is_power_of_two() {
            return Err(WhirError::Shape {
                part: WhirPart::Leaves,
                expected: lanes.checked_next_power_of_two().unwrap_or(usize::MAX),
                actual: lanes,
            });
        }
        let power = |exponent: usize| {
            1usize
                .checked_shl(exponent as u32)
                .ok_or(WhirError::LengthOverflow {
                    part: WhirPart::Leaves,
                })
        };
        let message_positions = power(c)?;
        let code_positions = power(d)?;
        Ok(Self {
            table,
            suite: HashSuite::default(),
            c,
            lanes,
            message_positions,
            code_positions,
            message_len: checked_product(WhirPart::FinalValues, &[message_positions, lanes])?,
            code_len: checked_product(WhirPart::Leaves, &[code_positions, lanes])?,
        })
    }

    /// The same encoder, hashing its leaves under `suite`.
    pub fn with_hash_suite(self, suite: HashSuite) -> Self {
        Self { suite, ..self }
    }

    /// The suite of the leaf digests.
    pub fn hash_suite(&self) -> HashSuite {
        self.suite
    }

    /// `c`: the message has `2^c` positions per lane.
    pub fn message_log(&self) -> usize {
        self.c
    }

    /// `d`: the codeword has `2^d` positions per lane.
    pub fn code_log(&self) -> usize {
        self.code_positions.ilog2() as usize
    }

    /// Field elements per position, in ascending lane order.
    pub fn lanes(&self) -> usize {
        self.lanes
    }

    /// Field elements in the position-major message, including every lane.
    pub fn message_len(&self) -> usize {
        self.message_len
    }

    /// Field elements in the position-major codeword, including every lane.
    pub fn code_len(&self) -> usize {
        self.code_len
    }

    /// Positions in the codeword, each containing [`Self::lanes`] elements.
    pub fn code_positions(&self) -> usize {
        self.code_positions
    }

    /// Encodes native-field levels in ascending lane order.
    pub fn encode_extension(&self, message: &[F]) -> Result<Vec<F>, WhirError> {
        self.encode(message)
    }

    pub(crate) fn encode_extension_with_leaves(
        &self,
        message: &[F],
        leaves: &mut SliceWriter<'_, Digest>,
    ) -> Result<Vec<F>, WhirError> {
        self.encode_windows(message, Some(leaves), None)
    }

    #[cfg(test)]
    pub(crate) fn encode_extension_with_leaves_into(
        &self,
        message: &[F],
        leaves: &mut SliceWriter<'_, Digest>,
        out: Vec<F>,
    ) -> Result<Vec<F>, WhirError> {
        if out.capacity() < self.code_len {
            drop(out);
            return self.encode_extension_with_leaves(message, leaves);
        }
        self.encode_windows(message, Some(leaves), Some(out))
    }

    fn encode(&self, message: &[F]) -> Result<Vec<F>, WhirError> {
        self.encode_windows(message, None, None)
    }

    fn encode_windows(
        &self,
        message: &[F],
        leaves: Option<&mut SliceWriter<'_, Digest>>,
        out: Option<Vec<F>>,
    ) -> Result<Vec<F>, WhirError> {
        if message.len() != self.message_len {
            return Err(WhirError::Shape {
                part: WhirPart::FinalValues,
                expected: self.message_len,
                actual: message.len(),
            });
        }
        Self::validate_leaves(self.lanes, self.code_positions, leaves.as_deref())?;
        if self.code_len > F::SERIAL_ELEMENTS {
            let local_layers = self.local_layers_for(self.lanes, self.c);
            let passes: Vec<Range<usize>> = Self::fused_passes(local_layers..self.c).collect();
            if let Some((first, rest)) = passes.split_first() {
                let num_cosets = self.code_positions / self.message_positions;
                if num_cosets <= 4 {
                    let top = tracing::info_span!("ntt.top_layers").entered();
                    let mut out = self.fused_first_pass_from_slice(
                        message,
                        out,
                        0,
                        num_cosets,
                        first.clone(),
                    )?;
                    drop(top);
                    self.finish_split_forward(
                        &mut out,
                        self.lanes,
                        rest.iter().cloned(),
                        local_layers,
                        leaves,
                    )?;
                    return Ok(out);
                }
            }
        }
        let mut out = self.replicate_slice(out, message)?;
        self.forward(&mut out, self.lanes, self.c, leaves)?;
        Ok(out)
    }

    fn local_layers_for(&self, lanes: usize, remaining: usize) -> usize {
        let bytes_per_position = lanes * std::mem::size_of::<F>();
        let cache_positions = ((1 << 20) / bytes_per_position).max(1);
        let cache_log = cache_positions.ilog2() as usize;
        let parallel_log = (self.code_positions / rayon::current_num_threads().next_power_of_two())
            .max(1)
            .ilog2() as usize;
        let local = remaining.min(cache_log).min(parallel_log);
        // Keep both the cache window and the top passes radix-4 aligned
        // when moving one layer up costs no extra pass over the codeword.
        if local > 10
            && !local.is_multiple_of(2)
            && !(remaining - local).is_multiple_of(FUSED_LAYERS)
        {
            local - 1
        } else {
            local
        }
    }

    fn validate_leaves(
        lanes: usize,
        code_positions: usize,
        leaves: Option<&SliceWriter<'_, Digest>>,
    ) -> Result<(), WhirError> {
        if let Some(leaves) = leaves {
            let leaf_bytes = checked_product(WhirPart::Leaves, &[lanes, F::NUM_BYTES])?;
            if leaf_bytes > 512 {
                return Err(WhirError::Shape {
                    part: WhirPart::Leaves,
                    expected: 512,
                    actual: leaf_bytes,
                });
            }
            if leaves.len() != code_positions {
                return Err(WhirError::Shape {
                    part: WhirPart::Digests,
                    expected: code_positions,
                    actual: leaves.len(),
                });
            }
        }
        Ok(())
    }

    /// Fills `out`, or a fresh buffer, with every coset's copy of `message`
    /// using contiguous slice copies along each coset.
    fn replicate_slice(&self, out: Option<Vec<F>>, message: &[F]) -> Result<Vec<F>, WhirError> {
        let _gather = tracing::info_span!("ntt.gather").entered();
        let message_len = self.message_len;
        if self.code_len <= F::SERIAL_ELEMENTS {
            let mut out = match out {
                Some(mut buf) if buf.capacity() >= self.code_len => {
                    buf.clear();
                    buf
                }
                _ => try_vec(WhirPart::Leaves, self.code_len)?,
            };
            for _ in 0..self.code_len / message_len {
                out.extend_from_slice(message);
            }
            return Ok(out);
        }
        let chunk = self.lanes.max(4096).min(message_len);
        par_init_chunks_exact_reuse(
            WhirPart::Leaves,
            self.code_len,
            out,
            chunk,
            1,
            |chunk_idx, dst| {
                let offset = (chunk_idx * chunk) % message_len;
                dst.copy_from_slice(&message[offset..offset + chunk])
            },
        )
    }

    /// Fills `out`, or a fresh buffer, with every coset's copy of the message,
    /// whose element at `index` is `read(index)`.
    #[cfg(test)]
    fn replicate(
        &self,
        out: Option<Vec<F>>,
        read: impl Fn(usize) -> F + Sync + Send,
    ) -> Result<Vec<F>, WhirError> {
        let _gather = tracing::info_span!("ntt.gather").entered();
        #[cfg(all(feature = "arch", target_os = "linux", target_arch = "x86_64"))]
        let fresh = out.is_none();
        let mut out = match out {
            Some(out) => out,
            None => try_vec(WhirPart::Leaves, self.code_len)?,
        };
        #[cfg(all(feature = "arch", target_os = "linux", target_arch = "x86_64"))]
        if fresh {
            crate::arch::prefault_capacity(&mut out);
        }
        let mask = self.message_len - 1;
        if self.code_len <= F::SERIAL_ELEMENTS {
            out.clear();
            out.extend((0..self.code_len).map(|index| read(index & mask)));
        } else {
            let grain = self.lanes.max(512);
            (0..self.code_len)
                .into_par_iter()
                .with_min_len(grain)
                .map(|index| read(index & mask))
                .collect_into_vec(&mut out);
        }
        Ok(out)
    }

    fn forward(
        &self,
        data: &mut [F],
        lanes: usize,
        remaining: usize,
        leaves: Option<&mut SliceWriter<'_, Digest>>,
    ) -> Result<(), WhirError> {
        Self::validate_leaves(lanes, self.code_positions, leaves.as_deref())?;
        if data.len() <= F::SERIAL_ELEMENTS {
            let window_positions = 1usize << remaining;
            let low_delta = self.table.w_hat(0, 2);
            for (window, block) in data.chunks_mut(window_positions * lanes).enumerate() {
                self.local_layers(
                    block,
                    lanes,
                    window * window_positions,
                    remaining,
                    low_delta,
                );
            }
            if let Some(leaves) = leaves {
                #[cfg(feature = "arch")]
                if let Some(f128_data) = crate::arch::as_f128_slice(data) {
                    return crate::arch::hash_f128_leaves(self.suite, f128_data, lanes, leaves);
                }
                let bytes_len = checked_product(WhirPart::Leaves, &[16, lanes, F::NUM_BYTES])?;
                let mut bytes = try_vec(WhirPart::Leaves, bytes_len)?;
                bytes.resize(bytes_len, 0);
                return MerkleTree::hash_canonical_into(
                    self.suite, data, lanes, leaves, &mut bytes,
                );
            }
            return Ok(());
        }
        let local_layers = self.local_layers_for(lanes, remaining);
        self.split_forward(data, lanes, remaining, local_layers, leaves)
    }

    /// Applies layers `local_layers..remaining` in fused passes over the whole
    /// buffer, then the rest within each window of `2^local_layers` positions.
    fn split_forward(
        &self,
        data: &mut [F],
        lanes: usize,
        remaining: usize,
        local_layers: usize,
        leaves: Option<&mut SliceWriter<'_, Digest>>,
    ) -> Result<(), WhirError> {
        self.finish_split_forward(
            data,
            lanes,
            Self::fused_passes(local_layers..remaining),
            local_layers,
            leaves,
        )
    }

    fn finish_split_forward(
        &self,
        data: &mut [F],
        lanes: usize,
        passes: impl Iterator<Item = Range<usize>>,
        local_layers: usize,
        leaves: Option<&mut SliceWriter<'_, Digest>>,
    ) -> Result<(), WhirError> {
        let top = tracing::info_span!("ntt.top_layers").entered();
        for layers in passes {
            self.fused_layers(data, lanes, layers);
        }
        drop(top);
        // With `leaves`, each window's leaf hashes are fused into this pass.
        let _local = tracing::info_span!("ntt.local_layers").entered();
        let window_positions = 1usize << local_layers;
        let low_delta = self.table.w_hat(0, 2);
        if let Some(leaves) = leaves {
            let hash_positions = window_positions.max(1024);
            #[cfg(feature = "test-utils")]
            let hash_work = binary_jolt_verifier::whir::work::capture();
            leaves.par_zip_chunks(
                data,
                hash_positions * lanes,
                hash_positions,
                |window, data, outputs| {
                    #[cfg(feature = "test-utils")]
                    let _hash_work = hash_work.enter();
                    let is_f128 =
                        cfg!(feature = "arch") && TypeId::of::<F>() == TypeId::of::<F128>();
                    let mut bytes = if is_f128 {
                        Vec::new()
                    } else {
                        let bytes_len =
                            checked_product(WhirPart::Leaves, &[16, lanes, F::NUM_BYTES])?;
                        let mut bytes = try_vec(WhirPart::Leaves, bytes_len)?;
                        bytes.resize(bytes_len, 0);
                        bytes
                    };
                    let mut complete = |data: &[F], outputs: &mut SliceWriter<'_, Digest>| {
                        #[cfg(feature = "arch")]
                        if let Some(f128_data) = crate::arch::as_f128_slice(data) {
                            return crate::arch::hash_f128_leaves(
                                self.suite, f128_data, lanes, outputs,
                            );
                        }
                        MerkleTree::hash_canonical_into(
                            self.suite, data, lanes, outputs, &mut bytes,
                        )
                    };
                    if local_layers <= HASH_WINDOW_LOG {
                        for (local, block) in data.chunks_mut(window_positions * lanes).enumerate()
                        {
                            let base = window * hash_positions + local * window_positions;
                            self.local_layers(block, lanes, base, local_layers, low_delta);
                        }
                        complete(data, outputs)
                    } else {
                        outputs.zip_chunks(
                            data,
                            window_positions * lanes,
                            window_positions,
                            |local, data, leaves| {
                                self.complete_local_layers(
                                    EncodingWindow {
                                        data,
                                        leaves,
                                        base: window * hash_positions + local * window_positions,
                                    },
                                    lanes,
                                    local_layers,
                                    0,
                                    low_delta,
                                    &mut complete,
                                )
                            },
                        )
                    }
                },
            )
        } else {
            data.par_chunks_mut(window_positions * lanes)
                .enumerate()
                .for_each(|(window, data)| {
                    let base = window * window_positions;
                    self.local_layers(data, lanes, base, local_layers, low_delta);
                });
            Ok(())
        }
    }

    fn complete_local_layers(
        &self,
        window: EncodingWindow<'_, '_, F>,
        lanes: usize,
        remaining: usize,
        skip_layers: usize,
        low_delta: F,
        complete: &mut impl FnMut(&[F], &mut SliceWriter<'_, Digest>) -> Result<(), WhirError>,
    ) -> Result<(), WhirError> {
        let EncodingWindow { data, leaves, base } = window;
        // Feed the entire radix-4 tile to the hash kernels so even the last
        // pruned layer has multiple parents to hash together.
        let tile_log = remaining.min(HASH_WINDOW_LOG);
        self.local_prefix(data, lanes, base, tile_log..remaining);
        let positions = 1usize << tile_log;
        leaves.zip_chunks(
            data,
            positions * lanes,
            positions >> skip_layers,
            |child, data, leaves| {
                self.local_layers(data, lanes, base + child * positions, tile_log, low_delta);
                complete(data, leaves)
            },
        )
    }

    pub(crate) fn local_layers(
        &self,
        data: &mut [F],
        lanes: usize,
        base: usize,
        remaining: usize,
        low_delta: F,
    ) {
        let bottom = if remaining >= 2 { 2 } else { 0 };
        self.local_prefix(data, lanes, base, bottom..remaining);
        if bottom == 2 {
            let runs = data.len() / (4 * lanes);
            let bits = if runs > 1 { runs.ilog2() as usize } else { 0 };
            if runs > 1 && runs.is_power_of_two() && bits <= 24 && (base & (4 * runs - 1)) == 0 {
                #[cfg(feature = "arch")]
                if let Some(data) = Self::as_f128_mut(data) {
                    // Ŵ₀(x) = x in the polynomial basis. Only Ŵ₁ needs
                    // precomputed XOR deltas for consecutive radix-4 groups.
                    let prepared = |x| {
                        FullTwiddle::from_f128(F128::from_raw(self.table.w_hat(1, x).raw_bits()))
                    };
                    let mut steps = [FullTwiddle::from_f128(F128::zero()); 24];
                    for (k, step) in steps.iter_mut().take(bits).enumerate() {
                        *step = prepared(((1u32 << (k + 1)) - 1) << 2);
                    }
                    let mut t1 = prepared(base as u32);
                    for (run, block) in data.chunks_exact_mut(4 * lanes).enumerate() {
                        if run > 0 {
                            t1 = t1.xor(steps[run.trailing_zeros() as usize]);
                        }
                        let t0 = (base + 4 * run) as u64;
                        PreparedTwiddle::butterfly_full_word_radix4(block, lanes, t1, t0, t0 + 2);
                    }
                    return;
                }
                let mut step0 = [F::zero(); 24];
                let mut step1 = [F::zero(); 24];
                for k in 0..bits {
                    let mask = ((1u32 << (k + 1)) - 1) << 2;
                    step0[k] = self.table.w_hat(0, mask);
                    step1[k] = self.table.w_hat(1, mask);
                }
                let mut t1 = self.table.w_hat(1, base as u32);
                let mut t0 = self.table.w_hat(0, base as u32);
                for (run, block) in data.chunks_mut(4 * lanes).enumerate() {
                    if run > 0 {
                        let k = run.trailing_zeros() as usize;
                        t1 += step1[k];
                        t0 += step0[k];
                    }
                    let (top, bot) = block.split_at_mut(2 * lanes);
                    Self::butterfly(top, bot, t1);
                    let (a, b) = top.split_at_mut(lanes);
                    let (c, d) = bot.split_at_mut(lanes);
                    Self::butterfly(a, b, t0);
                    // Aligned groups differ by bit 1, and W0 is GF(2)-linear.
                    Self::butterfly(c, d, t0 + low_delta);
                }
            } else {
                for (run, block) in data.chunks_mut(4 * lanes).enumerate() {
                    let group_base = (base + run * 4) as u32;
                    let t1 = self.table.w_hat(1, group_base);
                    let t0 = self.table.w_hat(0, group_base);
                    let (top, bot) = block.split_at_mut(2 * lanes);
                    Self::butterfly(top, bot, t1);
                    let (a, b) = top.split_at_mut(lanes);
                    let (c, d) = bot.split_at_mut(lanes);
                    Self::butterfly(a, b, t0);
                    // Aligned groups differ by bit 1, and W0 is GF(2)-linear.
                    Self::butterfly(c, d, t0 + low_delta);
                }
            }
        }
    }

    fn local_prefix(&self, data: &mut [F], lanes: usize, base: usize, layers: Range<usize>) {
        #[cfg(feature = "arch")]
        if let Some(f128_data) = Self::as_f128_mut(data) {
            self.local_prefix_f128(f128_data, lanes, base, layers);
            return;
        }
        for l in layers.rev() {
            let run_positions = 1usize << (l + 1);
            let runs = data.len() / (run_positions * lanes);
            let bits = if runs > 1 { runs.ilog2() as usize } else { 0 };
            if runs > 1
                && runs.is_power_of_two()
                && bits <= 24
                && (base & (runs * run_positions - 1)) == 0
            {
                let mut steps = [F::zero(); 24];
                for (k, slot) in steps.iter_mut().take(bits).enumerate() {
                    let mask = ((1u32 << (k + 1)) - 1) << (l + 1);
                    *slot = self.table.w_hat(l, mask);
                }
                let mut twiddle = self.table.w_hat(l, base as u32);
                for (run, block) in data.chunks_mut(run_positions * lanes).enumerate() {
                    if run > 0 {
                        twiddle += steps[run.trailing_zeros() as usize];
                    }
                    let (top, bot) = block.split_at_mut(block.len() / 2);
                    Self::butterfly(top, bot, twiddle);
                }
            } else {
                for (run, block) in data.chunks_mut(run_positions * lanes).enumerate() {
                    let twiddle = self.table.w_hat(l, (base + run * run_positions) as u32);
                    let (top, bot) = block.split_at_mut(block.len() / 2);
                    Self::butterfly(top, bot, twiddle);
                }
            }
        }
    }

    #[inline(always)]
    pub(super) fn butterfly(top: &mut [F], bot: &mut [F], twiddle: F) {
        #[cfg(feature = "arch")]
        if let Some((top_f, bot_f)) = crate::arch::as_f128_pair_mut(top, bot) {
            PreparedTwiddle::new(F128::from_raw(twiddle.raw_bits())).butterfly(top_f, bot_f);
            return;
        }
        let raw = twiddle.raw_bits();
        if raw == 0 {
            for (top, bot) in top.iter().zip(bot) {
                *bot += *top;
            }
            return;
        }
        if raw == 1 {
            for (top, bot) in top.iter_mut().zip(bot) {
                let old = *top;
                *top = old + *bot;
                *bot = old;
            }
            return;
        }
        F::butterfly(top, bot, twiddle);
    }

    #[inline(always)]
    fn transpose_butterfly(top: &mut [F], bot: &mut [F], twiddle: F) {
        #[cfg(feature = "arch")]
        if let Some((top_f, bot_f)) = crate::arch::as_f128_pair_mut(top, bot) {
            PreparedTwiddle::new(F128::from_raw(twiddle.raw_bits()))
                .transpose_butterfly(top_f, bot_f);
            return;
        }
        let raw = twiddle.raw_bits();
        if raw == 0 {
            for (top, bot) in top.iter_mut().zip(bot) {
                *top += *bot;
            }
            return;
        }
        if raw == 1 {
            for (top, bot) in top.iter_mut().zip(bot) {
                let old = *top;
                *top = old + *bot;
                *bot = old;
            }
            return;
        }
        F::transpose_butterfly(top, bot, twiddle);
    }

    /// Applies Enc^T to one domain-sized E buffer in place, then allocates
    /// only the coefficient output and sums the coset blocks. Zero runs are
    /// skipped. The caller scatters query weights into this single buffer.
    pub fn transpose(&self, data: &mut [F]) -> Result<Vec<F>, WhirError> {
        if self.lanes != 1 {
            return Err(WhirError::Shape {
                part: WhirPart::Leaves,
                expected: 1,
                actual: self.lanes,
            });
        }
        if data.len() != self.code_positions {
            return Err(WhirError::Shape {
                part: WhirPart::Leaves,
                expected: self.code_positions,
                actual: data.len(),
            });
        }
        let local_layers = self.c.min(12);
        let window_positions = 1usize << local_layers;
        data.par_chunks_mut(window_positions)
            .enumerate()
            .for_each(|(window, data)| {
                for l in 0..local_layers {
                    let run_positions = 1usize << (l + 1);
                    for (run, block) in data.chunks_mut(run_positions).enumerate() {
                        self.transpose_run(
                            l,
                            window * window_positions + run * run_positions,
                            block,
                        );
                    }
                }
            });
        for l in local_layers..self.c {
            let run_positions = 1usize << (l + 1);
            data.par_chunks_mut(run_positions)
                .enumerate()
                .for_each(|(run, block)| {
                    if block.iter().all(Zero::is_zero) {
                        return;
                    }
                    let twiddle = self.table.w_hat(l, (run * run_positions) as u32);
                    let (top, bot) = block.split_at_mut(block.len() / 2);
                    top.par_chunks_mut(4096)
                        .zip(bot.par_chunks_mut(4096))
                        .for_each(|(top, bot)| {
                            Self::transpose_butterfly(top, bot, twiddle);
                        });
                });
        }
        let mut out = try_vec(WhirPart::FinalValues, self.message_positions)?;
        let grain = (4096 / (self.code_positions / self.message_positions)).max(1);
        (0..self.message_positions)
            .into_par_iter()
            .with_min_len(grain)
            .map(|w| {
                data.chunks_exact(self.message_positions)
                    .map(|block| block[w])
                    .sum()
            })
            .collect_into_vec(&mut out);
        Ok(out)
    }

    /// Sparse-input variant of [`Self::transpose`] taking strictly ascending
    /// nonzero `positions`, skipping empty sub-blocks without scanning zeros and
    /// folding coset blocks in place into the prefix of `data`.
    pub(crate) fn transpose_sparse(
        &self,
        mut data: Vec<F>,
        positions: &[usize],
    ) -> Result<Vec<F>, WhirError> {
        if self.lanes != 1 {
            return Err(WhirError::Shape {
                part: WhirPart::Leaves,
                expected: 1,
                actual: self.lanes,
            });
        }
        if data.len() != self.code_positions {
            return Err(WhirError::Shape {
                part: WhirPart::Leaves,
                expected: self.code_positions,
                actual: data.len(),
            });
        }
        let local_layers = self.c.min(12);
        let window_positions = 1usize << local_layers;
        data.par_chunks_mut(window_positions)
            .enumerate()
            .for_each(|(window, slice)| {
                let win_start = window * window_positions;
                let lo = positions.partition_point(|&p| p < win_start);
                let hi = positions[lo..].partition_point(|&p| p < win_start + window_positions);
                if hi == 0 {
                    return;
                }
                let mut active: Vec<usize> = positions[lo..lo + hi]
                    .iter()
                    .map(|&p| (p - win_start) >> 1)
                    .collect();
                active.dedup();
                for l in 0..local_layers {
                    let run_positions = 1usize << (l + 1);
                    let half = 1usize << l;
                    for &run in &active {
                        let off = run * run_positions;
                        let twiddle = self.table.w_hat(l, (win_start + off) as u32);
                        let (top, bot) = slice[off..off + run_positions].split_at_mut(half);
                        Self::transpose_butterfly(top, bot, twiddle);
                    }
                    for r in &mut active {
                        *r >>= 1;
                    }
                    active.dedup();
                }
            });
        if local_layers < self.c {
            let mut active: Vec<usize> =
                positions.iter().map(|&p| p >> (local_layers + 1)).collect();
            active.dedup();
            for l in local_layers..self.c {
                let run_positions = 1usize << (l + 1);
                data.par_chunks_mut(run_positions)
                    .enumerate()
                    .for_each(|(run, block)| {
                        if active.binary_search(&run).is_err() {
                            return;
                        }
                        let twiddle = self.table.w_hat(l, (run * run_positions) as u32);
                        let (top, bot) = block.split_at_mut(block.len() / 2);
                        top.par_chunks_mut(4096)
                            .zip(bot.par_chunks_mut(4096))
                            .for_each(|(top, bot)| {
                                Self::transpose_butterfly(top, bot, twiddle);
                            });
                    });
                for r in &mut active {
                    *r >>= 1;
                }
                active.dedup();
            }
        }
        let m = self.message_positions;
        if self.code_positions > m {
            let (head, rest) = data.split_at_mut(m);
            let grain = (4096 / (self.code_positions / m)).max(1);
            head.par_iter_mut()
                .enumerate()
                .with_min_len(grain)
                .for_each(|(w, dst)| {
                    let mut sum = *dst;
                    for block in rest.chunks_exact(m) {
                        sum += block[w];
                    }
                    *dst = sum;
                });
            data.truncate(m);
        }
        Ok(data)
    }

    fn transpose_run(&self, l: usize, base: usize, block: &mut [F]) {
        if block.iter().all(Zero::is_zero) {
            return;
        }
        let twiddle = self.table.w_hat(l, base as u32);
        let (top, bot) = block.split_at_mut(block.len() / 2);
        Self::transpose_butterfly(top, bot, twiddle);
    }
}

impl Encoder<'_, F128> {
    /// For each transform layer `l < c`, the constants `b_{l,i} = Ŵ_l(2^(l+1+i))`
    /// for `i < d-l-1`. A run whose first position is `r·2^(l+1)` uses the sum
    /// of `b_{l,i}` over the set bits `i` of `r`, which is `Ŵ_l(r·2^(l+1))`.
    pub fn layer_bases(&self) -> Result<Vec<Vec<F128>>, WhirError> {
        let mut bases = try_vec(WhirPart::Levels, self.c)?;
        for layer in 0..self.c {
            let width = self.code_log() - layer - 1;
            let mut basis = try_vec(WhirPart::Levels, width)?;
            for bit in 0..width {
                let position = 1u64 << (layer + 1 + bit);
                let position = u32::try_from(position).map_err(|_| WhirError::LengthOverflow {
                    part: WhirPart::Levels,
                })?;
                basis.push(self.table.w_hat(layer, position));
            }
            bases.push(basis);
        }
        Ok(bases)
    }

    /// Packs each raw word pair before the native-field transform.
    pub fn encode_rows(&self, rows: &[[u64; 4]]) -> Result<Vec<F128>, WhirError> {
        self.encode_rows_windows(rows, None)
    }

    pub(crate) fn encode_rows_with_leaves(
        &self,
        rows: &[[u64; 4]],
        leaves: &mut SliceWriter<'_, Digest>,
    ) -> Result<Vec<F128>, WhirError> {
        self.encode_rows_windows(rows, Some(leaves))
    }

    fn encode_rows_windows(
        &self,
        rows: &[[u64; 4]],
        leaves: Option<&mut SliceWriter<'_, Digest>>,
    ) -> Result<Vec<F128>, WhirError> {
        self.check_packed_rows(rows)?;
        Self::validate_leaves(self.lanes, self.code_positions, leaves.as_deref())?;
        if self.code_len > F128::SERIAL_ELEMENTS {
            let local_layers = self.local_layers_for(self.lanes, self.c);
            let passes: Vec<Range<usize>> = Self::fused_passes(local_layers..self.c).collect();
            if let Some((first, rest)) = passes.split_first() {
                if (self.lanes << first.start).is_multiple_of(2) {
                    let num_cosets = self.code_positions / self.message_positions;
                    let top = tracing::info_span!("ntt.top_layers").entered();
                    let mut out =
                        self.fused_first_pass_from_rows(rows, None, 0, num_cosets, first.clone())?;
                    drop(top);
                    self.finish_split_forward(
                        &mut out,
                        self.lanes,
                        rest.iter().cloned(),
                        local_layers,
                        leaves,
                    )?;
                    return Ok(out);
                }
            }
        }
        let mut out = self.replicate_rows(rows)?;
        self.forward(&mut out, self.lanes, self.c, leaves)?;
        Ok(out)
    }

    fn replicate_rows(&self, rows: &[[u64; 4]]) -> Result<Vec<F128>, WhirError> {
        let _gather = tracing::info_span!("ntt.gather").entered();
        if self.code_len <= F128::SERIAL_ELEMENTS {
            let mut out = try_vec(WhirPart::Leaves, self.code_len)?;
            for _ in 0..self.code_len / self.message_len {
                for row in rows {
                    out.push(pack(row[0], row[1]));
                    out.push(pack(row[2], row[3]));
                }
            }
            return Ok(out);
        }
        let message_len = self.message_len;
        let chunk = self.lanes.max(4096).min(message_len);
        par_init_chunks_exact_reuse(
            WhirPart::Leaves,
            self.code_len,
            None,
            chunk,
            1,
            |chunk_idx, dst| {
                let src = (chunk_idx * chunk) % message_len;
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

    /// Reencodes consecutive independent lanes without allocating the full oracle.
    #[cfg(test)]
    pub(crate) fn encode_rows_lane_group(
        &self,
        rows: &[[u64; 4]],
        start: usize,
        lanes: usize,
        scratch: Option<Vec<F128>>,
    ) -> Result<Vec<F128>, WhirError> {
        self.check_packed_rows(rows)?;
        if lanes > self.lanes || start > self.lanes - lanes {
            return Err(WhirError::Shape {
                part: WhirPart::Leaves,
                expected: self.lanes,
                actual: start.saturating_add(lanes),
            });
        }
        let group = Self::new(self.table, self.c, self.code_log(), lanes)?;
        let lane_bits = lanes.ilog2();
        let lane_mask = lanes - 1;
        let mut out = group.replicate(scratch, |index| {
            let position = index >> lane_bits;
            let lane = start + (index & lane_mask);
            Self::packed_symbol(rows, position * self.lanes + lane)
        })?;
        group.forward(&mut out, lanes, self.c, None)?;
        Ok(out)
    }

    pub(crate) fn check_packed_rows(&self, rows: &[[u64; 4]]) -> Result<(), WhirError> {
        let words = checked_product(WhirPart::Rows, &[self.message_len, 2])?;
        if words % 4 != 0 || rows.len() != words / 4 {
            return Err(WhirError::Shape {
                part: WhirPart::Rows,
                expected: words / 4,
                actual: rows.len(),
            });
        }
        Ok(())
    }

    pub(crate) fn packed_symbol(rows: &[[u64; 4]], source: usize) -> F128 {
        let row = rows[source / 2];
        let offset = 2 * (source % 2);
        pack(row[offset], row[offset + 1])
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests assert valid shapes")]
mod tests;
