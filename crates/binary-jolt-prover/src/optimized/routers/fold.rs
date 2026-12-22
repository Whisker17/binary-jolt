//! Direct folds for the five lane routers over a packed replay trace.

use super::add_exit_fold;
use crate::plane::{BinaryWitnessView, DigitWord};
use crate::state::BinaryProofState;
use binary_jolt_arith::{layout::SHEET_COLUMNS, KindSelector, Layout};
use binary_jolt_kernels::memory::{row_weights, RowWeight};
use binary_jolt_kernels::packed::buckets::{BucketPlacement, NibbleBuckets};
use binary_jolt_kernels::packed::pool::ScratchPool;
use binary_jolt_kernels::round::eq::eq_table;
use binary_jolt_kernels::router::shape::{BitEntry, RouterShape, WordSource};
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_kernels::source::trace::TraceView;
use binary_jolt_kernels::source::CycleSource;
use binary_jolt_kernels::BinaryJoltKernelError;
use binary_jolt_verifier::ids::Router;
use binary_jolt_verifier::public::routes::{
    VARIANT_BITS_SOURCE, VARIANT_COUNT_SOURCES, VARIANT_ONE_SOURCE,
};
use jolt_field::F128;
use jolt_kernels::KernelError;
use rayon::prelude::*;
#[cfg(test)]
use std::error::Error;

const WORD: usize = BucketPlacement::Nibble.word_entries();
const COUNT_OFFSET: usize = SHEET_COLUMNS + 1;
const ZERO: F128 = F128::from_raw(0);

#[derive(Clone, Copy, Default)]
struct Kinds {
    shift: Option<usize>,
    memory: Option<usize>,
    compare: Option<usize>,
    branch: bool,
}

#[inline(always)]
fn push(buckets: &mut [F128], mut word: u64, weight: F128) {
    if word == 0 {
        return;
    }
    let buckets = &mut buckets[..WORD];
    // The padding slot counts complemented words. Their weight belongs in every bit.
    if word >> 32 == u64::from(u32::MAX) {
        buckets[WORD - 1] += weight;
        word = !word;
    }
    for block in buckets.as_chunks_mut::<64>().0 {
        block[(word & 15) as usize] += weight;
        block[16 + ((word >> 4) & 15) as usize] += weight;
        block[32 + ((word >> 8) & 15) as usize] += weight;
        block[48 + ((word >> 12) & 15) as usize] += weight;
        word >>= 16;
        if word == 0 {
            break;
        }
    }
}

#[derive(Clone, Copy)]
struct Bank {
    base: usize,
    stride: usize,
}

impl Bank {
    #[inline(always)]
    fn at(self, scratch: &mut [F128], selector: usize) -> &mut [F128] {
        let base = self.base + selector * self.stride;
        &mut scratch[base..base + self.stride]
    }

    fn read(
        self,
        scratch: &[F128],
        shape: &RouterShape,
        router: Router,
        layout: &Layout,
    ) -> Vec<F128> {
        let mut fold = vec![ZERO; shape.fold_len()];
        let variant = router == Router::Variant;
        for selector in 0..shape.selectors() {
            let base = self.base + selector * self.stride;
            let mut src = &scratch[base..base + self.stride];
            for (word, source) in shape.sources().iter().enumerate() {
                match source {
                    WordSource::Trace(_) => {}
                    WordSource::Bytecode(_) if !variant => {}
                    WordSource::Bits(bits) if !variant && bits.as_slice() == [BitEntry::One] => {
                        fold[shape.fold_index(word * 64, selector)] = src[0];
                        continue;
                    }
                    _ => continue,
                }
                let (buckets, rest) = src.split_at(WORD);
                src = rest;
                let start = shape.fold_index(word * 64, selector);
                let out = &mut fold[start..start + 64];
                for (dst, position) in out
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(buckets.as_chunks::<16>().0)
                {
                    dst.copy_from_slice(
                        &NibbleBuckets::position_bits(position).map(|sum| sum + buckets[WORD - 1]),
                    );
                }
            }
            if variant {
                for column in layout.variant_columns() {
                    fold[shape.fold_index(VARIANT_BITS_SOURCE + column, selector)] = src[column];
                }
                fold[shape.fold_index(VARIANT_ONE_SOURCE, selector)] = src[SHEET_COLUMNS];
                for (i, source) in VARIANT_COUNT_SOURCES.into_iter().enumerate() {
                    fold[shape.fold_index(source, selector)] = src[COUNT_OFFSET + i];
                }
            }
        }
        fold
    }
}

fn add_bytecode_fold<D: DigitWord>(
    source: &TraceView<D>,
    rows: &[F128],
    shape: &RouterShape,
    fold: &mut [F128],
) -> Result<(), KernelError<F128>> {
    // Word and selector slots are disjoint. Compute their offsets once, outside
    // the row loop, even when every bytecode row has a nonzero weight.
    let offsets: Vec<_> = (0..shape.selectors())
        .map(|selector| shape.fold_index(0, selector))
        .collect();
    let mut static_words = Vec::new();
    for (index, word) in shape.sources().iter().enumerate() {
        if let WordSource::Bytecode(word) = word {
            static_words.push((*word, shape.fold_index(index * 64, 0)));
        }
    }
    for (row, &weight) in rows.iter().enumerate() {
        if weight == ZERO {
            continue;
        }
        let selector = source
            .row_digit(source.layout().variant(), row)
            .ok_or(KernelError::geometry("missing fetched variant"))?;
        let base = offsets[selector];
        for &(word, start) in &static_words {
            let mut value = source.bytecode_word(word, row);
            while value != 0 {
                fold[base + start + value.trailing_zeros() as usize] += weight;
                value &= value - 1;
            }
        }
    }
    Ok(())
}

pub(super) fn packed_fold<D: DigitWord>(
    session: &mut BinaryProofState<D>,
    witness: BinaryWitnessView<'_>,
    shapes: &[RouterShape],
    point: &[F128],
) -> Result<Vec<Vec<F128>>, KernelError<F128>> {
    let trace = session.prepare_source()?;
    let plan = session.source.plan()?;
    let source = trace.source();
    if point.len() != source.cycles().ilog2() as usize {
        return Err(KernelError::geometry("wrong router fold point length"));
    }
    let layout = source.layout().layout();
    let configuration = layout.configuration();
    let view = source.as_slice();
    let packed = view.fields();
    let fields = packed.fields();
    // The Zicclsm shape reserves four words even without straddling loads.
    let memory_inc = match &shapes[Router::Memory.index()].sources()[2..] {
        [] | [WordSource::Zero, WordSource::Zero] => false,
        [WordSource::Trace(word), WordSource::Zero] if *word == TraceLayout::inc_word() => true,
        _ => return Err(KernelError::geometry("unexpected memory router sources")),
    };
    // Keep at most 1 MiB of row weights per worker. Larger tables use the
    // shared scatter plan after the histogram scratch has been merged.
    let local_rows = source.bytecode_rows() <= 1 << 16;
    let mut length = if local_rows {
        source.bytecode_rows()
    } else {
        0
    };
    let mut bank = |router: Router, stride| {
        let base = length;
        length += shapes[router.index()].selectors() * stride;
        Bank { base, stride }
    };
    let variant = bank(
        Router::Variant,
        5 * WORD + COUNT_OFFSET + VARIANT_COUNT_SOURCES.len(),
    );
    let shift = bank(Router::Shift, WORD);
    let memory = bank(Router::Memory, (2 + usize::from(memory_inc)) * WORD);
    let compare = bank(Router::Compare, 3 * WORD + 1);
    let branch = bank(Router::Branch, 2 * WORD);
    let mut kinds = vec![Kinds::default(); shapes[Router::Variant.index()].selectors()];
    let positions = 1 << fields.position().bits();
    let low_positions = 1 << fields.pos_fields()[0].bits();
    for (slot, opcode) in kinds.iter_mut().zip(configuration.variants()) {
        let kind = |selector| configuration.kind_digit(opcode, selector);
        *slot = Kinds {
            shift: kind(KindSelector::Shift).map(|k| k * positions),
            memory: kind(KindSelector::Access).map(|k| k * low_positions),
            compare: kind(KindSelector::Key).map(|k| k * positions),
            branch: kind(KindSelector::Branch).is_some(),
        };
    }

    let pool = ScratchPool::new(length).map_err(KernelError::backend)?;
    let (lo, hi) = point.split_at(point.len().min(12));
    let low = eq_table(lo, None);
    let high = eq_table(hi, None);
    let ram: Vec<_> = fields
        .ram_fields()
        .iter()
        .zip(layout.ram_ra())
        .map(|(&field, chunk)| (field, usize::from(chunk.start()) - 1))
        .collect();
    let low_bits = fields.pos_fields()[0].bits();
    let [pos_low, pos_high] = layout.pos_ra().map(|chunk| usize::from(chunk.start()) - 1);
    let rs1 = view.word_column(TraceLayout::rs1_value());
    let rs2 = view.word_column(TraceLayout::rs2_value());
    let rd = view.word_column(TraceLayout::rd_pre_value());
    let next = view.word_column(TraceLayout::next_pc());
    let inc = view.word_column(TraceLayout::inc_word());
    let read = view.word_column(TraceLayout::ram_read_value());
    let counts = &session.straddle_counts;
    high.par_iter().enumerate().try_for_each(|(block, &hi)| {
        let mut loan = pool.take().map_err(KernelError::backend)?;
        let scratch = &mut *loan;
        let start = block * low.len();
        for (i, &lo) in low.iter().enumerate() {
            let cycle = start + i;
            let digits = view.digits()[cycle];
            let get = |field| packed.read(field, digits) as usize;
            let row = get(fields.bytecode_index());
            let selector = get(fields.variant());
            let position = get(fields.position());
            let taken = get(fields.should_branch()) != 0;
            let weight = lo * hi;
            if local_rows {
                scratch[row] += weight;
            }
            let buckets = variant.at(scratch, selector);
            push(buckets, rs1[cycle], weight);
            push(&mut buckets[WORD..], rs2[cycle], weight);
            push(&mut buckets[2 * WORD..], rd[cycle], weight);
            push(&mut buckets[3 * WORD..], next[cycle], weight);
            push(&mut buckets[4 * WORD..], inc[cycle], weight);
            let bits = &mut buckets[5 * WORD..];
            bits[SHEET_COLUMNS] += weight;
            if taken {
                bits[layout.should_branch()] += weight;
            }
            if get(fields.jalr_low_bit()) != 0 {
                bits[layout.jalr_low_bit()] += weight;
            }
            if get(fields.keys_differ()) != 0 {
                bits[layout.keys_differ()] += weight;
            }
            // Only nonzero digits have committed indicators.
            let lower = position & (low_positions - 1);
            let upper = position >> low_bits;
            if lower != 0 {
                bits[pos_low + lower] += weight;
            }
            if upper != 0 {
                bits[pos_high + upper] += weight;
            }
            if get(fields.ram_index()) != 0 {
                for &(field, offset) in &ram {
                    let digit = get(field);
                    if digit != 0 {
                        bits[offset + digit] += weight;
                    }
                }
            }

            let kind = kinds[selector];
            if let Some(base) = kind.shift {
                push(shift.at(scratch, base + position), rs2[cycle], weight);
            }
            if let Some(base) = kind.memory {
                let buckets = memory.at(scratch, base + lower);
                push(buckets, read[cycle], weight);
                push(&mut buckets[WORD..], rd[cycle], weight);
                if memory_inc {
                    push(&mut buckets[2 * WORD..], inc[cycle], weight);
                }
            }
            if let Some(base) = kind.compare {
                let buckets = compare.at(scratch, base + position);
                push(buckets, rs1[cycle], weight);
                push(&mut buckets[WORD..], rs2[cycle], weight);
                push(
                    &mut buckets[2 * WORD..],
                    source.bytecode_word(TraceLayout::imm(), row),
                    weight,
                );
                buckets[3 * WORD] += weight;
            }
            if kind.branch && taken {
                let buckets = branch.at(scratch, 0);
                push(
                    buckets,
                    source.bytecode_word(TraceLayout::fall_through_pc(), row),
                    weight,
                );
                push(
                    &mut buckets[WORD..],
                    source.bytecode_word(TraceLayout::pc_plus_imm(), row),
                    weight,
                );
            }
        }
        for (i, support) in counts.iter().enumerate() {
            for (cycle, count) in support.entries_in(start..start + low.len()) {
                let selector = packed.read(fields.variant(), view.digits()[cycle]) as usize;
                variant.at(scratch, selector)[5 * WORD + COUNT_OFFSET + i] +=
                    count * (low[cycle - start] * hi);
            }
        }
        Ok::<_, KernelError<F128>>(())
    })?;
    let scratch = pool.merge().map_err(KernelError::backend)?;
    let mut folds: Vec<_> = [
        (Router::Variant, variant),
        (Router::Shift, shift),
        (Router::Memory, memory),
        (Router::Compare, compare),
        (Router::Branch, branch),
    ]
    .into_par_iter()
    .map(|(router, bank)| bank.read(&scratch, &shapes[router.index()], router, layout))
    .collect();
    let scattered;
    let rows = if local_rows {
        &scratch[..source.bytecode_rows()]
    } else {
        scattered =
            row_weights(&plan, RowWeight::Eq(point)).map_err(BinaryJoltKernelError::from)?;
        &scattered[..]
    };
    let index = Router::Variant.index();
    add_bytecode_fold(source, rows, &shapes[index], &mut folds[index])?;
    if configuration.ap() {
        let index = Router::Branch.index();
        add_exit_fold(
            witness.bytecode.rows(),
            rows,
            &shapes[index],
            &mut folds[index],
        )?;
    }
    Ok(folds)
}

// keep: (c) The packed selectors and histogram readout must reproduce every generic fold entry.
#[cfg(all(test, feature = "test-utils"))]
#[test]
fn packed_matches_shared_fold() -> Result<(), Box<dyn Error>> {
    use crate::witness_fixtures::support::{narrow, program_fixture, PROGRAMS};
    for program in PROGRAMS {
        let (_, _, witness) = program_fixture(program, 6);
        let replay = narrow(&witness);
        let mut session = BinaryProofState::for_witness(replay)?;
        let shapes = session.router_shapes();
        let point = [2, 3, 5, 7, 11, 13].map(F128::from_raw);
        let actual = packed_fold(&mut session, replay.plane_view(), &shapes, &point)?;
        session.share_fold(replay.plane_view(), &point)?;
        let expected = session.take_fold(&point)?;
        for (left, right) in actual.iter().zip(expected.folds) {
            assert_eq!(left.len(), right.len());
            assert_eq!(
                left.iter().zip(right).position(|(a, b)| *a != b),
                None,
                "{program:?}"
            );
        }
    }
    Ok(())
}

// keep: (c) Both memory shapes must match the generic folds across block and bytecode boundaries.
#[cfg(test)]
#[test]
fn packed_zicclsm_matches_shared_fold() -> Result<(), Box<dyn Error>> {
    use crate::key::StaticBytecode;
    use crate::plane::{BinaryJoltWitness, TraceRef, WitnessTrace};
    use binary_jolt_arith::{Bytecode, Configuration};
    use binary_jolt_isa::decode_instruction;
    use binary_jolt_kernels::router::cycle::CycleSupport;
    use binary_jolt_verifier::public::routes::RouteTensors;
    use std::sync::Arc;

    let config = Configuration::ALL_ON;
    let layout = Layout::new_with_configuration(17, 5, 0, config)?;
    let decode =
        |word, row: u64| decode_instruction(word, 4 * row, false, &config.source_profile());
    let code = Bytecode::preprocess(
        &[
            decode(0x0070_3183, 0)?,       // ld x3, 7(x0)
            decode(0x0030_33a3, 1)?,       // sd x3, 7(x0)
            decode(0x0031_91b3, 2)?,       // sll x3, x3, x3
            decode(0x0070_3003, 1 << 16)?, // ld x0, 7(x0)
        ],
        &layout,
    )?
    .with_continuations()?;
    let pad = code.pad_index().ok_or("missing padding row")? as u64;
    let mut bits = vec![[0; 4]; 8192];
    for (cycle, row, pos) in [
        (0, 0, 0),
        (1, 2, 63),
        (4095, 1, 7),
        (4096, 0, 7),
        (8191, 1 << 16, 7),
    ] {
        layout.write_bytecode_index(&mut bits[cycle], row)?;
        layout.write_pos(&mut bits[cycle], pos)?;
        if row != 2 {
            layout.write_ram_index(&mut bits[cycle], 31)?;
        }
        bits[cycle][0] = u64::MAX - cycle as u64;
    }
    for row in &mut bits[4097..8191] {
        layout.write_bytecode_index(row, pad)?;
    }
    let witness = BinaryJoltWitness::from_bits(
        layout,
        StaticBytecode::new(Arc::new(code))?,
        bits.into(),
        vec![(31, 0x8765_4321)],
        0,
    )?;
    let WitnessTrace::Narrow(trace) = &witness.trace else {
        return Err("expected narrow trace".into());
    };
    let replay = TraceRef::new(witness.view(), trace);
    let point = std::array::from_fn::<_, 13, _>(|i| F128::from_raw(2 + i as u128));
    let one = F128::from_raw(1);
    for loads in [vec![], vec![(4096, one), (8191, one)]] {
        let load = !loads.is_empty();
        let routes = RouteTensors::lane(witness.layout(), load)?;
        let mut session = BinaryProofState::new(replay, &routes, None)?;
        session.straddle_counts = Arc::new([
            CycleSupport::from_entries(loads)?,
            CycleSupport::from_entries(vec![(4095, one)])?,
        ]);
        let shapes = session.router_shapes();
        assert!(shapes[Router::Memory.index()].sources().len() > 2);
        let actual = packed_fold(&mut session, witness.view(), &shapes, &point)?;
        session.share_fold(witness.view(), &point)?;
        let expected = session.take_fold(&point)?;
        assert!(actual == expected.folds, "straddling load source: {load}");
    }
    Ok(())
}
