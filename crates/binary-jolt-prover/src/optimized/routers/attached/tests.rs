#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "fixed native fixtures and typed endpoint-map assertions"
)]

use super::{ReadEndpoint, ReadExtraction};
use crate::bitz::bridge::native::NativeColumns;
use crate::bitz::bridge::sources::{
    ColumnValues, NativeKind, ReadColumn, ReadColumns, SourceColumn,
};
use crate::witness_fixtures::support;
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_verifier::bitz::bridge::claims::SourceId;
use binary_jolt_verifier::bitz::bridge::reads::Read;
use binary_jolt_verifier::points::{equality_table, WordLift};
use jolt_field::F128;
use std::sync::Arc;

// keep: (b) reflected operands must retain all 64 bits and vanish on absent cycles
#[test]
fn reflected_tiles_match_direct_word_lifts() {
    use super::{CycleCompletion, RegisterCycleTerms};
    use crate::plane::{PrecompileCycles, WitnessTrace};
    use crate::state::BinaryProofState;
    use binary_jolt_isa::GfPairWords;
    use binary_jolt_kernels::router::cycle::SparseCycleColumn;

    let (_, _, mut witness) = support::counting_loop_at(8);
    let mut state = BinaryProofState::for_witness(support::narrow(&witness)).unwrap();
    let prepared = state.prepare_source().unwrap();
    let shapes = state.router_shapes();
    let cycles = witness.cycle_count();
    let log_t = cycles.ilog2() as usize;
    let ids = [SourceId::Rs1Hi, SourceId::Rs2Hi, SourceId::RdPreHi];
    for (stride, zero) in [(1, false), (31, false), (3, true)] {
        let mut replay = PrecompileCycles::default();
        let mut words = vec![[0; 3]; cycles];
        for cycle in (0..cycles).step_by(stride) {
            let value = if zero {
                0
            } else {
                ((cycle as u64) << 8) | 2 | (1 << 63)
            };
            let row = [value, value ^ (value >> 1), value ^ (value >> 2)];
            words[cycle] = row;
            replay.record_gf_words(GfPairWords {
                cycle: cycle as u64,
                rs1_hi: row[0],
                rs2_hi: row[1],
                rd_hi_pre: row[2],
                rd_hi_post: 0,
            });
        }
        let slot = match &mut witness.trace {
            WitnessTrace::Narrow(w) => &mut w.precompile_cycles,
            WitnessTrace::Wide(w) => &mut w.precompile_cycles,
        };
        *slot = Some(Arc::new(replay));
        let sources = NativeColumns::new(&witness, log_t, &ids, &[])
            .unwrap()
            .sources;
        let (shared, _) = sources[0].values.reflected().unwrap();
        for (field, column) in sources.iter().enumerate() {
            assert!(Arc::ptr_eq(shared, column.values.reflected().unwrap().0));
            for (cycle, row) in words.iter().enumerate() {
                assert_eq!(column.values.word(cycle), row[field]);
            }
        }
        for bit in [Some(1_u64), Some(63), None] {
            let mut x = vec![F128::from_raw(11); shapes[0].slots()];
            for (digit, coordinate) in x[..6].iter_mut().enumerate() {
                let value = bit.map_or(13 + digit as u64, |bit| (bit >> digit) & 1);
                *coordinate = F128::from_raw(u128::from(value));
            }
            let direct = WordLift::new(&x[..6]).unwrap();
            let request = |columns| RegisterCycleTerms {
                columns,
                weights: ids
                    .iter()
                    .map(|_| SparseCycleColumn::new(log_t, vec![]).unwrap())
                    .collect(),
                reads: ReadColumns::default(),
                completion: Arc::new(CycleCompletion::default()),
                r_bit: x[..6].to_vec(),
                extra_weights: None,
                projection: None,
            };
            let sparse = ids
                .iter()
                .enumerate()
                .map(|(field, &source)| SourceColumn {
                    source,
                    values: ColumnValues::sparse(
                        cycles,
                        words
                            .iter()
                            .enumerate()
                            .map(|(cycle, row)| (cycle, row[field]))
                            .collect(),
                    ),
                })
                .collect();
            let banks = request(sparse).banks(&prepared, &x, log_t).unwrap();
            let point = vec![F128::from_raw(37); log_t];
            let equality = equality_table(&point).unwrap();
            let lifted = super::lift(
                Some(request(sources.clone())),
                None,
                &prepared,
                (&shapes, &x),
                log_t,
            )
            .unwrap();
            let tables = lifted.source.materialize_tables();
            assert_eq!(tables.len(), shapes.len() + ids.len());
            for (field, sparse) in banks.sources.into_iter().enumerate() {
                let table = &tables[shapes.len() + field];
                for (cycle, row) in words.iter().enumerate() {
                    assert_eq!(table[cycle], direct.evaluate(row[field]));
                }
                let mut column = sparse.unwrap();
                for &coordinate in &point {
                    column.bind(coordinate).unwrap();
                }
                let expected: F128 = table
                    .iter()
                    .zip(&equality)
                    .map(|(&word, &eq)| word * eq)
                    .sum();
                assert_eq!(column.value().unwrap(), expected);
                assert_eq!(sources[field].values.retained_bytes(), 0);
            }
        }
    }
}

#[test]
fn folded_bit_reads_keep_repeated_wire_order_without_functional_work() {
    let (_, _, witness) = support::counting_loop();
    let jalr = Read::Column(witness.layout().jalr_low_bit());
    let keys = Read::Column(witness.layout().keys_differ());
    let columns = NativeColumns::new(
        &witness,
        witness.cycle_count().ilog2() as usize,
        &[SourceId::KeysDiffer, SourceId::JalrLowBit],
        &[jalr, Read::Inc, keys, jalr, keys],
    )
    .unwrap();
    let reads = ReadExtraction::new(
        columns.reads,
        &columns.sources,
        support::narrow(&witness).view(),
    )
    .unwrap();
    assert_eq!(reads.columns.len(), 1);
    assert_eq!(reads.columns[0].read, Read::Inc);
    assert_eq!(
        reads.endpoints,
        vec![
            ReadEndpoint::Folded(1),
            ReadEndpoint::Functional(0),
            ReadEndpoint::Folded(0),
            ReadEndpoint::Folded(1),
            ReadEndpoint::Folded(0),
        ]
    );
    let keys = F128::from_raw(13);
    let jalr = F128::from_raw(17);
    let inc = F128::from_raw(19);
    assert_eq!(
        reads.output(&[keys, jalr], &[inc], &[]).unwrap(),
        vec![jalr, inc, keys, jalr, keys]
    );
    assert!(reads.output(&[keys], &[inc], &[]).is_err());
}

#[test]
fn independent_bit_reads_and_word_labelled_bits_are_not_aliases() {
    let (_, _, witness) = support::counting_loop();
    let jalr = Read::Column(witness.layout().jalr_low_bit());
    let keys = Read::Column(witness.layout().keys_differ());
    let native = NativeColumns::new(
        &witness,
        witness.cycle_count().ilog2() as usize,
        &[SourceId::JalrLowBit, SourceId::KeysDiffer],
        &[jalr, keys],
    )
    .unwrap();
    let mut independent = ReadColumns {
        columns: native
            .reads
            .columns
            .iter()
            .map(|column| ReadColumn {
                read: column.read,
                values: (0..witness.cycle_count())
                    .map(|cycle| column.values.word(cycle))
                    .collect(),
            })
            .collect(),
        order: vec![1, 0, 1],
    };
    independent.columns[0].values[0] ^= 1;
    let reads = ReadExtraction::new(
        independent,
        &native.sources,
        support::narrow(&witness).view(),
    )
    .unwrap();
    assert_eq!(reads.columns.len(), 2);
    assert_eq!(
        reads.endpoints,
        vec![
            ReadEndpoint::Functional(1),
            ReadEndpoint::Functional(0),
            ReadEndpoint::Functional(1),
        ]
    );
    let first = F128::from_raw(23);
    let second = F128::from_raw(29);
    assert_eq!(
        reads.output(&[], &[first, second], &[]).unwrap(),
        vec![second, first, second]
    );

    let labelled_word = SourceColumn {
        source: SourceId::Rs1Value,
        values: native.sources[0].values.clone(),
    };
    let reads = ReadExtraction::new(
        ReadColumns {
            columns: vec![native.reads.columns[0].clone()],
            order: vec![0],
        },
        &[labelled_word],
        support::narrow(&witness).view(),
    )
    .unwrap();
    assert_eq!(reads.columns.len(), 1);
    assert_eq!(reads.endpoints, vec![ReadEndpoint::Functional(0)]);
    assert!(ReadExtraction::new(
        ReadColumns {
            columns: Vec::new(),
            order: vec![0],
        },
        &[],
        support::narrow(&witness).view(),
    )
    .is_err());
}

#[test]
fn exact_increment_recovery_matches_the_defining_sum_at_multiple_points() {
    let (_, _, witness) = support::counting_loop();
    let cycles = witness.cycle_count();
    let log_t = cycles.ilog2() as usize;
    let relation = SourceId::RdOut.affine().unwrap();
    let native = NativeColumns::new(
        &witness,
        log_t,
        &[SourceId::RdOut, relation.native()],
        &[Read::Inc, Read::Inc],
    )
    .unwrap();
    let reads = ReadExtraction::new(
        native.reads,
        &native.sources,
        support::narrow(&witness).view(),
    )
    .unwrap();
    assert_eq!(reads.columns, []);
    for seed in [0, 0x1234_5678_9abc_def0u128] {
        let bit_point: Vec<_> = (0..6).map(|bit| F128::from_raw(seed + bit)).collect();
        let lift = WordLift::new(&bit_point).unwrap();
        let point: Vec<_> = (0..log_t)
            .map(|bit| F128::from_raw(seed ^ (bit as u128 + 19)))
            .collect();
        let equality = equality_table(&point).unwrap();
        let endpoint = |values: &ColumnValues| -> F128 {
            equality
                .iter()
                .enumerate()
                .map(|(cycle, &weight)| weight * lift.evaluate(values.word(cycle)))
                .sum()
        };
        let folded: Vec<_> = native
            .sources
            .iter()
            .map(|source| endpoint(&source.values))
            .collect();
        let original = NativeColumns::new(&witness, log_t, &[], &[Read::Inc]).unwrap();
        let expected = endpoint(&original.reads.columns[0].values);
        let pre = [(
            NativeKind::source_word(relation.native()).unwrap(),
            folded[1],
        )];
        assert_eq!(
            reads.output(&folded, &[], &pre).unwrap(),
            [expected, expected]
        );
        assert!(reads.output(&folded, &[], &[]).is_err());
        assert!(reads.output(&[], &[], &pre).is_err());
    }
}

#[test]
fn increment_recovery_rejects_supplied_cached_mutated_and_foreign_projections() {
    let (_, _, witness) = support::counting_loop();
    let (_, _, foreign) = support::counting_loop();
    let cycles = witness.cycle_count();
    let log_t = cycles.ilog2() as usize;
    let native = NativeColumns::new(&witness, log_t, &[SourceId::RdOut], &[Read::Inc]).unwrap();
    let other = NativeColumns::new(&foreign, log_t, &[SourceId::RdOut], &[Read::Inc]).unwrap();
    let trace = support::narrow(&witness).view();
    for change_read in [false, true] {
        for mutation in 0..4 {
            let native =
                NativeColumns::new(&witness, log_t, &[SourceId::RdOut], &[Read::Inc]).unwrap();
            let mut source = native.sources[0].clone();
            let mut read = native.reads.columns[0].clone();
            let values = if change_read {
                &mut read.values
            } else {
                &mut source.values
            };
            match mutation {
                0 => *values = (0..cycles).map(|cycle| values.word(cycle)).collect(),
                1 => {
                    let _ = values.to_vec();
                }
                2 => values[0] ^= 1,
                3 => {
                    *values = if change_read {
                        other.reads.columns[0].values.clone()
                    } else {
                        other.sources[0].values.clone()
                    }
                }
                _ => unreachable!(),
            }
            let plan = ReadExtraction::new(
                ReadColumns {
                    columns: vec![read],
                    order: vec![0, 0],
                },
                &[source],
                trace,
            )
            .unwrap();
            assert_eq!(plan.columns.len(), 1);
            assert_eq!(
                plan.endpoints,
                [ReadEndpoint::Functional(0), ReadEndpoint::Functional(0)]
            );
        }
    }
    let current = Arc::new(witness);
    let wrong = ReadColumn {
        read: Read::Inc,
        values: ColumnValues::native(&current, cycles, NativeKind::Word(TraceLayout::inc_word())),
    };
    let plan = ReadExtraction::new(
        ReadColumns {
            columns: vec![wrong],
            order: vec![0],
        },
        &native.sources,
        support::narrow(&current).view(),
    )
    .unwrap();
    assert_eq!(plan.columns.len(), 1);
    let wrong_source = SourceColumn {
        source: SourceId::RdOut,
        values: ColumnValues::native(
            &current,
            cycles,
            NativeKind::Word(TraceLayout::rd_pre_value()),
        ),
    };
    let plan = ReadExtraction::new(
        ReadColumns {
            columns: native.reads.columns.clone(),
            order: vec![0],
        },
        &[wrong_source],
        support::narrow(&current).view(),
    )
    .unwrap();
    assert_eq!(plan.columns.len(), 1);
}

#[cfg(not(target_os = "zkvm"))]
mod ported {
    use super::super::{CycleCompletion, RegisterCycleTerms};
    use super::*;
    use crate::bitz::bridge::sources::Fetched;
    use crate::continuation::assemble_port_fixture;
    use crate::plane::BinaryJoltWitness;
    use crate::public_tables::fetched_imm;
    use crate::state::BinaryProofState;
    use crate::witness_fixtures::asm;
    use binary_jolt_arith::{
        Addon, Configuration, Layout, PortBytecode, PortFixture, TraceExponent,
    };
    use binary_jolt_isa::{decode_elf, BigintFlavour, DecodeMode, ImageWords, PortCycle};
    use binary_jolt_kernels::router::cycle::{RoutersCycleCore, SparseCycleColumn};
    use binary_jolt_trace::Execution;
    use binary_jolt_tracer::SourceTracerBackend;
    use binary_jolt_verifier::points::lift;
    use binary_jolt_verifier::statement::Statement;
    use common::jolt_device::{MemoryConfig, MemoryLayout};
    use common::protected_words::ProtectedWords;
    use jolt_program::execution::{JoltProgram, TraceInputs};
    use jolt_sumcheck::{GroupMemberInput, GroupedRounds};
    use std::sync::atomic::Ordering;
    use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

    /// One chunk of `2^log_t` cycles of a ported INVMOD call: the port bytecode
    /// lowers the call to an ADVICE row whose immediate is its advice code.
    fn traced_invmod(log_t: u8) -> (BinaryJoltWitness, Vec<PortCycle>) {
        let call = BigintFlavour::from_slot(0, true).unwrap();
        let words = [
            asm::auipc(12, 0),
            asm::addi(12, 12, 0x60),
            asm::addi(10, 12, 0x7f0),
            asm::addi(11, 10, 0x100),
            asm::addi(5, 0, 1),
            asm::sd(10, 5, 0),
            call.word(),
            asm::jolt_success(),
        ];
        let fixture = PortFixture::new(Configuration::RV64I.with(Addon::Xbigint)).unwrap();
        let profile = fixture.configuration().source_profile();
        let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
        let program = decode_elf(&elf, &profile).unwrap();
        let config = MemoryConfig {
            max_untrusted_advice_size: 0,
            heap_size: 0x2100,
            program_size: Some(0x1118),
            ..MemoryConfig::default()
        };
        let memory = MemoryLayout::try_new(&config).unwrap();
        let lowest = memory.get_lowest_address();
        let layout = Layout::new_with_configuration(4, 6, lowest, fixture.configuration()).unwrap();
        let image = ImageWords::image_words(&program, lowest).unwrap();
        let bytecode = PortBytecode::preprocess(&program.instructions, &layout, fixture).unwrap();
        let pc = program.entry_address;
        let domain = memory.max_ram_k().unwrap() as u64;
        let protected = ProtectedWords::new(&memory, pc, bytecode.extent(), domain).unwrap();
        let output = Execution::trace_ports_with_straddles(
            &SourceTracerBackend::for_bytecode(bytecode.bytecode(), DecodeMode::Strict)
                .with_protected_words(protected),
            &JoltProgram::from_elf_bytes_with_profile(elf, profile.program_isa()),
            TraceInputs::new(vec![], vec![], vec![], config),
            fixture.decoder(),
            bytecode.bytecode(),
            &image,
            pc,
        )
        .unwrap();
        let statement = Statement {
            device: output.device,
            continuation: None,
        };
        let (execution, ports, _) = output.trace;
        let facts = &execution.facts[..execution.source_rows];
        let chunks = assemble_port_fixture(
            &bytecode,
            &statement,
            TraceExponent::try_from(u64::from(log_t)).unwrap(),
            pc,
            &image,
            facts,
            &ports,
            &[],
            &[facts.len()],
            None,
        );
        let [(_, witness, _)]: [_; 1] = chunks.unwrap().try_into().ok().unwrap();
        (witness, ports)
    }

    // keep: (c) on a ported INVMOD call the Advice and Imm extras share one row fetch per evaluated cycle, the materializing sweep evaluates every cycle, and their endpoints carry the call's Advice bit and advice code
    #[test]
    fn advice_and_imm_share_one_row_fetch_per_cycle() {
        // The port configuration has no lane routes, so a same-length RV64I run
        // carries the router state; both lifted columns read the INVMOD witness.
        let (_, _, carrier) = support::counting_loop_at(10);
        let (witness, ports) = traced_invmod(10);
        let witness = Arc::new(witness);
        let mut state = BinaryProofState::for_witness(support::narrow(&carrier)).unwrap();
        let prepared = state.prepare_source().unwrap();
        let shapes = state.router_shapes();
        let cycles = carrier.cycle_count();
        assert_eq!(witness.cycle_count(), cycles);
        let log_t = cycles.ilog2() as usize;
        let x: Vec<_> = (0..shapes[0].slots())
            .map(|slot| F128::from_raw(19 + slot as u128))
            .collect();
        let r_cycle: Vec<_> = (0..log_t).map(|i| F128::from_raw(59 + i as u128)).collect();
        let challenges: Vec<_> = (0..log_t).map(|i| F128::from_raw(97 + i as u128)).collect();
        let fields = [
            (SourceId::Advice, Fetched::Advice),
            (SourceId::Imm, Fetched::Imm),
        ];
        let completion = Arc::new(CycleCompletion::default());
        let request = RegisterCycleTerms {
            columns: (fields.iter())
                .map(|&(source, field)| SourceColumn {
                    source,
                    values: ColumnValues::native(&witness, cycles, NativeKind::Fetched(field)),
                })
                .collect(),
            weights: (fields.iter().zip(5..))
                .map(|(_, seed)| {
                    let entries = ports.iter().map(|call| (call.cycle, F128::from_raw(seed)));
                    SparseCycleColumn::new(log_t, entries.collect()).unwrap()
                })
                .collect(),
            reads: ReadColumns::default(),
            completion: Arc::clone(&completion),
            r_bit: x[..6].to_vec(),
            extra_weights: None,
            projection: None,
        };

        let counts = witness.id.fetch_counts();
        let before = (
            counts.rows.load(Ordering::Relaxed),
            counts.cells.load(Ordering::Relaxed),
        );
        let lifted =
            super::super::lift(Some(request), None, &prepared, (&shapes, &x), log_t).unwrap();
        let selectors = state.source.take_selector_group().unwrap();
        let mut cpu =
            RoutersCycleCore::new_deferred(selectors, &shapes, &r_cycle, &x, lifted.source)
                .unwrap()
                .with_attachments(lifted.terms.unwrap())
                .unwrap();
        let members: Vec<_> = (0..cpu.members().len())
            .map(|slot| GroupMemberInput {
                slot,
                coefficient: F128::from_raw(211 + slot as u128),
                input_claim: F128::from_raw(223 + slot as u128),
            })
            .collect();
        cpu.configure(&members).unwrap();
        let mut claim = F128::from_raw(257);
        for round in 0..log_t {
            let bind = round.checked_sub(1).map(|previous| challenges[previous]);
            claim = cpu
                .prove_round(bind, round, claim)
                .unwrap()
                .evaluate(challenges[round]);
        }
        cpu.finish_rounds(challenges[log_t - 1]).unwrap();
        let fetches = counts.rows.load(Ordering::Relaxed) - before.0;
        let cells = counts.cells.load(Ordering::Relaxed) - before.1;
        // The materializing sweep fetches every cycle. The one port call
        // weights a single tile, so the two preview sweeps fetch only that
        // tile each, not the 2 · cycles that sweeping every tile would.
        assert!(cycles < fetches && fetches < 2 * cycles, "{fetches}");
        assert_eq!(2 * fetches, cells);

        let equality = equality_table(&challenges).unwrap();
        let view = witness.view();
        let [call] = <&[PortCycle; 1]>::try_from(ports.as_slice()).unwrap();
        assert_eq!(
            fetched_imm(view, call.cycle).unwrap(),
            u64::from(call.call.advice_code())
        );
        let advice = equality[call.cycle] * SourceId::Advice.embed_scalar(1);
        let imm = (0..cycles)
            .map(|cycle| {
                equality[cycle] * lift(fetched_imm(view, cycle).unwrap(), &x[..6]).unwrap()
            })
            .sum::<F128>();
        assert_eq!(completion.sources().unwrap(), [advice, imm]);
    }
}
