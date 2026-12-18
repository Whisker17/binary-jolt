//! Disjoint integer record buckets for authoritative replay.

use super::{BinaryJoltProverError, ReplayState};
use crate::integer::{IntegerRecords, OPCODES};
use crate::plane::{BinaryJoltWitness, DigitWord, PrecompileCycles, Witness, WitnessTrace};
use binary_jolt_arith::{Variant, LOG_T_MAX};
use binary_jolt_kernels::source::trace::TraceView;
use std::sync::Arc;

pub(in crate::plane) type RetainedIntegerRecords = Option<Arc<IntegerRecords>>;

pub(super) struct ReplayOutput {
    pub stall_start: Option<usize>,
    pub counts: [u64; Variant::SELECTOR_ROWS],
    pub integer_records: RetainedIntegerRecords,
    pub precompile_cycles: Arc<PrecompileCycles>,
}

#[derive(Default)]
pub(super) struct Bucket<'a> {
    pub count: usize,
    cycles: &'a mut [u32],
    words: &'a mut [u64],
}

impl Bucket<'_> {
    #[inline]
    pub fn push(&mut self, cycle: usize, word: u64) -> Result<(), BinaryJoltProverError> {
        const { assert!(LOG_T_MAX <= 32) };
        let Some((c, w)) = self
            .cycles
            .split_off_first_mut()
            .zip(self.words.split_off_first_mut())
        else {
            return Err(BinaryJoltProverError::OutputLayoutMismatch);
        };
        *c = cycle as u32;
        *w = word;
        Ok(())
    }

    pub fn is_empty(&self) -> bool {
        self.cycles.is_empty()
    }
}

pub(super) type AdviceBuckets<'a> = [Bucket<'a>; OPCODES];

#[derive(Default)]
pub(super) struct Advice {
    starts: [usize; OPCODES + 1],
    cycles: Vec<u32>,
    words: Vec<u64>,
}

impl Advice {
    // Each class is in cycle order because the summaries count records
    // before we split the final arrays in chunk order.
    pub fn partition<'a>(&'a mut self, chunks: &mut [ReplayState<'a>]) {
        for class in 0..OPCODES {
            let n: usize = chunks.iter().map(|s| s.integer_advice[class].count).sum();
            self.starts[class + 1] = self.starts[class] + n;
        }
        self.cycles = vec![0; self.starts[OPCODES]];
        self.words = vec![0; self.starts[OPCODES]];
        let (mut cycles, mut words) = (self.cycles.as_mut_slice(), self.words.as_mut_slice());
        for class in 0..OPCODES {
            for chunk in &mut *chunks {
                let bucket = &mut chunk.integer_advice[class];
                (bucket.cycles, cycles) = cycles.split_at_mut(bucket.count);
                (bucket.words, words) = words.split_at_mut(bucket.count);
            }
        }
    }

    pub fn finish(self) -> Arc<IntegerRecords> {
        Arc::new(IntegerRecords::from_bucketed(
            self.starts,
            self.cycles,
            self.words,
        ))
    }
}

impl BinaryJoltWitness {
    /// Shared opcode buckets for a generated trace with M enabled, including
    /// empty buckets when it executes no M instructions. Taking the records clears them.
    pub fn integer_records(&self) -> Option<&Arc<IntegerRecords>> {
        match &self.trace {
            WitnessTrace::Narrow(trace) => trace.integer_records.as_ref(),
            WitnessTrace::Wide(trace) => trace.integer_records.as_ref(),
        }
    }

    pub(crate) fn take_integer_records(&mut self) -> RetainedIntegerRecords {
        match &mut self.trace {
            WitnessTrace::Narrow(trace) => trace.integer_records.take(),
            WitnessTrace::Wide(trace) => trace.integer_records.take(),
        }
    }
}

impl<D: DigitWord> Witness<D> {
    pub(in crate::plane) fn without_integer_records(trace: TraceView<D>) -> Self {
        Self {
            trace: Arc::new(trace),
            integer_records: None,
            precompile_cycles: None,
            replay_constant_tail: None,
        }
    }
}

#[cfg(all(test, feature = "test-utils"))]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "literal replay fixtures fail their tests"
)]
mod tests {
    use super::*;
    use crate::key::StaticBytecode;
    use binary_jolt_arith::integer::MOpcode;
    use binary_jolt_arith::{
        Addon, BitsBuilder, Bytecode, Configuration, CycleFacts, Layout, LoweringInstruction, Mode,
    };
    use binary_jolt_isa::{decode_instruction, BinaryJoltExtension, Profile};
    use rayon::ThreadPoolBuilder;

    const RV64IM: Profile = Profile::RV64I.with(BinaryJoltExtension::M);

    #[test]
    fn family_positions_follow_chunk_order_and_survive_supplied_bits_replay() {
        let configuration = Configuration::RV64I.with(Addon::Xgf128).with(Addon::Zbc);
        let layout = Layout::new_with_configuration(11, 5, 0, configuration).unwrap();
        let stall = decode_instruction(0x0000_006f, 8, false, &RV64IM).unwrap();
        let bytecode = Bytecode::preprocess_descriptors(
            &[
                LoweringInstruction::Family {
                    pc: 0,
                    mode: Mode::Gf(0),
                    rs1: 2,
                    rs2: 4,
                    rd: 6,
                },
                LoweringInstruction::Family {
                    pc: 4,
                    mode: Mode::Cl(1),
                    rs1: 2,
                    rs2: 4,
                    rd: 6,
                },
                LoweringInstruction::Source(stall),
            ],
            &layout,
        )
        .unwrap();
        let pairs: Vec<_> = bytecode
            .rows()
            .iter()
            .enumerate()
            .filter_map(|(index, row)| (row.mode == Some(Mode::Gf(0))).then_some(index as u32))
            .collect();
        assert_eq!(pairs.len(), 1);
        let mut facts = vec![
            CycleFacts {
                bytecode_index: bytecode.index_of_pc(8).unwrap() as u32,
                next_pc: 8,
                ..CycleFacts::default()
            };
            8192
        ];
        for cycle in [4095, 4096, 8190, 8191] {
            facts[cycle].bytecode_index = pairs[0];
        }
        facts[4000].bytecode_index = bytecode.index_of_pc(4).unwrap() as u32;
        for threads in [1, 4] {
            let pool = ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let witness = pool.install(|| {
                BinaryJoltWitness::from_facts(
                    layout.clone(),
                    StaticBytecode::new(bytecode.clone()).unwrap(),
                    &facts,
                    Vec::new(),
                )
                .unwrap()
            });
            let retained = witness.view().precompile_cycles().unwrap();
            assert_eq!(retained.gf(), [(4095, 0), (4096, 0), (8190, 0), (8191, 0)]);
            assert_eq!(retained.carryless(), [(4000, 1)]);
            assert_eq!(retained.keccak_calls(), [] as [usize; 0]);
            assert_eq!(retained.keccak_lanes(), [] as [(usize, u16); 0]);
            let clone = witness.clone();
            assert!(std::ptr::eq(
                retained,
                clone.view().precompile_cycles().unwrap()
            ));
            let supplied = pool.install(|| {
                BinaryJoltWitness::from_bits(
                    layout.clone(),
                    StaticBytecode::new(bytecode.clone()).unwrap(),
                    witness.bits().clone(),
                    Vec::new(),
                    8,
                )
                .unwrap()
            });
            assert_eq!(Some(retained), supplied.view().precompile_cycles());
        }
    }

    #[test]
    fn canonical_records_preserve_bucket_order_across_replay_chunks() {
        let layout =
            Layout::new_with_configuration(2, 5, 0, Configuration::RV64I.with(Addon::M)).unwrap();
        let instructions: Vec<_> = [0x0220_81b3, 0x0000_006f]
            .into_iter()
            .enumerate()
            .map(|(i, word)| decode_instruction(word, 4 * i as u64, false, &RV64IM).unwrap())
            .collect();
        let bytecode = Bytecode::preprocess(&instructions, &layout).unwrap();
        let mul = bytecode.index_of_pc(0).unwrap() as u32;
        let native = bytecode.index_of_pc(4).unwrap() as u32;
        let positions = [0, 4095, 4096, 8191];
        let mut facts = vec![
            CycleFacts {
                bytecode_index: native,
                next_pc: 4,
                ..CycleFacts::default()
            };
            8192
        ];
        for cycle in positions {
            facts[cycle] = CycleFacts {
                bytecode_index: mul,
                rs1_value: u64::MAX,
                rs2_value: 2,
                rd_pre_value: if cycle == 0 { 0 } else { u64::MAX - 1 },
                rd_post_value: u64::MAX - 1,
                next_pc: 4,
                ..CycleFacts::default()
            };
        }
        let mut registers = vec![0; layout.configuration().register_count()];
        registers[1] = u64::MAX;
        registers[2] = 2;
        for threads in [1, 4] {
            let pool = ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let witness = pool.install(|| {
                BinaryJoltWitness::from_facts_with_registers(
                    layout.clone(),
                    StaticBytecode::new(bytecode.clone()).unwrap(),
                    &facts,
                    Vec::new(),
                    registers.clone(),
                )
                .unwrap()
            });
            // (2^64 - 1) * 2 = 2^64 + (2^64 - 2), so the missing high half is one.
            let records = witness.integer_records().unwrap();
            assert_eq!(
                records.cycles(MOpcode::MUL),
                positions.map(|cycle| cycle as u32)
            );
            assert_eq!(records.advice(MOpcode::MUL), [1; 4]);
            assert_eq!(records.len(), 4);
            for opcode in MOpcode::ALL.into_iter().filter(|&op| op != MOpcode::MUL) {
                assert_eq!(records.cycles(opcode), &[] as &[u32]);
                assert_eq!(records.advice(opcode), &[] as &[u64]);
            }
            let shared = witness.clone();
            assert!(Arc::ptr_eq(records, shared.integer_records().unwrap()));
            let supplied = BinaryJoltWitness::from_bits_with_registers(
                layout.clone(),
                StaticBytecode::new(bytecode.clone()).unwrap(),
                witness.bits().clone(),
                Vec::new(),
                4,
                registers.clone(),
            )
            .unwrap();
            assert_eq!(supplied.integer_records(), None);
        }
    }

    #[test]
    fn the_second_sheet_carries_no_second_integer_advice() {
        let layout = Layout::new_with_configuration(3, 32, 0, Configuration::RV64I.with(Addon::M))
            .unwrap()
            .with_read_address_counts(1, 7)
            .unwrap();
        assert_eq!(layout.log_sheets(), 1);
        let instruction = decode_instruction(0x0220_81b3, 0, false, &RV64IM).unwrap();
        let bytecode = Bytecode::preprocess(&[instruction], &layout).unwrap();
        let facts = CycleFacts {
            bytecode_index: bytecode.index_of_pc(0).unwrap() as u32,
            rs1_value: u64::MAX,
            rs2_value: 2,
            rd_post_value: u64::MAX - 1,
            ..CycleFacts::default()
        };
        let builder = BitsBuilder::new(&layout, &bytecode).unwrap();
        assert_eq!(
            builder
                .bits_row_with_advice(&facts, 0)
                .unwrap()
                .integer_advice,
            Some((MOpcode::MUL, 1))
        );
        assert_eq!(
            builder
                .bits_row_with_advice(&facts, 1)
                .unwrap()
                .integer_advice,
            None
        );
    }

    #[test]
    fn incremental_m_free_ingress_never_allocates_integer_records() {
        use crate::plane::IncrementalReplay;
        use std::convert::Infallible;

        let layout = Layout::new(2, 5, 0).unwrap();
        let instructions: Vec<_> = [0, 4]
            .into_iter()
            .map(|pc| decode_instruction(0x0000_006f, pc, false, &RV64IM).unwrap())
            .collect();
        let bytecode = Bytecode::preprocess(&instructions, &layout).unwrap();
        let run = || {
            let mut replay = IncrementalReplay::new(
                layout.clone(),
                StaticBytecode::new(bytecode.clone()).unwrap(),
                Vec::new(),
                1,
            )
            .unwrap();
            let mut emit = |_, _, _, _| Ok::<_, Infallible>(());
            for pc in [0, 4] {
                replay
                    .push(
                        CycleFacts {
                            bytecode_index: bytecode.index_of_pc(pc).unwrap() as u32,
                            next_pc: 4,
                            ..CycleFacts::default()
                        },
                        &mut emit,
                    )
                    .unwrap();
            }
            replay.finish(4, &mut emit).unwrap()
        };
        let witness = run();
        assert_eq!(witness.integer_records(), None);
        assert_eq!(
            witness.view().precompile_cycles(),
            Some(&PrecompileCycles::default())
        );
    }

    #[test]
    fn empty_buckets_are_retained_only_for_m_enabled_replay() {
        for configuration in [Configuration::RV64I, Configuration::RV64I.with(Addon::M)] {
            let layout = Layout::new_with_configuration(1, 5, 0, configuration).unwrap();
            let instruction = decode_instruction(0x0000_006f, 0, false, &RV64IM).unwrap();
            let bytecode = Bytecode::preprocess(&[instruction], &layout).unwrap();
            let facts = [CycleFacts {
                bytecode_index: bytecode.index_of_pc(0).unwrap() as u32,
                next_pc: 0,
                ..CycleFacts::default()
            }; 2];
            let run = || {
                BinaryJoltWitness::from_facts(
                    layout.clone(),
                    StaticBytecode::new(bytecode.clone()).unwrap(),
                    &facts,
                    Vec::new(),
                )
                .unwrap()
            };
            let scoped = run();
            assert_eq!(scoped.integer_records().is_some(), configuration.m());
            if let Some(records) = scoped.integer_records() {
                assert_eq!(records.len(), 0);
            }
        }
    }
}
