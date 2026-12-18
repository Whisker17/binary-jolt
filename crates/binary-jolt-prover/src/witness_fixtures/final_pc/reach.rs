//! Control-flow reachability under RV64I + Xgf128 with the test prover's
//! own checks bypassed. A forged cycle either keeps its
//! row valid and sends `NextPC` somewhere other than the next fetched row, so the `Next`
//! claim of batch `memory.bytecode` rejects, or breaks a row, so batch
//! `spartan.outer` rejects. The branch and fall-through row breaks set
//! `NextPC` to the next fetched row's PC; the JALR row breaks keep the halt as
//! the next fetch, so they also break fetch continuity.
use super::{
    assert_batch_rejection, forge_hole_fetch_prefix, prove_bypassed, verify_bytes, Forgery,
    FMUL128, GF128,
};
use crate::witness_fixtures::support::{asm, harness, least_bytecode, narrow, replay::State};
use binary_jolt_arith::{CycleFacts, LaneWitness, Layout, TraceExponent};
use binary_jolt_isa::{DecodeMode, INSTRUCTION_BYTES};
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    key::StaticBytecode,
    plane::BinaryJoltWitness,
    prover::{prove, ProverPreprocessing},
};
use binary_jolt_trace::{preprocess_with_configuration, trace_adapt};
use binary_jolt_verifier::{
    error::BinaryJoltVerifierError,
    program::{MachineConfig, ProgramMode},
    statement::{CheckedInputs, Statement},
    whir::WhirBits,
};
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{JoltDevice, MemoryConfig, MemoryLayout},
};
use std::sync::Arc;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

const LOG_T: u8 = 4;
const MODES: [ProgramMode; 2] = [ProgramMode::Committed, ProgramMode::Public];
/// Offset beyond the text used to probe a former expansion PC.
const M: u64 = 1;

fn pc(word: usize) -> u64 {
    RAM_START_ADDRESS + 4 * word as u64
}

/// Jump over three field instructions so Xgf128 has zero occupancy.
fn program(body: &[u32]) -> Vec<u32> {
    let mut words = vec![asm::jal(0, 16), FMUL128, FMUL128, FMUL128];
    words.extend_from_slice(body);
    words
}

struct Case {
    statement: Statement,
    preprocessing: ProverPreprocessing<WhirBits>,
    witness: BinaryJoltWitness,
    /// The cycle that fetches the forged word.
    cycle: usize,
    /// `E`, the PC after the last text row.
    e: u64,
    /// The PC the cycle after the forged one fetches.
    resume: u64,
}

/// Runs `words` with the independent interpreter. The cycle that reaches word
/// `forged` records `facts(registers)` instead of stepping, and execution
/// resumes at word `resume`, a `jolt.success`, for the rest of the `2^t`
/// cycles.
fn case(
    words: &[u32],
    forged: usize,
    resume: usize,
    mode: ProgramMode,
    facts: impl Fn(&[u64; 32]) -> CycleFacts,
) -> Case {
    let configuration = GF128;
    let program: Vec<_> = words
        .iter()
        .enumerate()
        .map(|(i, word)| (pc(i), *word))
        .collect();
    let image_end = 4 + words.len().div_ceil(2);
    let a = configuration
        .min_log_ram()
        .max(image_end.next_power_of_two().trailing_zeros() as usize);
    let natural = 5_usize.max(image_end.next_power_of_two().trailing_zeros() as usize);
    let memory_layout = MemoryLayout::try_new(&MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 0,
        heap_size: if a > natural { 8 << a } else { 0 },
        program_size: Some((words.len() as u64 * INSTRUCTION_BYTES).next_multiple_of(8)),
    })
    .unwrap();
    let (layout, bytecode) = least_bytecode(
        &program,
        a,
        memory_layout.get_lowest_address(),
        configuration,
    );
    assert_eq!(bytecode.extent(), words.len() as u64);
    let e = pc(words.len());
    assert_eq!(bytecode.decoded_rows().len(), words.len());
    assert_eq!(bytecode.index_of_pc(e + 4 * M + 1), None);
    let bytecode = Arc::new(bytecode);
    let statement = Statement {
        continuation: None,
        device: JoltDevice {
            memory_layout,
            ..JoltDevice::default()
        },
    };
    let image: Vec<_> = words
        .chunks(2)
        .enumerate()
        .map(|(i, pair)| {
            let value = u64::from(pair[0]) | (u64::from(pair.get(1).copied().unwrap_or(0)) << 32);
            (4 + i as u64, value)
        })
        .collect();
    let preprocessing = ProverPreprocessing::new(
        Arc::clone(&bytecode),
        image,
        MachineConfig {
            program: mode,
            ..MachineConfig::default()
        },
        (),
        RAM_START_ADDRESS,
    )
    .unwrap();
    let checked = CheckedInputs::of_statement(
        &preprocessing,
        &statement,
        TraceExponent::literal::<LOG_T>(),
        a as u8,
        pc(resume),
    )
    .unwrap();
    let initial_ram = preprocessing.initial_ram(&checked);
    let mut initial = State::new(RAM_START_ADDRESS);
    for &(index, value) in &initial_ram {
        initial.set_ram_word(index, value);
    }
    let mut machine = harness::machine(&program, &layout, &initial);
    let mut cycle = None;
    let facts: Vec<_> = (0..1_usize << LOG_T)
        .map(|j| {
            if machine.pc() == pc(forged) && cycle.is_none() {
                cycle = Some(j);
                let forged_facts = CycleFacts {
                    bytecode_index: forged as u32,
                    ..facts(machine.registers())
                };
                // The forged cycle changes no register or RAM word; the
                // interpreter resumes from the same state at `resume`.
                let mut state = State::new(pc(resume));
                state.registers = *machine.registers();
                for index in 0..1_u64 << a {
                    state.set_ram_word(index, machine.ram_word(index).unwrap());
                }
                machine = harness::machine(&program, &layout, &state);
                return forged_facts;
            }
            let record = machine.step().unwrap();
            harness::facts(&record, bytecode.index_of_pc(record.pc).unwrap())
        })
        .collect();
    let witness = BinaryJoltWitness::from_facts(
        layout,
        StaticBytecode::new(bytecode).unwrap(),
        &facts,
        initial_ram,
    )
    .unwrap();
    assert_eq!(witness.final_pc, pc(resume));
    Case {
        statement,
        preprocessing,
        witness,
        cycle: cycle.unwrap(),
        e,
        resume: pc(resume),
    }
}

impl Case {
    /// Sets the forged cycle's `NextPC` and, when given, its `JalrLowBit`.
    fn forge(&mut self, next_pc: u64, jalr_low_bit: Option<bool>) {
        set_next_pc(&mut self.witness, self.cycle, next_pc);
        if let Some(low) = jalr_low_bit {
            let lane = self.witness.layout.jalr_low_bit();
            let mut bits = self.witness.bits.to_vec();
            bits[self.cycle][lane / 64] &= !(1 << (lane % 64));
            bits[self.cycle][lane / 64] |= u64::from(low) << (lane % 64);
            self.witness.bits = bits.into();
        }
    }

    /// The forged cycle's committed `JalrLowBit`.
    fn jalr_low_bit(&self) -> bool {
        let lane = self.witness.layout.jalr_low_bit();
        self.witness.bits[self.cycle][lane / 64] >> (lane % 64) & 1 != 0
    }

    fn failing(&self) -> Vec<usize> {
        failing(&self.witness)
    }

    /// The forged `NextPC` names no row, and the next cycle fetches the resume
    /// row; every row holds and the `Next` claim rejects.
    fn reject_at_next(&self) -> Vec<u8> {
        let next_pc = self.witness.cycle_words(self.cycle).unwrap().next_pc;
        assert_eq!(self.witness.bytecode().index_of_pc(next_pc), None);
        assert_eq!(fetched_pc(&self.witness, self.cycle + 1), self.resume);
        assert_ne!(next_pc, self.resume);
        reject_at_next(&self.statement, &self.preprocessing, &self.witness, None)
    }

    /// Only the forged row fails, and batch `spartan.outer` rejects.
    fn reject_at_row(&self, mut proof: Vec<u8>) {
        assert_eq!(self.failing(), vec![self.cycle]);
        reject_at_row(
            &self.statement,
            &self.preprocessing,
            &self.witness,
            &mut proof,
        );
    }
}

fn set_next_pc(witness: &mut BinaryJoltWitness, cycle: usize, next_pc: u64) {
    witness
        .trace
        .edit_words(|words| words[TraceLayout::next_pc()][cycle] = next_pc)
        .unwrap();
    assert_eq!(witness.cycle_words(cycle).unwrap().next_pc, next_pc);
}

/// The PC of the row that `cycle` fetches.
fn fetched_pc(witness: &BinaryJoltWitness, cycle: usize) -> u64 {
    let index = witness.layout.bytecode_index(&witness.bits[cycle]);
    witness.bytecode().pc_at_index(index as usize).unwrap()
}

fn lanes(witness: &BinaryJoltWitness) -> Vec<LaneWitness> {
    (0..witness.cycle_count())
        .map(|cycle| narrow(witness).reader().lane(cycle).unwrap())
        .collect()
}

/// Indices of the cycles whose lanes fail the lane relation.
fn failing(witness: &BinaryJoltWitness) -> Vec<usize> {
    lanes(witness)
        .iter()
        .enumerate()
        .filter(|(_, lane)| !lane.lane_values().holds())
        .map(|(cycle, _)| cycle)
        .collect()
}

/// Every lane holds, and the bypassed prover's proof is rejected by the `Next`
/// claim of batch `memory.bytecode`. `family` is the honest proof whose family
/// header the bypassed proof keeps when the honest run has family records.
fn reject_at_next(
    statement: &Statement,
    preprocessing: &ProverPreprocessing<WhirBits>,
    witness: &BinaryJoltWitness,
    family: Option<&[u8]>,
) -> Vec<u8> {
    assert_eq!(failing(witness), Vec::<usize>::new());
    let proof =
        prove_bypassed(statement, preprocessing, witness, Forgery::Rounds, family).into_bytes();
    assert_batch_rejection(
        verify_bytes(preprocessing, statement, &proof).unwrap_err(),
        "memory.bytecode",
    );
    proof
}

/// A proof whose outer zero-check runs on these lanes is rejected by batch
/// `spartan.outer`.
fn reject_at_row(
    statement: &Statement,
    preprocessing: &ProverPreprocessing<WhirBits>,
    witness: &BinaryJoltWitness,
    proof: &mut [u8],
) {
    let honest = proof.to_vec();
    forge_hole_fetch_prefix(statement, preprocessing, witness, &lanes(witness), proof);
    assert_batch_rejection(
        verify_bytes(preprocessing, statement, proof).unwrap_err(),
        "spartan.outer",
    );
    proof.copy_from_slice(&honest);
}

/// JALR to a former expansion PC clears bit zero. The cleared target has no
/// bytecode row, and the local JALR constraint rejects the odd target.
#[test]
fn jalr_to_a_former_expansion_pc_is_rejected() {
    for mode in MODES {
        for low in [true, false] {
            // x5 = PC(4) + 16 + 4M + low = E + 4M + low, with E = PC(8).
            let words = program(&[
                asm::auipc(5, 0),
                asm::addi(5, 5, 16 + 4 * M as i32 + i32::from(low)),
                asm::jalr(0, 5, 0),
                asm::jolt_success(),
            ]);
            let mut case = case(&words, 6, 7, mode, |x| {
                assert_eq!(x[5], pc(8) + 4 * M + u64::from(low));
                CycleFacts {
                    rs2_value: x[5],
                    next_pc: x[5] & !1,
                    ..CycleFacts::default()
                }
            });
            let target = case.e + 4 * M;
            assert_eq!(case.jalr_low_bit(), low, "{mode:?}");
            // The cleared target with the honest low bit: the row holds.
            case.forge(target, None);
            let proof = case.reject_at_next();
            // The odd target with the complementary low bit.
            case.forge(target + 1, Some(!low));
            case.reject_at_row(proof);
        }
    }
}

/// `jalr x0, 1(x5)` with `x5` an even text PC: `(NextPC, JalrLowBit) =
/// (x5, 1)` is the honest cycle and verifies; `(x5 + 1, 0)` is rejected.
#[test]
fn jalr_low_bit_selects_the_cleared_target() {
    for mode in MODES {
        let words = program(&[
            asm::auipc(5, 0),
            asm::addi(5, 5, 12),
            asm::jalr(0, 5, 1),
            asm::jolt_success(),
        ]);
        let mut case = case(&words, 6, 7, mode, |x| {
            assert_eq!(x[5], pc(7));
            CycleFacts {
                rs2_value: x[5],
                next_pc: (x[5] + 1) & !1,
                ..CycleFacts::default()
            }
        });
        let target = pc(7);
        assert!(case.jalr_low_bit());
        case.forge(target, None);
        assert_eq!(case.failing(), Vec::<usize>::new());
        let proof = prove(
            &case.preprocessing,
            &case.statement,
            &case.witness,
            &BinaryJoltBackend::optimized(),
        )
        .unwrap();
        verify_bytes(&case.preprocessing, &case.statement, &proof).unwrap();
        case.forge(target + 1, Some(false));
        case.reject_at_row(proof);
    }
}

/// The taken branch requires `NextPC = PCPlusImm` even when the target
/// beyond the end of text has no bytecode row.
#[test]
fn branch_to_an_even_pc_beyond_text_is_rejected() {
    for mode in MODES {
        for skew in [0, 2] {
            // The branch at PC(4) reaches E + 4M + skew with E = PC(6).
            let words = program(&[
                asm::beq(0, 0, 8 + 4 * M as i32 + skew as i32),
                asm::jolt_success(),
            ]);
            let mut case = case(&words, 4, 5, mode, |_| CycleFacts {
                next_pc: pc(6) + 4 * M + skew,
                ..CycleFacts::default()
            });
            let target = case.e + 4 * M + skew;
            case.forge(target, None);
            let proof = case.reject_at_next();
            case.forge(case.resume, None);
            case.reject_at_row(proof);
        }
    }
}

/// The last text row is a no-op whose fall-through is `E`, which no row has.
#[test]
fn fall_through_past_the_last_text_row_is_rejected() {
    for mode in MODES {
        let words = program(&[asm::jal(0, 8), asm::jolt_success(), asm::addi(0, 0, 0)]);
        let mut case = case(&words, 6, 5, mode, |_| CycleFacts {
            next_pc: pc(7),
            ..CycleFacts::default()
        });
        assert_eq!(case.e, pc(7));
        case.forge(case.e, None);
        let proof = case.reject_at_next();
        case.forge(case.resume, None);
        case.reject_at_row(proof);
    }
}

fn handler_memory() -> MemoryConfig {
    MemoryConfig {
        max_input_size: 16,
        max_output_size: 16,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 256,
        heap_size: 0x2000,
        program_size: Some(0),
    }
}

/// The jump skips word 4, word 5 executes a field pair, and word 6 halts.
/// Word 7 is an unreachable no-op.
struct Handler {
    statement: Statement,
    preprocessing: ProverPreprocessing<WhirBits>,
    layout: Layout,
    initial_ram: Vec<(u64, u64)>,
    facts: Vec<CycleFacts>,
    /// The cycle of word 5's field pair origin.
    origin: usize,
}

const NOP: usize = 7;

fn handler(mode: ProgramMode) -> Handler {
    let mut words = vec![asm::addi(0, 0, 0); 3];
    words.extend([
        asm::jal(0, 8),
        FMUL128,
        FMUL128,
        asm::jolt_success(),
        asm::addi(0, 0, 0),
    ]);
    assert_eq!(words.len(), NOP + 1);
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let program =
        preprocess_with_configuration(&elf, handler_memory(), DecodeMode::Strict, GF128).unwrap();
    let output = trace_adapt(
        &elf,
        &[],
        &program.memory_config,
        DecodeMode::Strict,
        &program.bytecode,
        &program.image,
        program.entry_pc,
    )
    .unwrap();
    assert!(!output.device.panic);
    let statement = Statement {
        continuation: None,
        device: output.device,
    };
    let origin = 4;
    // Then `jolt.success` fills the rest of the `2^t` cycles.
    assert_eq!(output.trace.facts.len(), 8);
    assert_eq!(
        output.trace.facts[origin].bytecode_index as usize,
        program.bytecode.index_of_pc(pc(5)).unwrap()
    );
    let preprocessing = ProverPreprocessing::<WhirBits>::new(
        program.bytecode,
        program.image,
        MachineConfig {
            program: mode,
            ..MachineConfig::default()
        },
        (),
        program.entry_pc,
    )
    .unwrap();
    let metadata = preprocessing.verifier().program().metadata();
    let image_end = metadata.image_start + (1_u64 << metadata.geometry.log_image_words());
    let log_K_ram = output
        .trace
        .log_K_ram
        .max((image_end - 1).bit_width() as u8);
    let checked = CheckedInputs::of_statement(
        &preprocessing,
        &statement,
        TraceExponent::try_from(u64::from(output.trace.log_T())).unwrap(),
        log_K_ram,
        output.trace.final_pc(),
    )
    .unwrap();
    Handler {
        layout: checked.layout().clone(),
        initial_ram: preprocessing.initial_ram(&checked),
        statement,
        preprocessing,
        facts: output.trace.facts,
        origin,
    }
}

impl Handler {
    fn witness(&self, facts: &[CycleFacts]) -> BinaryJoltWitness {
        BinaryJoltWitness::from_facts(
            self.layout.clone(),
            self.preprocessing.shared_bytecode().clone(),
            facts,
            self.initial_ram.clone(),
        )
        .unwrap()
    }
}

/// A field pair requires its text successor. Redirecting it to a retired odd
/// PC fails the row check. Substituting an unrelated fetch with both rows'
/// local successors intact fails the bytecode continuity check.
#[test]
fn a_field_pair_cannot_skip_its_text_successor() {
    for mode in MODES {
        let handler = handler(mode);
        let honest = handler.witness(&handler.facts);
        let origin = handler.origin;
        let (jump, second) = (origin - 1, origin + 1);
        let bytecode = Arc::clone(honest.bytecode());
        let entry = fetched_pc(&honest, second);
        let former = pc(usize::try_from(bytecode.extent()).unwrap()) + 5;
        assert_eq!(fetched_pc(&honest, jump), pc(3));
        assert_eq!(fetched_pc(&honest, origin), pc(5));
        assert_eq!(entry, pc(6));
        assert_eq!(bytecode.index_of_pc(former), None);
        assert_eq!(honest.cycle_words(origin).unwrap().next_pc, entry);
        assert_eq!(failing(&honest), Vec::<usize>::new());
        let mut accepted = prove(
            &handler.preprocessing,
            &handler.statement,
            &honest,
            &BinaryJoltBackend::optimized(),
        )
        .unwrap();
        verify_bytes(&handler.preprocessing, &handler.statement, &accepted).unwrap();
        // Control: on the honest trace every round equality of the bypassed
        // `memory.bytecode` holds, and the verifier passes that batch. It
        // rejects at `reduce.cycles`, whose family records the bypass omits.
        let control = prove_bypassed(
            &handler.statement,
            &handler.preprocessing,
            &honest,
            Forgery::Honest,
            Some(&accepted),
        )
        .into_bytes();
        assert!(matches!(
            verify_bytes(&handler.preprocessing, &handler.statement, &control),
            Err(BinaryJoltVerifierError::Batch {
                batch: "reduce.cycles",
                ..
            })
        ));

        let mut retired = handler.witness(&handler.facts);
        set_next_pc(&mut retired, origin, former);
        assert_eq!(failing(&retired), [origin]);
        reject_at_row(
            &handler.statement,
            &handler.preprocessing,
            &retired,
            &mut accepted,
        );

        let mut facts = handler.facts.clone();
        facts[second] = CycleFacts {
            bytecode_index: u32::try_from(bytecode.index_of_pc(pc(NOP)).unwrap()).unwrap(),
            ..CycleFacts::default()
        };
        let mut wrong_successor = handler.witness(&facts);
        assert_eq!(fetched_pc(&wrong_successor, second), pc(NOP));
        assert_eq!(failing(&wrong_successor), [origin, second]);
        reject_at_row(
            &handler.statement,
            &handler.preprocessing,
            &wrong_successor,
            &mut accepted,
        );
        set_next_pc(&mut wrong_successor, origin, entry);
        set_next_pc(&mut wrong_successor, second, pc(NOP + 1));
        let _ = reject_at_next(
            &handler.statement,
            &handler.preprocessing,
            &wrong_successor,
            Some(&accepted),
        );

        let mut facts = handler.facts.clone();
        facts[origin] = CycleFacts {
            bytecode_index: u32::try_from(bytecode.index_of_pc(pc(NOP)).unwrap()).unwrap(),
            ..CycleFacts::default()
        };
        let mut text = handler.witness(&facts);
        assert_eq!(fetched_pc(&text, origin), pc(NOP));
        assert_eq!(fetched_pc(&text, second), entry);
        assert_eq!(failing(&text), [jump, origin]);
        reject_at_row(
            &handler.statement,
            &handler.preprocessing,
            &text,
            &mut accepted,
        );
        set_next_pc(&mut text, jump, pc(5));
        set_next_pc(&mut text, origin, pc(NOP + 1));
        assert_eq!(bytecode.index_of_pc(pc(NOP + 1)), None);
        let _ = reject_at_next(
            &handler.statement,
            &handler.preprocessing,
            &text,
            Some(&accepted),
        );
    }
}
