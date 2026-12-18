//! RAM port openings through batches `memory.read` and `memory.value`.
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_arith::BitLinearMap;
use binary_jolt_isa::{KeccakCall, PortCall, PortCycle};
use binary_jolt_kernels::memory::ports::RamVirtualReads;
use binary_jolt_kernels::ram::{RamPortProtection, RamReadPorts};
use binary_jolt_prover::bitz::bridge::{memory_words, port_prefix_exit_fields, PortedProvider};
use binary_jolt_prover::continuation::port_fixture_state;
use binary_jolt_prover::plane::{BinaryJoltPlane, CycleWords, TraceRef, WitnessTraceRef};
use binary_jolt_prover::stages::memory::read::ProvedRead;
use binary_jolt_prover::stages::memory::{read as memory_read, value as memory_value};
use binary_jolt_transcript::ScriptedLaneInspection;
use binary_jolt_verifier::bitz::bridge::claims::SourceId;
use binary_jolt_verifier::bitz::bridge::ports::{OffsetGather, PortProvider};
use binary_jolt_verifier::bitz::bridge::weights::{Omega, OmegaTensor, WORD_BITS};
use binary_jolt_verifier::grinding::{
    PhaseSite, PhaseTable, PlannedPhase, VectorProver, VectorVerifier,
};
use binary_jolt_verifier::proof::ValuePortValues;
use binary_jolt_verifier::stages::memory::read::verify::{self as read_verify, RamProtection};
use binary_jolt_verifier::stages::memory::read::{ports::RamMemoryRead, RamPortPlan};
use binary_jolt_verifier::stages::memory::value::verify::{
    self as value_verify, SnapshotEvaluations,
};
use binary_jolt_verifier::stages::router::cycles::{
    verify::Output as RouterCyclesBatchOutput, RouterCyclesBatchOutputClaims,
    RouterCyclesBatchOutputPoints, RouterCyclesBatchSumchecks,
};
use binary_jolt_verifier::stages::router::slots::{
    verify::Output as RouterSlotsBatchOutput, RouterShortOutputClaims, RouterSlotsBatchOutputClaims,
};
use binary_jolt_verifier::sumcheck::RoundEvidence;
use binary_jolt_verifier::transcript::recorded_fixture;
use jolt_field::Zero;
use jolt_kernels::KernelContext;
use jolt_poly::{eq_index, PointRef};
use jolt_program::image::decode::decode_instruction;
use jolt_protocol_traits::claims::OutputClaims;
use jolt_riscv::RV64IMAC_JOLT;
use jolt_verifier::stages::relations::ConcreteSumcheck;
use rand::{rngs::StdRng, Rng, SeedableRng};
use std::collections::HashMap;

use super::*;

/// The injected RAM plan has no `reduce.ports` member geometry.
fn ram_phase_plan(checked: &CheckedInputs<'_, WhirBits>) -> Vec<PlannedPhase> {
    let mut phases: Vec<_> = checked
        .phase_plan()
        .unwrap()
        .into_iter()
        .filter(|phase| matches!(phase.site(), PhaseSite::Output | PhaseSite::RegisterRead))
        .collect();
    let plan = checked.port_plan();
    if !plan.is_empty() {
        let protection = RamProtection::groups(plan, checked.log_K_ram());
        phases.extend(
            PhaseTable::for_phases([protection])
                .unwrap()
                .planned_phases(),
        );
    }
    phases
}

struct Chunk {
    bytecode: PortBytecode,
    statement: Statement,
    witness: BinaryJoltWitness,
    preprocessing: ProverPreprocessing<WhirBits>,
    /// The tracer's port cycles: each call's pre-call words and write deltas.
    ports: HashMap<usize, Vec<PortCycle>>,
}

/// The verified port sections and the points they open at.
struct Proved {
    read: ProvedRead,
    value_ports: ValuePortValues,
    /// Each `WA_P` point of batch `memory.value`.
    value_points: Vec<Vec<F128>>,
}

impl Chunk {
    /// Traces `words` from RAM start and assembles them as one chunk of `2^log_T`
    /// cycles. The key protects at least `key_extent` code rows.
    fn traced(configuration: Configuration, words: &[u32], log_T: u8, key_extent: u64) -> Self {
        let fixture = PortFixture::new(configuration).unwrap();
        let profile = fixture.configuration().source_profile();
        let elf = build_elf64(words, &[], StrtabOrder::GnuLd);
        let program = decode_elf(&elf, &profile).unwrap();
        let pc = program.entry_address;
        assert_eq!(pc, RAM_START_ADDRESS);
        let config = MemoryConfig {
            max_untrusted_advice_size: 0,
            heap_size: 0x2100,
            program_size: Some(0x1118),
            ..MemoryConfig::default()
        };
        let memory = MemoryLayout::try_new(&config).unwrap();
        let lowest = memory.get_lowest_address();
        let log_K = (words.len().next_power_of_two().trailing_zeros() as usize + 1).max(4);
        let layout = Layout::new_with_configuration(log_K, 6, lowest, configuration).unwrap();
        let image = ImageWords::image_words(&program, lowest).unwrap();
        let bytecode = PortBytecode::preprocess(&program.instructions, &layout, fixture)
            .unwrap()
            .with_continuations()
            .unwrap();
        let source = JoltProgram::from_elf_bytes_with_profile(elf, profile.program_isa());
        let domain = memory.max_ram_k().unwrap() as u64;
        let protected = ProtectedWords::new(&memory, pc, bytecode.extent(), domain).unwrap();
        let backend = SourceTracerBackend::for_bytecode(bytecode.bytecode(), DecodeMode::Strict)
            .with_protected_words(protected.clone());
        let inputs = TraceInputs::new(vec![], vec![], vec![], config);
        let serial = record_and_assert_replays(
            &backend,
            &source,
            inputs.clone(),
            bytecode.bytecode(),
            DecodeMode::Strict,
            Some(protected),
        );
        let execution = adapt_with_keccak_records(
            bytecode.bytecode(),
            &image,
            &serial.device.memory_layout,
            pc,
            serial.trace,
        )
        .unwrap();
        let statement = Statement {
            device: serial.device,
            continuation: None,
        };
        let chunks = compare_port_expansion(
            &bytecode,
            &statement,
            TraceExponent::try_from(u64::from(log_T)).unwrap(),
            pc,
            &image,
            &backend,
            &source,
            inputs,
            &execution,
        );
        let [chunk] = <[_; 1]>::try_from(chunks).unwrap_or_else(|_| panic!("expected one chunk"));
        // Port bytecode has no public key, so the checked inputs come from an
        // RV64I program with the fixture's image and at least its extent, which
        // fixes the protected words, and then receive the plan.
        let extent = bytecode.extent().max(key_extent);
        let rows: Vec<_> = (0..extent)
            .map(|i| {
                let word = if i == 0 { asm::jolt_success() } else { 0x6f };
                decode_instruction(word, RAM_START_ADDRESS + 4 * i, false, RV64IMAC_JOLT).unwrap()
            })
            .collect();
        let public = Layout::new_with_configuration(
            extent.next_power_of_two().trailing_zeros() as usize + 1,
            Configuration::RV64I.min_log_ram(),
            lowest,
            Configuration::RV64I,
        )
        .unwrap();
        let public = Arc::new(Bytecode::preprocess(&rows, &public).unwrap());
        let preprocessing = ProverPreprocessing::<WhirBits>::admitted(
            public,
            image,
            MachineConfig {
                program: ProgramMode::Public,
                ..MachineConfig::default()
            },
            (),
            &Admission::chunk_fixture::<WhirBits>(Configuration::RV64I, ProgramMode::Public),
            pc,
        )
        .unwrap();
        let mut ports = HashMap::<_, Vec<_>>::new();
        for call in execution.ports {
            ports
                .entry(RamPortPlan::family(call.call))
                .or_default()
                .push(call);
        }
        Self {
            bytecode,
            statement,
            witness: chunk.witness,
            preprocessing,
            ports,
        }
    }

    fn log_K_ram(&self) -> u8 {
        u8::try_from(self.witness.layout().log_K_ram()).unwrap()
    }

    fn checked(&self, exponents: &[(usize, u8)]) -> CheckedInputs<'_, WhirBits> {
        CheckedInputs::of_statement(
            self.preprocessing.verifier(),
            &self.statement,
            self.witness.trace_exponent().unwrap(),
            self.log_K_ram(),
            RAM_START_ADDRESS,
        )
        .unwrap()
        .with_port_plan(&self.bytecode, exponents)
        .unwrap()
    }

    fn trace(&self) -> TraceRef<'_, u64> {
        let WitnessTraceRef::Narrow(trace) = self.witness.trace() else {
            panic!("fixture digits fit 64 bits");
        };
        trace
    }

    /// Router outputs whose read claims are the witness's words at one random cell.
    fn upstream(
        &self,
        layout: &Layout,
        seed: u64,
    ) -> (RouterSlotsBatchOutput, RouterCyclesBatchOutput) {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut random = |n| {
            (0..n)
                .map(|_| F128::from_raw(rng.gen()))
                .collect::<Vec<_>>()
        };
        let log_T = self.witness.trace_exponent().unwrap().get() as usize;
        let batch = RouterCyclesBatchSumchecks::new(layout, random(log_T), random(17)).unwrap();
        let r_3 = random(log_T);
        let points = RouterCyclesBatchOutputPoints {
            variant: batch
                .variant
                .derive_opening_points(&r_3, &batch.variant.input_points().unwrap())
                .unwrap(),
            shift: batch
                .shift
                .derive_opening_points(&r_3, &batch.shift.input_points().unwrap())
                .unwrap(),
            memory: batch
                .memory
                .derive_opening_points(&r_3, &batch.memory.input_points().unwrap())
                .unwrap(),
            compare: batch
                .compare
                .derive_opening_points(&r_3, &batch.compare.input_points().unwrap())
                .unwrap(),
            branch: batch
                .branch
                .derive_opening_points(&r_3, &batch.branch.input_points().unwrap())
                .unwrap(),
        };
        let cell = &points.memory.ram_read_value;
        let (bit, cycle) = cell.split_at(6);
        let at = |value: fn(&CycleWords) -> u64| -> F128 {
            (0..self.witness.cycle_count())
                .map(|j| {
                    let words = self.witness.cycle_words(j).unwrap();
                    eq_index(&PointRef::low_to_high(cycle), j as u128) * word(value(&words), bit)
                })
                .sum()
        };
        let zero = |_: &_| Some(F128::zero());
        let mut claims = RouterCyclesBatchOutputClaims {
            variant: OutputClaims::from_opening_values(zero).unwrap(),
            shift: OutputClaims::from_opening_values(zero).unwrap(),
            memory: OutputClaims::from_opening_values(zero).unwrap(),
            compare: OutputClaims::from_opening_values(zero).unwrap(),
            branch: OutputClaims::from_opening_values(zero).unwrap(),
        };
        claims.variant.rs1_value = at(|w| w.rs1_value);
        claims.variant.rs2_value = at(|w| w.rs2_value);
        claims.variant.rd_pre_value = at(|w| w.rd_pre_value);
        claims.memory.ram_read_value = at(|w| w.ram_read_value);
        let mut x = bit.to_vec();
        x.extend(random(11));
        let slots = RouterSlotsBatchOutput {
            x,
            claims: RouterSlotsBatchOutputClaims {
                router_short: RouterShortOutputClaims {
                    variant: F128::zero(),
                    shift: F128::zero(),
                    memory: F128::zero(),
                    compare: F128::zero(),
                    branch: F128::zero(),
                },
            },
            memory: None,
        };
        let cycles = RouterCyclesBatchOutput {
            claims,
            points,
            straddle: None,
            ports: Default::default(),
            reflected: None,
            port_inc_link: None,
        };
        (slots, cycles)
    }

    /// Proves and verifies both memory batches, comparing transcript states
    /// after each. `tamper` can edit the read batch's write shares before verification.
    fn prove_and_verify(
        &self,
        exponents: &[(usize, u8)],
        tamper: impl FnOnce(&mut Vec<F128>, &[F128]),
    ) -> Result<Proved, BinaryJoltProverError> {
        self.prove_and_verify_sending(exponents, |_| {}, tamper)
    }

    /// [`Self::prove_and_verify`] with the verifier taking the bridge's sent
    /// `c_mem` after `sent` edits it.
    fn prove_and_verify_sending(
        &self,
        exponents: &[(usize, u8)],
        sent: impl FnOnce(&mut RamMemoryRead<F128>),
        tamper: impl FnOnce(&mut Vec<F128>, &[F128]),
    ) -> Result<Proved, BinaryJoltProverError> {
        let checked = self.checked(exponents);
        let (mut slots, cycles) = self.upstream(checked.layout(), 0x5eed);
        slots.memory = self.prefix_memory(checked.port_plan(), &slots.x[..WORD_BITS]);
        let trace = self.trace();
        let backend = BinaryJoltBackend::optimized();
        let mut kernels = KernelContext::<_, _, BinaryJoltPlane, _>::with_plane(
            &backend,
            Box::new(trace.plane_view()),
            port_fixture_state(trace).unwrap(),
        );
        let mut transcript = recorded_fixture(b"port-memory");
        let read_sites = ram_phase_plan(&checked);
        let mut vectors = VectorProver::for_statement(read_sites.clone());
        let mut read = memory_read::prove_with_ports(
            &checked,
            &mut kernels,
            &mut transcript,
            &mut vectors,
            &slots,
            slots.memory.clone(),
            &cycles,
        )?;
        let after_read = transcript.state();
        let (value, _) = memory_value::prove_with_snapshots(
            &checked,
            &mut kernels,
            &mut transcript,
            &slots,
            &read.output,
            None,
            &SnapshotEvaluations::default(),
        )?;
        let after_value = transcript.state();

        tamper(
            &mut read.proof.values.ports.wa,
            &read.output.points.ram_read_checking.ram_val,
        );
        if let Some(memory) = &mut slots.memory {
            sent(memory);
        }

        let mut transcript = recorded_fixture(b"port-memory");
        let mut vectors = VectorVerifier::planned(vectors.finish().unwrap(), read_sites);
        let verified = read_verify::verify(
            &checked,
            &read.proof,
            &mut transcript,
            &mut vectors,
            &slots,
            &cycles,
        )
        .map_err(BinaryJoltProverError::from)?;
        assert_eq!(transcript.state(), after_read);
        let output = value_verify::verify_with_advice(
            &checked,
            &value.values,
            RoundEvidence::Owned(&value.rounds),
            &mut transcript,
            &slots,
            &verified,
            None,
            &SnapshotEvaluations::default(),
            Default::default(),
            |_, _| None,
        )
        .map_err(BinaryJoltProverError::from)?;
        assert_eq!(transcript.state(), after_value);
        Ok(Proved {
            read,
            value_ports: value.values.ports,
            value_points: output.points.ram_val_evaluation.port_wa,
        })
    }

    /// Runs a RAM-pre gather at the scoped test's fixed slot point.
    fn prefix_memory(&self, plan: &RamPortPlan, point: &[F128]) -> Option<RamMemoryRead<F128>> {
        let point: &[F128; WORD_BITS] = point.try_into().unwrap();
        let mut classes = Vec::new();
        let mut gather = OffsetGather::new(SourceId::RamPre);
        for family in plan.families().iter().filter(|f| f.reads_virtually()) {
            let calls = &self.ports[&family.id];
            let (provider, abi): (_, Vec<_>) = match calls[0].call {
                PortCall::Keccak(call) => {
                    let partition = KeccakPartition::of(call);
                    (PortProvider::Keccak(partition), partition.ports().collect())
                }
                PortCall::Bigint(class) => (
                    PortProvider::Bigint(usize::from(class.index())),
                    calls[0].call.ports().collect(),
                ),
            };
            let words = calls[0].ports[0].pre_words.len();
            let log_records = calls.len().next_power_of_two().trailing_zeros() as usize;
            let records = vec![F128::from_raw(0x3c1); log_records];
            let class = PortedProvider {
                provider,
                words,
                log_records,
                live: calls.len(),
            };
            let cycles = calls.iter().map(|call| call.cycle).collect();
            classes.push((class, cycles));
            for (port, abi) in abi.into_iter().enumerate() {
                for lane in 0..abi.words {
                    let offset = port * words + lane;
                    let window = OmegaTensor::word_window(0, records.clone(), point).unwrap();
                    let omega = Omega::tensors(vec![window]).unwrap();
                    gather
                        .add_port_weight(
                            provider,
                            offset,
                            F128::from_raw(7 + offset as u128),
                            &omega,
                        )
                        .unwrap();
                }
            }
        }
        if classes.is_empty() {
            return None;
        }
        let weighted = [(F128::from_raw(0x5a), &gather)];
        let replay = self.trace().plane_view();
        let fields = port_prefix_exit_fields(
            weighted,
            &classes,
            replay.ram_port_events(),
            replay.cycle_count(),
            point,
        )
        .unwrap();
        let classes: Vec<_> = classes.into_iter().map(|(class, _)| class).collect();
        let words = memory_words(weighted, &classes, point).unwrap();
        Some(RamMemoryRead {
            fold: F128::zero(),
            target: fields[0],
            words,
        })
    }

    fn word_address(&self, address: u64) -> usize {
        let memory = &self.statement.device.memory_layout;
        usize::try_from(memory.remapped_word_address(address).unwrap()).unwrap()
    }

    /// The replayed `WA_P(address, bit, cycle) = Σ eq(address, k) eq(cycle, j) lift(Δ)`
    /// over family `id`'s write deltas `Δ` at word `k` in cycle `j`.
    fn write_opening(&self, id: usize, point: &[F128]) -> F128 {
        let log_K_ram = usize::from(self.log_K_ram());
        let (address, rest) = point.split_at(log_K_ram);
        let (bit, cycle) = rest.split_at(6);
        let mut opening = F128::zero();
        for call in &self.ports[&id] {
            let at_cycle = eq_index(&PointRef::low_to_high(cycle), call.cycle as u128);
            for port in &call.ports {
                let first = self.word_address(port.first_address);
                for (lane, &delta) in port.xor_deltas.iter().flatten().enumerate() {
                    let at_word = eq_index(&PointRef::low_to_high(address), (first + lane) as u128);
                    opening += at_cycle * at_word * word(delta, bit);
                }
            }
        }
        opening
    }

    /// Checks the virtual target and both RAM openings against the traced words.
    /// The read projection must agree separately with the literal access sum.
    fn assert_replayed(&self, exponents: &[(usize, u8)], proved: &Proved) {
        let checked = self.checked(exponents);
        let plan = checked.port_plan();
        let read_ports = &proved.read.proof.values.ports;
        let relation = &proved.read.relation;
        let ports = relation.ports();
        let r_bit = relation.r_bit();
        let (address, cycle) = proved
            .read
            .output
            .points
            .ram_read_checking
            .ram_ra
            .split_at(relation.a());
        let at = |word: usize, t: usize| {
            eq_index(&PointRef::low_to_high(address), word as u128)
                * eq_index(&PointRef::low_to_high(cycle), t as u128)
        };
        let mut direct = HashMap::<_, F128>::new();
        if let Some(memory) = &ports.memory {
            let mut target = F128::zero();
            for &((family, record, port, lane), weight) in &memory.words {
                let call = &self.ports[&family][record];
                let Some(words) = call.ports.get(port) else {
                    continue;
                };
                if let Some(&old) = words.pre_words.get(lane) {
                    target += weight * word(old, r_bit);
                    let address = self.word_address(words.first_address) + lane;
                    *direct.entry(family).or_default() +=
                        memory.fold * weight * at(address, call.cycle);
                }
            }
            assert_eq!(memory.target, target);
        }
        let view = self.trace().plane_view();
        let bit_weights = binary_jolt_verifier::points::equality_table(r_bit).unwrap();
        let lift = BitLinearMap::new(&bit_weights.try_into().unwrap());
        let protection = relation
            .protection()
            .map(|(ranges, gamma)| RamPortProtection::new(relation.a(), ranges, gamma).unwrap());
        let (projection, q) = RamReadPorts {
            events: view.ram_port_events(),
            memory: ports
                .memory
                .as_ref()
                .map(|memory| RamVirtualReads::new(&memory.words, memory.fold).unwrap()),
            protection: protection.as_ref(),
            q: ports.q.as_deref(),
        }
        .project(view.cycle_count(), relation.a(), &lift)
        .unwrap();
        let mut projected = HashMap::<_, (F128, F128)>::new();
        for entry in projection.entries() {
            let (read, write) = projected.entry(entry.family).or_default();
            let weight = at(entry.address, entry.cycle);
            *read += weight * entry.read;
            *write += weight * entry.write.unwrap_or_default();
        }
        let ra: Vec<_> = plan
            .accessors()
            .map(|family| {
                let literal = direct.get(&family.id).copied().unwrap_or_default();
                assert_eq!(projected[&family.id].0, literal);
                literal
            })
            .collect();
        assert_eq!(read_ports.ra, ra);
        let read_wa: Vec<_> = plan
            .writers()
            .map(|family| {
                if protection.is_some() && q.is_some() {
                    projected[&family.id].1
                } else {
                    F128::zero()
                }
            })
            .collect();
        assert_eq!(read_ports.wa, read_wa);
        let value_wa: Vec<_> = plan
            .writers()
            .zip(&proved.value_points)
            .map(|(family, point)| self.write_opening(family.id, point))
            .collect();
        assert_eq!(proved.value_ports.wa, value_wa);
        assert_eq!(value_wa.len(), plan.writers().count());
    }
}

/// `Σ_i bit_i(value) eq(r_bit, i)`.
fn word(value: u64, bit: &[F128]) -> F128 {
    (0..64)
        .filter(|i| value >> i & 1 == 1)
        .map(|i| eq_index(&PointRef::low_to_high(bit), i))
        .sum()
}

fn keccak() -> usize {
    RamPortPlan::family(PortCall::Keccak(KeccakCall::KeccakF))
}

fn bigint(slot: usize) -> usize {
    RamPortPlan::family(PortCall::Bigint(
        BigintFlavour::from_slot(slot, false).unwrap(),
    ))
}

fn keccak_and_bigint() -> Configuration {
    Configuration::RV64I
        .with(Addon::Xkeccak)
        .with(Addon::Xbigint)
}

/// One field multiplication of slot 0 and one Keccak-f call; the slot 1 call
/// after the exit never runs.
fn two_families() -> Chunk {
    let words = [
        asm::auipc(10, 1),
        asm::addi(11, 10, 0),
        asm::addi(12, 10, 0x100),
        BigintFlavour::from_slot(0, false).unwrap().word(),
        KeccakCall::KeccakF.word(),
        asm::jolt_success(),
        BigintFlavour::from_slot(1, false).unwrap().word(),
    ];
    Chunk::traced(keccak_and_bigint(), &words, 3, 0)
}

/// Multiplies `(d, d, 0, 0)` by one modulo the slot 0 prime into the four
/// zero words after the program text. The key protects them: its 32 code rows
/// reach past the 11-row text, which the tracer alone guards. The port then
/// writes `Δ = d` to the first two protected words and `Δ = 0` to the rest.
fn protected_writes(d: i32) -> Chunk {
    let words = [
        asm::auipc(12, 0),
        asm::addi(12, 12, 0x60),
        asm::addi(10, 12, 0x7f0),
        asm::addi(11, 10, 0x100),
        asm::addi(5, 0, 1),
        asm::sd(11, 5, 0),
        asm::addi(6, 0, d),
        asm::sd(10, 6, 0),
        asm::sd(10, 6, 8),
        BigintFlavour::from_slot(0, false).unwrap().word(),
        asm::jolt_success(),
    ];
    Chunk::traced(Configuration::RV64I.with(Addon::Xbigint), &words, 4, 32)
}

// keep: (c) virtual reads and writes match the traced sums at the RAM points in occupied family order
#[test]
fn port_memory_batches_verify_with_two_occupied_families_and_an_empty_one() {
    let chunk = two_families();
    let exponents = [(keccak(), 1), (bigint(0), 1), (bigint(1), 0)];
    let plan = chunk.checked(&exponents).port_plan().clone();
    let families: Vec<_> = plan.families().iter().map(|family| family.id).collect();
    assert_eq!(families, [keccak(), bigint(0)]);
    let proved = chunk.prove_and_verify(&exponents, |_, _| {}).unwrap();
    let read = &proved.read.proof.values.ports;
    assert_eq!((read.ra.len(), read.wa.len()), (2, 2));
    assert_eq!(proved.value_ports.wa.len(), 2);
    let ports = proved.read.relation.ports();
    assert!(ports.q.is_some());
    assert!(!ports.memory.as_ref().unwrap().fold.is_zero());
    chunk.assert_replayed(&exponents, &proved);
}

// keep: (e) memory.read rejects a sent c_mem that the RAM words at the driver's weights do not sum to
#[test]
fn a_c_mem_off_the_ram_words_rejects() {
    let exponents = [(keccak(), 1), (bigint(0), 1), (bigint(1), 0)];
    let error = (two_families())
        .prove_and_verify_sending(
            &exponents,
            |memory| memory.target += F128::from_raw(1),
            |_, _| {},
        )
        .err()
        .unwrap();
    assert!(
        matches!(
            &error,
            BinaryJoltProverError::Verifier(BinaryJoltVerifierError::TerminalMismatch {
                batch: "memory.read"
            })
        ),
        "{error:?}"
    );
}

// keep: (e) memory.read rejects a protected-write opening that its rounds do not prove
#[test]
fn protected_equal_nonzero_port_writes_at_different_words_are_rejected() {
    // With d = 1 the call writes Δ = 1 to two protected words, which cancel in
    // characteristic 2 without the address point. The d = 0 rounds carry that
    // execution's `WA_P` opening, so only the protected-write endpoint is wrong.
    // Batch 4, `memory.read`, rejects at its output check.
    let forged = protected_writes(1);
    let exponents = [(bigint(0), 1)];
    let error = protected_writes(0)
        .prove_and_verify(&exponents, |write_shares, point| {
            let opening = forged.write_opening(bigint(0), point);
            assert!(!opening.is_zero());
            *write_shares = vec![opening];
        })
        .err()
        .unwrap();
    assert!(
        matches!(
            &error,
            BinaryJoltProverError::Verifier(BinaryJoltVerifierError::TerminalMismatch {
                batch: "memory.read"
            })
        ),
        "{error:?}"
    );
}

// keep: (a) a port write that leaves a protected word unchanged is admitted
#[test]
fn unchanged_protected_word_port_write_verifies() {
    let chunk = protected_writes(0);
    let exponents = [(bigint(0), 1)];
    let proved = chunk.prove_and_verify(&exponents, |_, _| {}).unwrap();
    assert!(proved.read.relation.ports().q.is_some());
    assert_eq!(proved.read.proof.values.ports.wa, [F128::zero()]);
    chunk.assert_replayed(&exponents, &proved);
}

// keep: (b) records count per family within the chunk, not by trace cycle
#[test]
fn port_read_weights_use_family_record_ordinals() {
    let words = [
        asm::auipc(10, 1),
        asm::addi(5, 0, 255),
        asm::addi(6, 0, 0),
        asm::addi(5, 5, -1),
        asm::bne(5, 0, -4),
        KeccakCall::KeccakF.word(),
        asm::jolt_success(),
    ];
    let chunk = Chunk::traced(keccak_and_bigint(), &words, 10, 0);
    let calls: Vec<_> = chunk
        .ports
        .values()
        .flatten()
        .map(|port| (port.cycle, port.call))
        .collect();
    assert_eq!(calls, [(513, PortCall::Keccak(KeccakCall::KeccakF))]);
    let exponents = [(keccak(), 1)];
    let proved = chunk.prove_and_verify(&exponents, |_, _| {}).unwrap();
    chunk.assert_replayed(&exponents, &proved);
}

// keep: (b) a record weights only the ports and lanes its own flavour reads
#[test]
fn port_read_weights_skip_ports_outside_the_flavour() {
    let words = [
        asm::auipc(10, 1),
        asm::addi(11, 10, 0x100),
        asm::addi(12, 10, 0x200),
        KeccakCall::KeccakF.word(),
        KeccakCall::Sha3_256_64.word(),
        asm::jolt_success(),
    ];
    let chunk = Chunk::traced(keccak_and_bigint(), &words, 3, 0);
    let short = RamPortPlan::family(PortCall::Keccak(KeccakCall::Sha3_256_64));
    let exponents = [(short, 1), (keccak(), 1)];
    let plan = chunk.checked(&exponents).port_plan().clone();
    assert_eq!(plan.accessors().count(), 2);
    let proved = chunk.prove_and_verify(&exponents, |_, _| {}).unwrap();
    let memory = proved.read.relation.ports().memory.as_ref().unwrap();
    let present = |family, port, width| {
        memory
            .words
            .iter()
            .filter(|&&((id, _, p, lane), _)| id == family && p == port && lane < width)
            .count()
    };
    assert_eq!(present(short, 2, 4), 4);
    assert_eq!(present(keccak(), 0, 25), 25);
    assert!(chunk.ports[&keccak()]
        .iter()
        .all(|call| call.ports.len() == 1));
    chunk.assert_replayed(&exponents, &proved);
}
