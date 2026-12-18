//! Forged port records against independently supplied arithmetic rows.
use super::{
    admission, fixture, BigintFlavour, CheckedInputs, MemoryConfig, MemoryLayout, ProgramMode,
    TraceExponent, WhirBits,
};
use crate::{advice::address, asm};
use binary_jolt_arith::integer::bigint::BigintClass;
use binary_jolt_isa::DecodeMode;
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    bitz::piop::BigintRows,
    error::BinaryJoltProverError,
    plane::BinaryJoltWitness,
    prover::{bigint::prove_with_records, prove, ProverPreprocessing},
};
use binary_jolt_trace::{preprocess_with_configuration, trace_adapt, Execution};
use binary_jolt_verifier::{
    bitz::{front::FrontError, piop::PiopError, plan::IntegerClass},
    error::BinaryJoltVerifierError,
    program::MachineConfig,
    statement::Statement,
    verifier::{verify, ByteAdmission, Single, VerifyRequest},
};
use num_bigint::BigUint;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

fn limbs(row: &mut [u64], first: usize, value: &BigUint) {
    row[first..first + 4].fill(0);
    for (target, value) in row[first..first + 4]
        .iter_mut()
        .zip(value.iter_u64_digits())
    {
        *target = value;
    }
}

fn class_rows<'a>(class: &BigintClass, rows: impl IntoIterator<Item = &'a [u64]>) -> BigintRows {
    let mut packed = BigintRows::new(class);
    for row in rows {
        packed.push(row).unwrap();
    }
    packed
}

struct PortTrace {
    preprocessing: ProverPreprocessing<WhirBits>,
    statement: Statement,
    execution: Execution,
}

impl PortTrace {
    fn new(flavour: BigintFlavour, input: &[u64]) -> Self {
        let config = MemoryConfig {
            max_input_size: 8 * input.len() as u64,
            max_output_size: 32,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            stack_size: 256,
            heap_size: 0x4000,
            program_size: Some(0x1000),
        };
        let memory = MemoryLayout::try_new(&config).unwrap();
        let configuration = fixture::configuration(false);
        let mut words = Vec::new();
        address(&mut words, 10, memory.input_start);
        address(&mut words, 12, memory.output_start);
        let (input_words, source, offset) = if flavour.is_inverse() {
            (4, 12, 0)
        } else {
            (8, 10, 32)
        };
        let calls = input.len() / input_words;
        for index in 0..calls {
            if index != 0 {
                words.push(asm::addi(10, 10, (8 * input_words) as i32));
            }
            words.push(asm::addi(11, source, offset));
            words.push(flavour.word());
        }
        words.push(asm::jolt_success());
        let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
        let program =
            preprocess_with_configuration(&elf, config, DecodeMode::Strict, configuration).unwrap();
        let input = input
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect::<Vec<_>>();
        let traced = trace_adapt(
            &elf,
            &input,
            &program.memory_config,
            DecodeMode::Strict,
            &program.bytecode,
            &program.image,
            program.entry_pc,
        )
        .unwrap();
        assert!(!traced.device.panic);
        assert_eq!(traced.trace.ports.len(), calls);
        let descriptor = fixture::descriptor();
        let preprocessing = ProverPreprocessing::new_descriptor(
            program.bytecode,
            program.image,
            MachineConfig {
                program: ProgramMode::Public,
                ..MachineConfig::default()
            },
            (),
            descriptor.digest(),
            &admission(false),
            program.entry_pc,
        )
        .unwrap();
        let statement = Statement {
            device: traced.device,
            continuation: None,
        };
        Self {
            preprocessing,
            statement,
            execution: traced.trace,
        }
    }

    fn witness(&self) -> Result<BinaryJoltWitness, BinaryJoltProverError> {
        let checked = CheckedInputs::of_statement(
            self.preprocessing.verifier(),
            &self.statement,
            TraceExponent::try_from(u64::from(self.execution.log_T())).unwrap(),
            self.execution.log_K_ram,
            self.execution.final_pc(),
        )?;
        // Recomputing records would reject forged operands before they reach the verifier.
        BinaryJoltWitness::from_facts_with_port_records(
            checked.layout().clone(),
            self.preprocessing.shared_bytecode().clone(),
            &self.execution.facts,
            self.preprocessing.initial_ram(&checked),
            &self.statement.device.memory_layout,
            &self.execution.ports,
            &self.execution.straddles,
            self.execution.precompile_records.clone(),
        )
    }

    fn replace_result(&mut self, words: &[u64]) {
        let port = self
            .execution
            .ports
            .last_mut()
            .unwrap()
            .ports
            .last_mut()
            .unwrap();
        let deltas = port.xor_deltas.as_mut().unwrap();
        assert_eq!(deltas.len(), words.len());
        for ((delta, &before), &after) in deltas.iter_mut().zip(&port.pre_words).zip(words) {
            *delta = before ^ after;
        }
        self.statement.device.outputs = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    }

    fn prove_rows(&self, rows: BigintRows) -> Result<Vec<u8>, BinaryJoltProverError> {
        prove_with_records(
            &self.preprocessing,
            &self.statement,
            &self.witness()?,
            &BinaryJoltBackend::optimized(),
            rows,
            self.execution
                .ports
                .iter()
                .map(|record| record.cycle)
                .collect(),
        )
    }

    fn verify_rows(&self, rows: BigintRows) -> Result<(), BinaryJoltProverError> {
        self.verify(&self.prove_rows(rows)?)?;
        Ok(())
    }

    fn verify(&self, proof: &[u8]) -> Result<(), BinaryJoltVerifierError> {
        verify(VerifyRequest::bytes(
            self.preprocessing.verifier(),
            &self.statement,
            proof,
            ByteAdmission::Execution,
            Single::default(),
        ))
    }
}

// keep: (e) the guard and arithmetic relation reject distinct false results
#[test]
fn bigint_slice_guard_rejects_noncanonical_result_and_main_rejects_wrong_c() {
    let p = IntegerClass::secp256k1_mulmod().modulus();
    let mut modulus = [0; 4];
    for (word, digit) in modulus.iter_mut().zip(p.iter_u64_digits()) {
        *word = digit;
    }
    // p*p = p*(p-1)+p, so only the guard fails.
    let mut noncanonical = [0; 21];
    limbs(&mut noncanonical, 0, p);
    limbs(&mut noncanonical, 4, p);
    limbs(&mut noncanonical, 8, p);
    limbs(&mut noncanonical, 16, &(p - 1u64));
    // The slack keeps the guard true and the main row has residual -1.
    let mut wrong = [0; 21];
    wrong[8] = 1;
    limbs(&mut wrong, 12, &(p - 2u64));
    for (operand, row) in [(modulus, noncanonical), ([0; 4], wrong)] {
        let flavour = BigintFlavour::from_slot(0, false).unwrap();
        let mut traced = PortTrace::new(flavour, &[operand, operand].concat());
        traced.replace_result(&row[8..12]);
        let proof = traced
            .prove_rows(class_rows(IntegerClass::secp256k1_mulmod(), [&row[..]]))
            .unwrap();
        assert!(matches!(
            traced.verify(&proof),
            Err(BinaryJoltVerifierError::Integer(FrontError::Piop(
                PiopError::OuterCheck
            )))
        ));
    }
}

// keep: (e) inverse witnesses require a nonzero residue
#[test]
fn bigint_invmod_verifier_rejects_zero_and_modulus_multiples() {
    // secp256k1 p, and BN254 p, whose double still fits 256 bits.
    for (slot, multiple) in [(0, 1u64), (4, 2)] {
        let flavour = BigintFlavour::from_slot(slot, true).unwrap();
        let modulus = BigUint::from_bytes_le(&flavour.modulus().map(u64::to_le_bytes).concat());
        // The invertible B = 1 is the control: the same replay verifies.
        let one = BigUint::from(1u64);
        for (b, quotient) in [
            (one, 0),
            (BigUint::ZERO, 0),
            (&modulus * multiple, multiple),
        ] {
            let mut traced = PortTrace::new(flavour, &[1, 0, 0, 0]);
            // C = 1 and S = p - 2 satisfy the guard. For B = Q*p the main
            // equation B*C = Q*p + 1 has residual -1.
            let mut row = [0; 16];
            limbs(&mut row, 0, &b);
            row[4] = 1;
            limbs(&mut row, 8, &(&modulus - 2u64));
            row[12] = quotient;
            // The program does not branch on its input, so the honest trace
            // replays over the forged public input and writes the same C = 1.
            traced.statement.device.inputs = row[..4]
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect();
            traced.execution.ports[0].ports[0]
                .pre_words
                .copy_from_slice(&row[..4]);
            let proof = traced
                .prove_rows(class_rows(&BigintClass::new(flavour), [&row[..]]))
                .unwrap();

            let result = traced.verify(&proof);
            if b == BigUint::from(1u64) {
                result.unwrap();
            } else {
                assert!(
                    matches!(
                        result,
                        Err(BinaryJoltVerifierError::Integer(FrontError::Piop(
                            PiopError::OuterCheck
                        )))
                    ),
                    "slot {slot}, B = {b}: {result:?}"
                );
            }
        }
    }
}

// keep: (e) arithmetic rows must match the count and order of committed port calls
#[test]
fn bigint_slice_coverage_rejects_repeats_omissions_and_permutations() {
    let class = IntegerClass::secp256k1_mulmod();
    let flavour = BigintFlavour::from_slot(0, false).unwrap();
    let first = fixture::encode(&2u64.into(), &7u64.into());
    let second = fixture::encode(&19u64.into(), &23u64.into());
    let input = [2, 0, 0, 0, 7, 0, 0, 0, 19, 0, 0, 0, 23, 0, 0, 0];
    let one = PortTrace::new(flavour, &input[..8]);
    let two = PortTrace::new(flavour, &input);
    one.verify_rows(class_rows(class, [&first[..]])).unwrap();
    two.verify_rows(class_rows(class, [&first[..], &second[..]]))
        .unwrap();
    assert!(one.verify_rows(class_rows(class, [&first[..]; 3])).is_err());
    assert!(two.verify_rows(class_rows(class, [&first[..]])).is_err());
    assert!(two
        .verify_rows(class_rows(class, [&second[..], &first[..]]))
        .is_err());
}

// keep: (e) the record locator checks offset, class and capacity
#[test]
fn bigint_slice_membership_rejects_wrong_offset_class_and_overflow() {
    let class = IntegerClass::secp256k1_mulmod();
    let row = fixture::encode(&2u64.into(), &7u64.into());
    let input = [2, 0, 0, 0, 7, 0, 0, 0];
    let mut traced = PortTrace::new(BigintFlavour::from_slot(0, false).unwrap(), &input);
    let call = traced.execution.ports[0].cycle;
    traced.execution.ports[0].cycle = call + 1;
    assert!(traced.verify_rows(class_rows(class, [&row[..]])).is_err());
    traced.execution.ports[0].cycle = usize::MAX;
    assert!(traced.verify_rows(class_rows(class, [&row[..]])).is_err());

    // Small operands give the same result in both classes. The fetched call selects the class.
    let other_class = PortTrace::new(BigintFlavour::from_slot(1, false).unwrap(), &input);
    assert!(other_class
        .verify_rows(class_rows(class, [&row[..]]))
        .is_err());
}

// keep: (e) a nonzero prewrite word distinguishes an increment from the new value
#[test]
fn bigint_slice_rejects_an_increment_in_place_of_a_nonzero_prewrite_word() {
    let flavour = BigintFlavour::from_slot(0, false).unwrap();
    let input = [2, 0, 0, 0, 3, 0, 0, 0, 2, 0, 0, 0, 7, 0, 0, 0];
    let mut traced = PortTrace::new(flavour, &input);
    let port = traced.execution.ports[1].ports.last().unwrap();
    assert_eq!(port.pre_words, [6, 0, 0, 0]);
    assert_eq!(
        port.xor_deltas.as_deref(),
        Some([0x6 ^ 0xe, 0, 0, 0].as_slice())
    );
    traced.replace_result(&[0x6 ^ 0xe, 0, 0, 0]);
    let result = prove(
        &traced.preprocessing,
        &traced.statement,
        &traced.witness().unwrap(),
        &BinaryJoltBackend::optimized(),
    )
    .and_then(|proof| traced.verify(&proof).map_err(Into::into));
    assert!(result.is_err());
}
