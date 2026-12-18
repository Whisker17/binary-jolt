//! Record hosting in the native batches beside Keccak port batches.
use binary_jolt_arith::{integer::MOpcode, Addon};
use binary_jolt_prover::{key::ProgramKeyError, prover::ProverPreprocessing};
use binary_jolt_transcript::schedule::Item;
use binary_jolt_verifier::{
    admission::descriptor::DomainError,
    error::{BinaryJoltVerifierError, KeyError, ProofDecodeError},
    grinding::RoundBatch,
    program::{MachineConfig, ProgramMode},
    proof::{geometry, write_header},
    stages::{
        memory::bytecode::MemoryBytecodeBatchSumchecks, router::cycles::RouterCyclesBatchSumchecks,
    },
    statement::CheckedInputs,
    transcript::BinaryJoltTranscript,
    whir::WhirBits,
};
use jolt_field::F128;
use jolt_sumcheck::round_pow_bits;

use super::support::{
    checked, counts, fixture_admission, header, integer, population::Population, roundtrip,
    Prepared, RV64IM,
};

fn assert_coverage(prepared: &Prepared, proof: &[u8], log: &[Item]) {
    let header = header(prepared, proof);
    let checked = checked(prepared, proof);
    let families = checked.families();
    let hosting = checked.hosting().unwrap();
    assert!(hosting.members(RoundBatch::Read).next().is_none());
    assert!(hosting.members(RoundBatch::Value).next().is_none());
    if families.integer_placement().unwrap().log_records() == Some(0) {
        assert!(hosting
            .members(RoundBatch::Bytecode)
            .any(<[usize]>::is_empty));
    }

    let layout = families.layout();
    let slots = geometry(
        families.log_T(),
        layout.log_K_bytecode(),
        layout.log_K_ram(),
        None,
    )
    .unwrap()
    .router_slots;
    let cycles = RouterCyclesBatchSumchecks::<F128>::for_geometry(families.log_T(), layout)
        .unwrap()
        .geometry()
        .unwrap();
    let bytecode = MemoryBytecodeBatchSumchecks::<F128>::for_geometry(families.log_T(), layout)
        .unwrap()
        .geometry()
        .unwrap();
    for (batch, native, label) in [
        (RoundBatch::Slots, &slots, "router.slots"),
        (RoundBatch::Cycles, &cycles, "router.cycles"),
        (RoundBatch::Bytecode, &bytecode, "memory.bytecode"),
    ] {
        let degrees = hosting.widths(batch, native).unwrap();
        let rounds = log.iter().filter(|item| item.label == label);
        assert_eq!(
            rounds
                .clone()
                .filter(|item| item.kind == "fields")
                .map(|item| item.range.len() / 16)
                .collect::<Vec<_>>(),
            degrees,
            "{batch:?} wire widths"
        );
        assert_eq!(
            rounds.filter(|item| item.kind == "nonce").count(),
            degrees
                .iter()
                .filter(
                    |&&degree| round_pow_bits::<F128, BinaryJoltTranscript>(degree).unwrap() != 0
                )
                .count(),
            "{batch:?} nonce inventory"
        );
    }

    assert!(integer(prepared, &proof[..proof.len() - 1]).is_err());
    if checked.ports_present() {
        let end = log
            .iter()
            .rev()
            .find(|item| item.label.starts_with("keccak."))
            .unwrap()
            .range
            .end;
        assert!(integer(prepared, &proof[..end - 1]).is_err());
    }
    let unbound = CheckedInputs::of_statement(
        prepared.preprocessing.verifier(),
        &prepared.statement,
        header.log_T(),
        header.log_K_ram(),
        header.final_pc(),
    )
    .unwrap();
    assert!(matches!(
        unbound.integer_context(),
        Err(BinaryJoltVerifierError::ProofDecode(
            ProofDecodeError::ProofShape
        ))
    ));
    let mut counts = *header.counts().unwrap();
    let has_records = counts.integer_counts.iter().any(|&n| n != 0);
    counts.integer_counts[0] = if counts.integer_counts[0] == 0 { 3 } else { 0 };
    let mut changed = Vec::new();
    write_header(&checked, None, &counts, |_, _, bytes| {
        changed.extend_from_slice(bytes);
    })
    .unwrap();
    changed.extend_from_slice(&proof[header.body_offset()..]);
    assert!(integer(prepared, &changed).is_err());
    if has_records {
        let mut changed = proof.to_vec();
        let output = log
            .iter()
            .rev()
            .find(|item| item.label == "memory.bytecode" && item.kind == "output")
            .unwrap();
        changed[output.range.start] ^= 1;
        assert!(integer(prepared, &changed).is_err());
    }
}

// keep: (d) every presence and record count round-trips with its canonical host widths
#[test]
fn hosted_records_verify_with_canonical_host_widths() {
    let mixed = RV64IM.with(Addon::Xkeccak);
    for (configuration, opcode, records) in [
        (RV64IM, MOpcode::MUL, 0),
        (RV64IM, MOpcode::MUL, 1),
        (RV64IM, MOpcode::MUL, 3),
        (mixed, MOpcode::MULW, 3),
    ] {
        let integers = [(opcode, records)];
        let population = Population {
            integers: &integers,
            ..Population::new(configuration, ProgramMode::Public)
        };
        let prepared = if configuration.xkeccak() {
            population.prepare()
        } else {
            Population::integers(configuration, ProgramMode::Public, &integers).prepare()
        };
        let (proof, log) = roundtrip(&prepared);
        let ports = checked(&prepared, &proof).families().keccak_ports().len();
        assert_eq!(ports != 0, configuration.xkeccak());
        let counts = counts(&prepared, &proof);
        assert_eq!(counts[opcode as usize], records as u64);
        assert_eq!(counts.iter().sum::<u64>(), records as u64);
        assert_coverage(&prepared, &proof, &log);
    }
}

#[test]
fn committed_keys_bind_their_descriptor() {
    let records = &[(MOpcode::MUL, 3)];
    let committed = Population::integers(RV64IM, ProgramMode::Committed, records).prepare();
    let (proof, _) = roundtrip(&committed);
    integer(&committed, &proof).unwrap();
    assert_eq!(
        Some(committed.preprocessing.key().unwrap().descriptor_digest()),
        committed.preprocessing.descriptor_digest()
    );
    let public = Population::new(RV64IM.with(Addon::Xkeccak), ProgramMode::Public).prepare();
    let committed = ProverPreprocessing::<WhirBits>::new_descriptor(
        public.preprocessing.statics().bytecode.bytecode().clone(),
        public.preprocessing.image(),
        MachineConfig {
            program: ProgramMode::Committed,
            ..MachineConfig::default()
        },
        (),
        public.preprocessing.descriptor_digest().unwrap(),
        &fixture_admission(RV64IM, ProgramMode::Committed),
        public.preprocessing.program().metadata().entry_pc,
    );
    assert!(matches!(
        committed,
        Err(ProgramKeyError::Key(KeyError::Descriptor(
            DomainError::NotAdmitted
        )))
    ));
}
