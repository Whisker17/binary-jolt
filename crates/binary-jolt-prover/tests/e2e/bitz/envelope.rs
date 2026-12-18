//! The default envelope: record declarations, body offset, truncation and the staged stream.
use binary_jolt_arith::{
    family::capacity::{RecordEntries, RecordEntry, RecordType},
    integer::MOpcode,
    Addon, Configuration,
};
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    optimized::source::SourcePreparation,
    prover::{prove_admitted_in, prove_staged, CpuBackend},
};
use binary_jolt_verifier::{
    admission::descriptor::{envelope::REGISTERED_PREFIX_BYTES, DomainError},
    error::{BinaryJoltVerifierError, ProofDecodeError},
    format::ProofKind,
    program::ProgramMode,
    statement::CheckedInputs,
    verifier::{verify, VerifyRequest},
};

use super::support::{
    checked, execution, header, integer,
    population::{default_gate_fixture, Population},
    prove, Prepared, MODES, RV64IM,
};
use crate::record_block::RecordBlock;

/// Where the record block starts.
const BLOCK: usize = REGISTERED_PREFIX_BYTES + 2;

fn block(prepared: &Prepared, proof: &[u8]) -> RecordBlock {
    RecordBlock::read(proof, BLOCK, header(prepared, proof).records())
}

/// Proves on both routes and checks the declared records; returns the body offset too.
fn roundtrip(prepared: &Prepared, keccak_occupied: bool) -> (Vec<u8>, usize) {
    let proof = prove(prepared);
    execution(prepared, &proof).unwrap();
    integer(prepared, &proof).unwrap();
    let header = header(prepared, &proof);
    let records = prepared.witness.integer_records().unwrap().counts();
    let counts = records.map(|count| count as u64);
    assert_eq!(header.counts().unwrap().integer_counts, counts);
    let checked = checked(prepared, &proof);
    assert_eq!(
        checked.prepared_integer().unwrap().plan().is_some(),
        counts.iter().any(|&count| count != 0)
    );
    assert_eq!(
        !checked.families().keccak_ports().is_empty(),
        keccak_occupied
    );
    let body = header.body_offset();
    assert_eq!(body % 8, 0);
    assert_eq!(header.records(), checked.records().unwrap());
    assert_eq!(
        ProofKind::Integer.read(&proof).unwrap()[..32],
        prepared.preprocessing.descriptor_digest().unwrap().0
    );
    let block = block(prepared, &proof);
    for (opcode, count) in MOpcode::ALL.into_iter().zip(counts) {
        let expected = (count != 0).then(|| u32::try_from(count).unwrap().to_le_bytes());
        assert_eq!(
            block.count(6 + opcode as u8).map(|range| &proof[range]),
            expected.as_ref().map(<[u8; 4]>::as_slice)
        );
    }
    (proof, body)
}

#[test]
fn every_integer_mask_mode_and_population_declares_its_records() {
    for configuration in Configuration::ALL.into_iter().filter(|mask| mask.m()) {
        for mode in MODES {
            for integers in [0, 1] {
                for calls in 0..=usize::from(configuration.xkeccak()) {
                    let prepared = Population {
                        integers: &[(MOpcode::MULW, integers)],
                        calls,
                        log_t: if calls == 0 { 7 } else { 12 },
                        ..Population::new(configuration, mode)
                    }
                    .prepare();
                    let _ = roundtrip(&prepared, calls != 0);
                }
            }
        }
    }
}

#[test]
fn default_envelope_rejects_truncated_boundaries_and_trailing_byte() {
    let prepared = Population::new(Configuration::ALL_ON, ProgramMode::Committed).prepare();
    let (bytes, body) = roundtrip(&prepared, true);
    let header_end = block(&prepared, &bytes).end + size_of::<u64>();
    for end in (0..=header_end).chain([body - 1, body, bytes.len() - 1]) {
        assert!(
            execution(&prepared, &bytes[..end]).is_err(),
            "accepted truncated envelope at {end}"
        );
    }
    let mut trailing = bytes;
    trailing.push(0);
    assert!(matches!(
        execution(&prepared, &trailing),
        Err(BinaryJoltVerifierError::Wire { at, error: ProofDecodeError::TrailingBytes })
            if at == trailing.len() - 1
    ));
}

#[test]
fn every_default_declaration_checks_its_bound_before_payload_parsing() {
    let empty = Population::integers(Configuration::ALL_ON, ProgramMode::Public, &[]);
    let prepared = empty.prepare();
    let (bytes, _) = roundtrip(&prepared, false);
    for opcode in MOpcode::ALL {
        let mut header = bytes[..BLOCK].to_vec();
        header[REGISTERED_PREFIX_BYTES] = 20;
        header.extend([1, 6 + opcode as u8]);
        let limit = (1_u32 << 20).to_le_bytes();
        header.extend(limit);
        header.extend(limit);
        assert!(matches!(
            execution(&prepared, &header),
            Err(BinaryJoltVerifierError::Wire{at,error:ProofDecodeError::Truncated}) if at==header.len()
        ));
        for word in header[BLOCK + 2..].as_chunks_mut::<4>().0 {
            *word = ((1_u32 << 20) + 1).to_le_bytes();
        }
        header.extend([0; size_of::<u64>()]);
        header.resize(header.len().next_multiple_of(8), 0);
        assert!(matches!(
            execution(&prepared, &header),
            Err(BinaryJoltVerifierError::InvalidHeader(
                DomainError::Resource("live cycles")
            ))
        ));
    }
}

// keep: (e) a forged sparse population decodes and fails verification, with and without ports
#[test]
fn changed_declaration_decodes_but_fails_verification() {
    let without_ports = Population::integers(
        RV64IM
            .with(Addon::Zicclsm)
            .with(Addon::Xgf128)
            .with(Addon::Zbc),
        ProgramMode::Public,
        &[(MOpcode::MULW, 3)],
    );
    for prepared in [default_gate_fixture(), without_ports.prepare()] {
        let (mut bytes, _) = roundtrip(&prepared, false);
        let block = block(&prepared, &bytes);
        assert!(block.capacity(1).is_none() && block.capacity(2).is_none());
        let id = 6 + MOpcode::MULW as u8;
        let count = block.count(id).unwrap();
        assert_eq!(bytes[count.clone()], 3_u32.to_le_bytes());
        bytes[block.capacity(id).unwrap()].copy_from_slice(&4_u32.to_le_bytes());
        bytes[count].copy_from_slice(&4_u32.to_le_bytes());
        let declared = header(&prepared, &bytes).counts().unwrap().integer_counts;
        assert_eq!(declared[MOpcode::MULW as usize], 4);
        assert!(execution(&prepared, &bytes).is_err());
    }
}

#[test]
fn integer_observer_reports_native_phase_boundaries_through_completion() {
    for (configuration, records) in [(Configuration::RV64I, 0), (RV64IM, 0), (RV64IM, 1)] {
        let integers = [(MOpcode::MULW, records)];
        let prepared =
            Population::integers(configuration, ProgramMode::Committed, &integers).prepare();
        let mut phases = Vec::new();
        let proof = prove_admitted_in(
            &prepared.preprocessing,
            &prepared.statement,
            &prepared.witness,
            None,
            &BinaryJoltBackend::optimized(),
            &CpuBackend,
            &prepared.preprocessing.registered_parameters().unwrap(),
            SourcePreparation::Cpu,
            |phase| phases.push(phase),
        )
        .unwrap();
        execution(&prepared, &proof).unwrap();
        assert_eq!(phases.first(), Some(&"admit"));
        assert_eq!(phases.last(), Some(&"complete"));
        let mut previous = None;
        for expected in ["admit", "commit", "spartan.outer", "open", "complete"] {
            let matches: Vec<_> = phases
                .iter()
                .enumerate()
                .filter(|(_, phase)| **phase == expected)
                .collect();
            assert_eq!(matches.len(), 1, "{configuration}: {expected}: {phases:?}");
            let position = matches[0].0;
            assert!(previous.is_none_or(|before| before < position));
            previous = Some(position);
        }
    }
}

// keep: (e) the merged M route rejects the obsolete positional exponent bytes
#[test]
fn short_default_header_rejects_legacy_m_exponents() {
    for mode in MODES {
        let prepared = Population::integers(RV64IM, mode, &[]).prepare();
        let (mut bytes, _) = roundtrip(&prepared, false);
        assert_eq!(bytes[BLOCK], 0);
        drop(bytes.splice(BLOCK..BLOCK, [0, 0]));
        assert!(execution(&prepared, &bytes).is_err());
    }
}

// keep: (e) staged wire omits M entries, so only full verification authenticates their counts
#[test]
fn staged_native_binds_integer_context() {
    let prepared = Population {
        integers: &[(MOpcode::MULW, 3)],
        ..Population::new(Configuration::ALL_ON, ProgramMode::Committed)
    }
    .prepare();
    let (proof, body) = roundtrip(&prepared, true);
    let [unchanged, checked] = [(); 2].map(|()| checked(&prepared, &proof));
    let header = header(&prepared, &proof);
    let mut staged = prove_staged(
        &prepared.preprocessing,
        &prepared.statement,
        &prepared.witness,
        &BinaryJoltBackend::optimized(),
    )
    .unwrap();
    let _ = ProofKind::StagedNative.read(&staged).unwrap();
    assert!(staged.ends_with(&proof[body..]));
    verify(VerifyRequest::staged(&checked, &staged)).unwrap();
    let mulw = RecordType::M(MOpcode::MULW);
    let records = |capacity, count| {
        RecordEntries::new(header.records().iter().filter_map(|&entry| {
            if entry.ty() == mulw {
                (capacity != 0).then(|| RecordEntry::new(mulw, capacity, Some(count)).unwrap())
            } else {
                Some(entry)
            }
        }))
        .unwrap()
    };
    let capacity = header.records().get(mulw).unwrap().capacity();
    let rebound = checked.with_record_entries(records(capacity, 2)).unwrap();
    assert!(verify(VerifyRequest::staged(&rebound, &staged)).is_err());
    for count in [0, 2, 4] {
        let other = CheckedInputs::of_record_header(
            prepared.preprocessing.verifier(),
            &prepared.statement,
            header.log_T(),
            header.log_K_ram(),
            records(count, count),
            header.final_pc(),
            false,
        )
        .unwrap();
        assert!(verify(VerifyRequest::staged(&other, &staged)).is_err());
    }
    assert_ne!(staged[BLOCK], 0);
    staged[BLOCK] = 0;
    assert!(verify(VerifyRequest::staged(&unchanged, &staged)).is_err());
}
