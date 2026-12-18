#[path = "continuation.rs"]
mod continuation;
#[expect(
    dead_code,
    reason = "the digest assertions belong to the byte-gate tests"
)]
#[path = "../../proof_golden/fixtures.rs"]
mod fixtures;
#[path = "../../proof_golden/sha3.rs"]
mod golden_values;
#[expect(
    dead_code,
    reason = "the audit uses only the golden fixture's preparation"
)]
#[path = "../../support/real_programs.rs"]
mod real_programs;
#[path = "../../rest/grind_audit/routes.rs"]
pub(crate) mod routes;
use super::{default_gate_fixture, wire::capture};
use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_planner::grinding_census;
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    commitment::{transparent::TransparentBits, BitsCommitmentProver},
    plane::BinaryJoltWitness,
    prover::{prove_with_parameters, prove_with_transcript, ProverPreprocessing},
};
use binary_jolt_transcript::schedule::Item;
use binary_jolt_verifier::proof::inspect_checked;
use binary_jolt_verifier::verifier::ByteAdmission;
use binary_jolt_verifier::verifier::{verify, Single, VerifyRequest};
use binary_jolt_verifier::{
    commitment::BitsCommitmentScheme,
    grinding::{BitzSite, FrontEndSite, PhasePrice, PhaseSite, PhaseTable, RowSite},
    preprocessing::VerifierPreprocessing,
    statement::{CheckedInputs, Statement},
    test_utils::grind_audit::{
        check_phase_table, check_realized_rows, record, record_with_inventory,
        record_with_prover_inventory, Audit, Phase, PhaseLoss,
    },
    transcript::RecordedTranscript,
    whir::{params::ParameterSet, WhirBits},
};
use fixtures::{prepared, prove_fixture, Fixture, Golden, INPUT_LOOP, LARGE_LOOP, RECURSION};
use golden_values::{
    INPUT_LOOP_TRANSPARENT, INPUT_LOOP_TRANSPARENT_PUBLIC, INPUT_LOOP_WHIR, INPUT_LOOP_WHIR_PUBLIC,
    LARGE_LOOP_TRANSPARENT, LARGE_LOOP_WHIR, RECURSION_TRANSPARENT, RECURSION_WHIR,
};
use std::{collections::BTreeMap, error::Error, path::PathBuf};

// Phase name, occurrence, measured loss, checked bits.
type Shortfall = (&'static str, usize, u64, u32);
type UnderGround = (&'static str, Shortfall);

const KECCAK: &str = "keccak::mixed_keccak_record_transcripts_replay_deterministically";
const ZICCLSM: &str = "keccak::mixed_keccak_fixture with Zicclsm";
const BITZ: &str =
    "bitz_staged::default::changed_default_declaration_decodes_but_fails_verification";
const BIGINT: &str =
    "bigint_slice::bigint_slice_proves_three_live_records_and_highest_quotient_bit";

fn audit<S: BitsCommitmentScheme + 'static>(
    route: &'static str,
    preprocessing: &VerifierPreprocessing<S>,
    statement: &Statement,
    proof: &[u8],
    shortfalls: &mut Vec<UnderGround>,
) -> Result<(), String> {
    let phases =
        record(preprocessing, statement, proof).map_err(|error| format!("{route}: {error}"))?;
    audit_phases(route, preprocessing, statement, proof, &phases, shortfalls).map(|_| ())
}

#[expect(
    clippy::print_stdout,
    reason = "the audit emits the measured phase table"
)]
fn audit_phases<S: BitsCommitmentScheme + 'static>(
    route: &'static str,
    preprocessing: &VerifierPreprocessing<S>,
    statement: &Statement,
    proof: &[u8],
    phases: &[Phase],
    shortfalls: &mut Vec<UnderGround>,
) -> Result<usize, String> {
    let mut occurrences = BTreeMap::new();
    let compared = check_phase_table(preprocessing, statement, proof, phases)
        .map_err(|error| format!("{route}: S4 parity: {error}"))?;
    println!("S4 parity | {route} | {compared} phases |");
    for phase in phases {
        let occurrence = occurrences.entry(phase.name).or_insert(0);
        *occurrence += 1;
        let site = format!("{} {occurrence}", phase.name);
        let (site, loss, margin) = match &phase.loss {
            PhaseLoss::Algebraic { price } => {
                let margin = i64::from(phase.bits) - i64::from(price.required_bits);
                if margin < 0 {
                    shortfalls.push((route, (phase.name, *occurrence, price.loss, phase.bits)));
                }
                (site, price.loss.to_string(), format!("{margin:+}"))
            }
            PhaseLoss::Whir { site: whir_site } => (
                format!("{site}, {whir_site}"),
                "WHIR planner certificate".to_owned(),
                "schedule match".to_owned(),
            ),
            PhaseLoss::IntegerPrime { .. } => (
                site,
                "Rust projection bound".to_owned(),
                "schedule match".to_owned(),
            ),
        };
        println!(
            "| {route} | {site} | `{:?}` | {loss} | {} | {margin} |",
            phase.groups, phase.bits,
        );
    }
    Ok(compared)
}

fn prove_registered(
    preprocessing: &ProverPreprocessing<WhirBits>,
    statement: &Statement,
    witness: &BinaryJoltWitness,
) -> Vec<u8> {
    let row = preprocessing.registration().unwrap().unwrap();
    let parameters = ParameterSet::trace(row.fields().parameter_set.try_into().unwrap()).unwrap();
    prove_with_parameters(
        preprocessing,
        statement,
        witness,
        &BinaryJoltBackend::optimized(),
        &parameters,
    )
    .unwrap()
}

fn audit_whir(
    route: &'static str,
    preprocessing: &VerifierPreprocessing<WhirBits>,
    statement: &Statement,
    proof: &[u8],
) -> Result<(), Box<dyn Error>> {
    let mut shortfalls = Vec::new();
    let audit = record_with_inventory(preprocessing, statement, proof)?;
    if statement.continuation.is_some() {
        let seal = audit.phases.last().ok_or("missing chunk seal")?;
        assert_eq!(
            (seal.name, seal.bits, seal.squeeze.bytes),
            ("ChunkSeal", 0, 32)
        );
        assert!(matches!(&seal.loss, PhaseLoss::Algebraic { price } if price.loss == 0));
    }
    let compared = audit_phases(
        route,
        preprocessing,
        statement,
        proof,
        &audit.phases,
        &mut shortfalls,
    )?;
    write_replay(route, preprocessing, statement, proof, &audit, compared)?;
    assert!(shortfalls.is_empty(), "{route}: {shortfalls:?}");
    Ok(())
}

fn write_replay(
    route: &'static str,
    preprocessing: &VerifierPreprocessing<WhirBits>,
    statement: &Statement,
    proof: &[u8],
    audit: &Audit,
    compared: usize,
) -> Result<(), Box<dyn Error>> {
    if let Some(directory) = std::env::var_os("BINARY_JOLT_FAMILY_REPLAY_DIR") {
        let checked = inspect_checked(proof, preprocessing, statement)?;
        if let Some(record) =
            binary_jolt_planner::family_levels::replay_record(route, &checked, audit, compared)?
        {
            let filename = route.replace("::", "-");
            let path = PathBuf::from(directory).join(format!("{filename}.json"));
            std::fs::write(path, serde_json::to_vec(&record)?)?;
        }
    }
    Ok(())
}

fn audit_native<S: BitsCommitmentProver<ProverSetup = (), VerifierSetup = ()> + 'static>(
    route: &'static str,
    fixture: &Fixture,
    golden: &Golden,
    parameters: &S::TraceParameters,
    shortfalls: &mut Vec<UnderGround>,
) {
    let prepared = prepared::<S>(fixture, golden.mode);
    let proof = prove_fixture(&prepared, parameters);
    let preprocessing = prepared.preprocessing.verifier();
    audit(
        route,
        preprocessing,
        &prepared.statement,
        &proof,
        shortfalls,
    )
    .unwrap();
}

pub(crate) fn check_front_census(
    checked: &CheckedInputs<'_, WhirBits>,
    table: &PhaseTable,
    parameters: ParameterSet,
) {
    let census =
        grinding_census(checked.families(), checked.static_geometry(), parameters).unwrap();
    let census_front = census["sites"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|row| {
            row["site"]
                .as_str()
                .is_some_and(|site| site.starts_with("front."))
        })
        .map(|row| {
            (
                row["site"].as_str().unwrap().to_owned(),
                row["bits"].as_u64().unwrap(),
            )
        });
    let expected = table
        .nonce_sites()
        .map(|(site, bits)| (format!("front.{site:?}"), u64::from(bits.get())));
    assert_eq!(
        census_front.collect::<Vec<_>>(),
        expected.collect::<Vec<_>>()
    );
}

fn reject_wrong_phase_nonces(
    preprocessing: &VerifierPreprocessing<WhirBits>,
    statement: &Statement,
    proof: &[u8],
    table: &PhaseTable,
    log: &[Item],
) {
    let mut words = log.iter().filter(|item| {
        item.kind == "nonce"
            && matches!(
                item.label,
                "spartan.f2"
                    | "bigint.registration"
                    | "integer.membership"
                    | "binary.membership"
                    | "straddle.value"
                    | "straddle.gather"
                    | "router.links"
                    | "bigint.records"
                    | "integer.pointer"
                    | "memory.read.phase"
                    | "keccak.low"
                    | "keccak.top"
                    | "keccak.records"
                    | "binary.records"
                    | "memory.bytecode.ports"
            )
    });
    for (site, bits) in table.nonce_sites() {
        let FrontEndSite::Phase(site) = site else {
            continue;
        };
        let word = words.next().unwrap();
        match site {
            PhaseSite::Membership => assert_eq!(word.label, "integer.membership"),
            PhaseSite::BinaryGather => assert_eq!(word.label, "binary.membership"),
            PhaseSite::BinaryRecords => assert_eq!(word.label, "binary.records"),
            _ => {}
        }
        let bytes = proof.get(word.range.clone()).unwrap();
        assert!(
            u64::from_le_bytes(bytes.try_into().unwrap()) < bits.nonce_bound(),
            "{site:?}"
        );
        if matches!(site, PhaseSite::F2 | PhaseSite::Output) {
            continue;
        }
        let mut changed = proof.to_vec();
        *changed.get_mut(word.range.start).unwrap() ^= 1;
        assert!(
            verify(VerifyRequest::bytes(
                preprocessing,
                statement,
                &changed,
                ByteAdmission::Execution,
                Single::default()
            ))
            .is_err(),
            "accepted altered {site:?} nonce"
        );
    }
    assert!(words.next().is_none());
}

#[expect(clippy::panic, reason = "audit failures include the fixture route")]
fn audit_registered(
    route: &'static str,
    preprocessing: &VerifierPreprocessing<WhirBits>,
    statement: &Statement,
    proof: &[u8],
    prover: &RecordedTranscript,
    log: &[Item],
    shortfalls: &mut Vec<UnderGround>,
) -> Vec<(RowSite, u32)> {
    let audit = record_with_prover_inventory(preprocessing, statement, proof, Some(prover))
        .unwrap_or_else(|error| panic!("{route}: {error}"));
    let compared = audit_phases(
        route,
        preprocessing,
        statement,
        proof,
        &audit.phases,
        shortfalls,
    )
    .unwrap();
    write_replay(route, preprocessing, statement, proof, &audit, compared).unwrap();
    let phases = audit.phases;
    let checked = inspect_checked(proof, preprocessing, statement).unwrap();
    let table = PhaseTable::for_checked(&checked).unwrap();
    reject_wrong_phase_nonces(preprocessing, statement, proof, &table, log);
    let rows = table.priced_rows();
    let result = check_realized_rows(rows, &phases, prover)
        .unwrap_or_else(|error| panic!("{route}: {error}"));
    if route == BITZ {
        let mut previous_rows = rows.to_vec();
        let mut previous_phases = phases;
        let mut expected = Vec::new();
        for row in &mut previous_rows {
            if matches!(
                row.site,
                RowSite::Bitz(BitzSite::Membership | BitzSite::PointerCertificate)
            ) {
                if let PhasePrice::Field { applied_bits, .. } = &mut row.price {
                    if *applied_bits != 0 {
                        expected.push((row.site, *applied_bits));
                        *applied_bits = 0;
                    }
                }
            }
        }
        for phase in &mut previous_phases {
            if matches!(phase.name, "Membership" | "PointerCertificate") {
                phase.bits = 0;
            }
        }
        assert_eq!(expected.len(), 2);
        assert_eq!(
            check_realized_rows(&previous_rows, &previous_phases, prover).unwrap(),
            expected
        );
    }
    result
}

pub(crate) fn every_route_phase_meets_the_loss_rule_or_is_listed() {
    let mut shortfalls = Vec::new();
    let whir = ParameterSet::default();
    for (fixture, (transparent_route, transparent), (whir_route, whir_golden)) in [
        (
            &INPUT_LOOP,
            ("input_loop_transparent", &INPUT_LOOP_TRANSPARENT),
            ("input_loop_whir", &INPUT_LOOP_WHIR),
        ),
        (
            &INPUT_LOOP,
            (
                "input_loop_transparent_public",
                &INPUT_LOOP_TRANSPARENT_PUBLIC,
            ),
            ("input_loop_whir_public", &INPUT_LOOP_WHIR_PUBLIC),
        ),
        (
            &RECURSION,
            ("recursion_transparent", &RECURSION_TRANSPARENT),
            ("recursion_whir", &RECURSION_WHIR),
        ),
        (
            &LARGE_LOOP,
            ("large_loop_transparent", &LARGE_LOOP_TRANSPARENT),
            ("large_loop_whir", &LARGE_LOOP_WHIR),
        ),
    ] {
        audit_native::<TransparentBits>(
            transparent_route,
            fixture,
            transparent,
            &(),
            &mut shortfalls,
        );
        audit_native::<WhirBits>(whir_route, fixture, whir_golden, &whir, &mut shortfalls);
    }

    let keccak = crate::keccak::mixed_keccak_gate_fixture();
    let zicclsm = crate::keccak::mixed_keccak_fixture(Configuration::RV64I.with(Addon::Zicclsm));
    let bitz = default_gate_fixture();
    let bigint = crate::bigint_slice::bigint_gate_inputs();
    let joint = crate::bigint_slice::bigint_with_m_gate_inputs();
    macro_rules! inputs {
        ($fixture:ident) => {
            (
                &$fixture.preprocessing,
                &$fixture.statement,
                &$fixture.witness,
            )
        };
    }
    for (route, (preprocessing, statement, witness)) in [
        (KECCAK, inputs!(keccak)),
        (ZICCLSM, inputs!(zicclsm)),
        (BITZ, inputs!(bitz)),
        (BIGINT, inputs!(bigint)),
        ("B0 M + Xbigint", inputs!(joint)),
    ] {
        let ((proof, tape), log) = capture(|| {
            prove_with_transcript(
                preprocessing,
                statement,
                witness,
                &BinaryJoltBackend::optimized(),
            )
            .unwrap()
        });
        let joint = route == "B0 M + Xbigint";
        let observed = audit_registered(
            route,
            preprocessing.verifier(),
            statement,
            &proof,
            &tape,
            &log,
            &mut shortfalls,
        );
        if joint {
            let mut nonces = log
                .iter()
                .filter(|i| i.label == "integer.prime" && i.kind == "nonce");
            assert_eq!(nonces.next().unwrap().range.len(), 8);
            assert!(nonces.next().is_none());
        }
        assert!(observed.is_empty(), "{route}: {observed:?}");
    }

    assert!(shortfalls.is_empty(), "{shortfalls:?}");
}

pub(crate) fn public_m_and_bigint_replay() {
    let prepared = crate::bigint_slice::bigint_with_m_gate_inputs();
    let proof = prove_registered(
        &prepared.preprocessing,
        &prepared.statement,
        &prepared.witness,
    );
    audit_whir(
        "route_6_public_m_and_bigint",
        prepared.preprocessing.verifier(),
        &prepared.statement,
        &proof,
    )
    .unwrap();
}
