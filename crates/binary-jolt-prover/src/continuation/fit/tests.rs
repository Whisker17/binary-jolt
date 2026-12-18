use super::*;
use crate::continuation::profile::generate::Target;
use crate::family::FamilyCallCounts;
use binary_jolt_arith::family::capacity::RecordType;
use binary_jolt_verifier::key::ProgramKey;
use binary_jolt_verifier::proof::header_probe;
use binary_jolt_verifier::whir::WhirBits;
use std::error::Error;

mod profiles;

const BLOCK_KEY: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../binary-jolt-verifier/src/statement/bigint/shapes/block-key.bin"
));

type FinalCut = (Result<FamilyDescriptor, BinaryJoltVerifierError>, usize);

fn pinned_chunk() -> Result<(VerifierPreprocessing<WhirBits>, ChunkCensus), Box<dyn Error>> {
    let admission = &shape_inputs::block_admission()?;
    let row = admission.selected_row();
    // Chunk 5 of block 26437503. The native counts select exponents 16, 16 and 17.
    let census = ChunkCensus {
        m: [268_843, 0, 0, 153_377, 0, 11_562, 0, 2, 0, 0, 0, 0, 0],
        bigint: [63_477, 26, 208, 26, 0, 0, 0, 0, 0, 0],
        calls: FamilyCallCounts {
            keccak: [0, 1 << 15],
            ..Default::default()
        },
        straddles: {
            let mut n = [0; RecordType::STRADDLE_CLASSES];
            n[0] = 1 << 15;
            n[RecordType::LOAD_CLASSES] = 1 << 16;
            n
        },
    };
    let program =
        ProgramKey::<WhirBits>::from_bytes_descriptor(&(), row.digest(), BLOCK_KEY, admission)?;
    let preprocessing = VerifierPreprocessing::committed(program, (), admission);
    Ok((preprocessing, census))
}

fn final_cut(
    preprocessing: &VerifierPreprocessing<WhirBits>,
    census: &ChunkCensus,
    log_K_ram: usize,
) -> Result<FinalCut, Box<dyn Error>> {
    let metadata = preprocessing.program().metadata();
    let layout = Layout::new_with_configuration(
        metadata.geometry.log_K_bytecode(),
        log_K_ram,
        metadata.lowest_address,
        metadata.profile.configuration(),
    )?;
    let (result, entries) = header_probe::observe(|| {
        place_families(preprocessing, &layout, 26, census, Some(Role::Middle))
    });
    Ok((result, entries.count_geometry))
}

// keep: (a) a final scoped cut places its live records at the block fixture RAM size
#[test]
fn final_scoped_cut_places_fixture_ram() -> Result<(), Box<dyn Error>> {
    let (preprocessing, census) = pinned_chunk()?;
    let (admitted, count_geometry) = final_cut(&preprocessing, &census, 25)?;
    assert!(admitted.is_ok(), "{admitted:?}");
    assert!(count_geometry > 0);
    Ok(())
}

// keep: (b) a valid final block cut can derive placement at a larger RAM size
#[test]
fn final_scoped_cut_places_larger_ram() -> Result<(), Box<dyn Error>> {
    let (preprocessing, census) = pinned_chunk()?;
    let (admitted, count_geometry) = final_cut(&preprocessing, &census, 26)?;
    let families = admitted?;
    assert!(families.integer_placement().is_some());
    assert!(count_geometry > 0);
    Ok(())
}

// keep: (d) the CPU stage reproduces the scoped descriptor and program key
#[test]
#[ignore = "python3 -B scripts/binary_jolt_regen.py --write cpu"]
fn export_production_shape_inputs() -> Result<(), Box<dyn Error>> {
    shape_inputs::export().map(|_| ())
}

use crate::prover::ProverPreprocessing;
#[path = "../../../tests/support/shape_inputs.rs"]
mod shape_inputs;

// keep: (c) both suites contribute maxima and every captured edge needs a legal exponent
#[test]
fn run_profile_generation_checks_every_edge() -> Result<(), Box<dyn Error>> {
    use crate::continuation::profile::{
        generate::{render, TABLE},
        EdgeRefusal,
    };

    use serde_json::{json, Value};

    let mut captures = Vec::new();
    for trace_bits in 23..=26 {
        for hash_suite in [1, 2] {
            let first = if hash_suite == 1 { 9 } else { 18 };
            let cuts = [first, 18 - first].into_iter().enumerate().map(|(index, count)| {
                let mut counts = [0; RecordType::COUNT];
                counts[0] = count;
                json!({
                    "counts": counts.as_slice(), "index": index, "role": if index == 0 { "First" } else { "Last" },
                    "rows": 20, "ram": 8, "entry_pc": index * 4, "exit_pc": (index + 1) * 4,
                    "image_extent": 32, "incoming_snapshot_bits": (index == 1).then_some(5),
                    "outgoing_snapshot_bits": (index == 0).then_some(5),
                    "highest_scalar_access": 32, "highest_port_access": null
                })
            }).collect::<Vec<_>>();
            let mut run = json!({
                "block": 123, "trace_bits": trace_bits, "hash_suite": hash_suite,
                "input_sha256": "a".repeat(64), "cut_source": "fixture", "horizon": 3,
                "public_words": 32, "initial_image_extent": 32, "advice_bytes": 0,
                "cuts": cuts
            });
            captures.push(run.to_string());
            if trace_bits < 25 {
                run["block"] = 456.into();
                for cut in run["cuts"].as_array_mut().ok_or("missing cuts")? {
                    cut["counts"][0] = 9.into();
                }
                captures.push(run.to_string());
            }
        }
    }
    let mut checks = 0;
    let corpus = captures.join("\n");
    let mut generate = |input: &str| {
        render(input, Target::Production, |_, _, profile, role, x, edge| {
            assert_eq!(profile.capacity(RecordType::GfMultiply(0)), Some(20));
            assert_eq!(profile.capacity(RecordType::StraddleStore(0)), Some(1));
            if let Some((run, cut)) = edge {
                profiles::check_entry(role, cut, 0)
                    .map_err(|error| EdgeRefusal::Verifier(Box::new(error)))?;
                assert_eq!(
                    (run.public_words, run.initial_image_extent, run.advice_bytes),
                    (32, 32, Some(0))
                );
                assert_eq!(
                    (
                        cut.image_extent,
                        cut.highest_scalar_access,
                        cut.highest_port_access
                    ),
                    (32, Some(32), None)
                );
                if x != 9 {
                    return Err(EdgeRefusal::Width);
                }
                checks += 1;
            }
            Ok(())
        })
    };
    let output = generate(&corpus)?;
    profiles::reject_changed_entry(&corpus, generate)?;
    assert_eq!(checks, 16);
    assert_eq!(output.len(), 1);
    for bits in 23..=26 {
        let expected = if bits < 25 { 0 } else { 2 };
        assert_eq!(
            output[TABLE].matches(&format!("log_T: {bits},")).count(),
            expected
        );
    }
    let mut calls = (0, 0);
    let measured = render(&corpus, Target::Measurement, |_, bits, _, _, _, edge| {
        assert!(matches!(bits, 23 | 24));
        if edge.is_some() {
            calls.1 += 1;
        } else {
            calls.0 += 1;
        }
        Ok(())
    })?;
    assert_eq!(calls, (48, 64));
    assert_eq!(measured.len(), 6);
    for bits in [23, 24] {
        for (suffix, high) in [("", 20), ("/123", 20), ("/456", 10)] {
            let file: Value = serde_json::from_str(&measured[&format!("log{bits}{suffix}.json")])?;
            assert_eq!(file["trace_bits"], bits);
            assert_eq!(file["capacities"][0], high);
        }
    }
    captures.reverse();
    assert_eq!(
        render(
            &captures.join("\n"),
            Target::Production,
            |_, _, _, _, _, _| Ok(())
        )?,
        output
    );
    for failing_role in [None, Some(Role::Middle)] {
        let error = render(&corpus, Target::Production, |_, _, _, role, _, edge| {
            if (edge.is_some() && failing_role.is_none()) || Some(role) == failing_role {
                Err(EdgeRefusal::Width)
            } else {
                Ok(())
            }
        })
        .err()
        .ok_or("invalid generation was accepted")?;
        let expected = if failing_role.is_none() {
            "block 123 cut 0"
        } else {
            "Middle"
        };
        assert!(error.to_string().contains(expected));
    }
    Ok(())
}

// keep: (d) only the prover table is written after both production setups pass every captured edge
#[test]
#[ignore = "bootstrap after rebuilding block-key.bin and converting the reference cuts"]
fn export_run_profiles() -> Result<(), Box<dyn Error>> {
    profiles::export(Target::Production)
}

// keep: (a) M1 takes explicit per-size and per-block files, independently of the production table
#[test]
#[ignore = "set BINARY_JOLT_M1_PROFILES_OUT for M1 after converting the 23 and 24 captures"]
fn export_measurement_profiles() -> Result<(), Box<dyn Error>> {
    profiles::export(Target::Measurement)
}

// keep: (d) a missing size, wrong descriptor digest or changed capacity must alter the checked-in table
#[test]
fn run_profiles_match_corpus() -> Result<(), Box<dyn Error>> {
    let expected = profiles::checked_in()?;
    assert_eq!(include_str!("../run_profiles_generated.rs"), expected);
    Ok(())
}

// keep: (d) preflight every corpus cut against block-key.bin when shape inputs are supplied
#[test]
#[ignore = "set BINARY_JOLT_SHAPES_ELF and BINARY_JOLT_SHAPES_PLAN"]
fn run_profiles_preflight_corpus_edges() -> Result<(), Box<dyn Error>> {
    let expected = profiles::preflight_checked_in()?;
    assert_eq!(include_str!("../run_profiles_generated.rs"), expected);
    Ok(())
}
