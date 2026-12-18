//! Sparse record-count headers, count-dependent sections and pinned recipes
//! across record populations, chunk roles and advice routes.

use binary_jolt_arith::Configuration;
use binary_jolt_prover::continuation::capacity::{CapacityPolicy, CapacityRule};
use binary_jolt_verifier::{
    admission::descriptor::{envelope::REGISTERED_PREFIX_BYTES, rows},
    advice::{AdvicePolicy, CheckedAdvisedExecution},
    bitz::{piop::IntegerLayout, prepared::PinnedArithmetic},
    continuation::Role,
    error::{BinaryJoltVerifierError, ProofDecodeError},
    format::{FormatError, ProofKind, PREFIX_BYTES},
    preprocessing::VerifierPreprocessing,
    proof::{
        admit_integer, admit_integer_chunk,
        header_probe::{self, Entries},
        inspect, inspect_checked,
        stream::{ProofReads, ReadSection},
        AdmittedInteger, Header,
    },
    statement::{PinnedIntegerRecipe, PinnedIntegerShape, Statement},
    transcript::RecordedTranscript,
    verifier::{
        observe_openings, replay_bytes, verify, ByteAdmission, Chunk, ObservedProof, Single,
        VerifyRequest,
    },
    whir::WhirBits,
};

use crate::{
    execute,
    matrix::{RV64IM, RV64I_XBIGINT},
    mixed_records::{Population, Traced, MIXED},
    prepare::{self, SingleFixture},
    record_block::RecordBlock,
};

#[path = "../rest/p1_count_header/matrix/committed_xbigint/inventory.rs"]
mod inventory;
#[expect(
    dead_code,
    reason = "the integer count offset serves other header suites"
)]
#[path = "../rest/p1_count_header/wire.rs"]
pub(super) mod wire;
use wire::advised_native_start;

const BOTH_PADDED: Population = population([5, 1], [3, 2]);
const M_ONLY: Population = population([5, 1], [0, 0]);
const BIGINT_ONLY: Population = population([0, 0], [3, 2]);
const BOTH_EXACT: Population = population([4, 1], [2, 2]);
const EMPTY: Population = population([0, 0], [0, 0]);

const fn population(m: [u64; 2], bigint: [u64; 2]) -> Population {
    Population { m, bigint }
}

struct Case<'a> {
    name: String,
    configuration: Configuration,
    population: Population,
    verifier: &'a VerifierPreprocessing<WhirBits>,
    statement: &'a Statement,
    common: Option<&'a CheckedAdvisedExecution>,
    proof: &'a [u8],
}

impl Case<'_> {
    fn advised(&self) -> bool {
        ProofKind::Advised.read(self.proof).is_ok()
    }

    fn read(&self, bytes: &[u8]) -> Result<(), BinaryJoltVerifierError> {
        match self.common {
            Some(common) => verify(VerifyRequest::chunk_bytes(
                self.verifier,
                self.statement,
                bytes,
                Chunk(Some(common)),
            ))
            .map(drop),
            None => verify(VerifyRequest::bytes(
                self.verifier,
                self.statement,
                bytes,
                ByteAdmission::Execution,
                Single(if self.advised() {
                    AdvicePolicy::Require
                } else {
                    AdvicePolicy::Forbid
                }),
            )),
        }
    }

    fn admit(
        &self,
        pinned: Option<PinnedIntegerRecipe>,
    ) -> Result<AdmittedInteger<'_, '_, WhirBits>, BinaryJoltVerifierError> {
        match self.common {
            Some(common) => admit_integer_chunk(
                self.proof,
                self.verifier,
                self.statement,
                Some(common),
                pinned,
            ),
            None => admit_integer(
                self.proof,
                self.verifier,
                self.statement,
                AdvicePolicy::Forbid,
                pinned,
            ),
        }
    }

    fn assert_disallowed(&self, error: &BinaryJoltVerifierError, kind: ProofKind) {
        assert!(
            matches!(
                error,
                BinaryJoltVerifierError::ProofDecode(ProofDecodeError::Format(
                    FormatError::DisallowedKind(id)
                )) if *id == kind as u8
            ),
            "{}: {error:?}",
            self.name
        );
    }

    fn assert_proof_shape(&self, error: &BinaryJoltVerifierError) {
        assert!(
            matches!(
                error,
                BinaryJoltVerifierError::ProofDecode(ProofDecodeError::ProofShape)
            ),
            "{}: {error:?}",
            self.name
        );
    }

    fn check(&self, occupied_schedule: &mut Option<PinnedArithmetic>) {
        if self.advised() {
            let error = verify(VerifyRequest::bytes(
                self.verifier,
                self.statement,
                self.proof,
                ByteAdmission::Execution,
                Single::default(),
            ))
            .unwrap_err();
            self.assert_disallowed(&error, ProofKind::Advised);
        }
        let mut wrong = self.proof.to_vec();
        wrong[PREFIX_BYTES - 1] = ProofKind::RegisteredNative as u8;
        self.assert_disallowed(&self.read(&wrong).unwrap_err(), ProofKind::RegisteredNative);

        let (reads, observed) =
            observe_openings(|| ProofReads::capture(|| self.read(self.proof))).unwrap();
        let [observed] = observed.as_slice() else {
            panic!("{}: expected one observed proof", self.name);
        };
        reads
            .replay(self.proof, || {
                if self.common.is_some() {
                    Ok(self.admit(None)?.header().body_offset())
                } else {
                    Ok(inspect(self.proof, self.verifier, self.statement)?.body_offset())
                }
            })
            .unwrap();
        let admitted;
        let single;
        let header = if self.common.is_some() {
            admitted = self.admit(None).unwrap();
            admitted.header()
        } else {
            single = inspect(self.proof, self.verifier, self.statement).unwrap();
            &single
        };
        self.check_sections(header, observed);
        self.check_header(header);
        if self.common.is_some() || self.name == "m.single.live" {
            self.check_pinned(occupied_schedule);
        }
    }

    fn check_sections(&self, header: &Header<'_>, observed: &ObservedProof) {
        let m = self.population.m_counts();
        let bigint = self.population.bigint_counts();
        let counts = header.counts().unwrap();
        let families = &observed.families;
        assert_eq!(counts.integer_counts, m);
        assert_eq!(counts.counts, bigint);
        let integer = families.integer_placement();
        assert_eq!(integer.is_some(), self.configuration.m());
        if let Some(placement) = integer {
            assert_eq!(placement.counts(), &m);
        }
        let placement = families.bigint_placement();
        assert_eq!(placement.is_some(), self.configuration.xbigint());
        let arithmetic = if let Some(placement) = placement {
            assert_eq!(placement.counts(), &bigint);
            for class in placement.classes() {
                let count = bigint[class.ordinal()];
                assert_eq!(class.live(), count);
                if let Some(ports) = class.ports() {
                    assert_eq!(1_u64 << ports.capacity_log(), count.next_power_of_two());
                }
            }
            families.record_arithmetic(None).is_some()
        } else {
            let admitted = self.admit(None).unwrap();
            let prepared = admitted.checked().prepared_integer().unwrap();
            prepared.plan().is_some()
        };
        let occupied = |counts: &[u64]| counts.iter().any(|&count| count > 0);
        assert_eq!(arithmetic, occupied(&m) || occupied(&bigint));
        assert_eq!(families.has_bigint_records(), occupied(&bigint));
        assert_eq!(observed.final_pc, header.final_pc());
        for table in ["trace", "bytecode"] {
            assert!(observed
                .openings
                .iter()
                .any(|opening| opening.table == table));
        }
    }

    /// Reads the header bytes at the offsets of the sparse layout, not the decoder's.
    fn check_header(&self, header: &Header<'_>) {
        let bytes = self.proof;
        let trace = header.advice().map_or(REGISTERED_PREFIX_BYTES, |advice| {
            advised_native_start(bytes, advice.identity.commitment().samples.len()) + 32
        });
        assert_eq!(bytes[trace], header.log_T().get());
        assert_eq!(bytes[trace + 1], header.log_K_ram());
        let start = trace + 2;
        let block = RecordBlock::read(bytes, start, header.records());
        let m = self.population.m_counts();
        let bigint = self.population.bigint_counts();
        let mut cursor = start + 1;
        for (base, configured, counts) in [
            (6_u8, self.configuration.m(), m.as_slice()),
            (19, self.configuration.xbigint(), bigint.as_slice()),
        ] {
            if !configured {
                continue;
            }
            for (class, &count) in counts.iter().enumerate() {
                let id = base + u8::try_from(class).unwrap();
                if count == 0 {
                    assert!(block.count(id).is_none());
                    continue;
                }
                let live = u32::try_from(count).unwrap();
                let capacity = if self.common.is_some() {
                    live.next_power_of_two()
                } else {
                    live
                };
                let field = block.count(id).unwrap();
                assert_eq!(bytes[cursor], id);
                assert_eq!(bytes[block.capacity(id).unwrap()], capacity.to_le_bytes());
                assert_eq!(bytes[field.clone()], live.to_le_bytes());
                cursor = field.end;
            }
        }
        // No other record is live, so the block ends with the last of these entries.
        assert_eq!(cursor, block.end);
        let entries = m.iter().chain(&bigint).filter(|&&count| count > 0).count();
        assert_eq!(cursor - start, 1 + 9 * entries);
        assert_eq!(&bytes[cursor..][..8], &header.final_pc().to_le_bytes());
        let end = cursor + 8;
        assert_eq!(header.body_offset(), end.next_multiple_of(8));
        assert!(bytes[end..header.body_offset()]
            .iter()
            .all(|&byte| byte == 0));
    }

    /// A pinned recipe is accepted only at the proof's own counts, layout and schedule.
    fn check_pinned(&self, occupied_schedule: &mut Option<PinnedArithmetic>) {
        let joint = self.statement.continuation.as_ref().zip(self.common);
        let original = self.admit(None).unwrap();
        let recipe = original.pinned_recipe();
        if original
            .header()
            .records()
            .iter()
            .any(|entry| entry.count().is_some_and(|count| count != entry.capacity()))
        {
            self.assert_proof_shape(&recipe.err().unwrap());
            return;
        }
        let recipe = recipe.unwrap();
        let shape = recipe.shape();
        let arithmetic = recipe.arithmetic();
        let build = |shape, arithmetic| match joint {
            Some((chunk, _)) => PinnedIntegerRecipe::from_continuation_image(
                shape,
                chunk.role(),
                chunk.index(),
                None,
                arithmetic,
            ),
            None => PinnedIntegerRecipe::from_image(shape, None, arithmetic),
        };
        // Runs the verifier and reports whether it decoded the proof, with its header probes.
        let run = |recipe: Result<_, ProofDecodeError>| {
            let mut decoded = false;
            let (result, entries) = header_probe::observe(|| {
                let recipe = recipe?;
                match joint {
                    Some((_, common)) => verify(
                        VerifyRequest::pinned_chunk(
                            self.verifier,
                            self.statement,
                            self.proof,
                            recipe,
                            common,
                        )
                        .on_decoded(|| decoded = true),
                    )
                    .map(drop),
                    None => verify(
                        VerifyRequest::bytes(
                            self.verifier,
                            self.statement,
                            self.proof,
                            ByteAdmission::PinnedInteger(recipe),
                            Single::default(),
                        )
                        .on_decoded(|| decoded = true),
                    ),
                }
            });
            (result, decoded, entries)
        };
        // An Xbigint schedule whose layout its plan does not place for the recipe's counts
        // fails to load. A loaded joint recipe is checked as soon as the shared reader
        // admits the counts, so a refused recipe reaches neither count-dependent geometry
        // nor the scheme decoder.
        let refuse = |recipe| {
            let (result, decoded, entries) = run(recipe);
            self.assert_proof_shape(&result.unwrap_err());
            assert!(!decoded, "{}", self.name);
            if joint.is_some() {
                assert_eq!(entries, Entries::default(), "{}", self.name);
            }
        };
        let (accepted, decoded, entries) = run(build(shape, arithmetic.cloned()));
        accepted.unwrap();
        assert!(decoded, "{}", self.name);
        assert!(
            entries.count_geometry > 0 && entries.scheme > 0,
            "{}",
            self.name
        );

        let mut changed = shape;
        changed.counts[0] += 1;
        refuse(build(changed, arithmetic.cloned()));
        let wrong_schedule = match arithmetic {
            Some(arithmetic) if joint.is_some() => {
                let _ = occupied_schedule.get_or_insert_with(|| arithmetic.clone());
                None
            }
            Some(arithmetic) => {
                let mut wrong = arithmetic.clone();
                wrong.layout = occupied_schedule.as_ref().unwrap().layout.clone();
                assert_ne!(wrong.layout, arithmetic.layout);
                Some(wrong)
            }
            None => Some(occupied_schedule.as_ref().unwrap().clone()),
        };
        refuse(build(shape, wrong_schedule));
        if self.name == "mixed.First.both-exact" {
            // The genuine identity, capacities, counts and plan with another layout: the
            // recipe does not load, so no reader builds geometry for it.
            let arithmetic = arithmetic.unwrap();
            let mut moved = arithmetic.clone();
            // The M-only layout of the same M counts, without the Xbigint blocks.
            moved.layout = IntegerLayout::new(&shape.counts).unwrap();
            assert_ne!(moved.layout, arithmetic.layout);
            let (loaded, entries) = header_probe::observe(|| build(shape, Some(moved)));
            assert!(matches!(loaded, Err(ProofDecodeError::ProofShape)));
            assert_eq!(entries, Entries::default());

            let wrong_ram = PinnedIntegerShape {
                log_K_ram: shape.log_K_ram + 1,
                ..shape
            };
            let mismatched = build(wrong_ram, Some(arithmetic.clone())).unwrap();
            let (result, entries) = header_probe::observe(|| self.admit(Some(mismatched)));
            self.assert_proof_shape(&result.err().unwrap());
            assert_eq!(entries, Entries::default(), "{}", self.name);
        }
    }
}

/// A Single whose declared capacities equal its counts.
fn exact_single(configuration: Configuration, population: Population) -> (SingleFixture, Vec<u8>) {
    let mut fixture = prepare::prepare_records(configuration, population);
    fixture.witness = fixture
        .witness
        .with_capacity_policy(CapacityPolicy::Rule(CapacityRule::Exact));
    let proof = execute::prove_in_current_pool(&fixture);
    (fixture, proof)
}

// keep: (d) proof headers, sections and pinned recipes agree with the sparse-wire oracle
#[test]
fn count_header_matrix_matches_selected_wire() {
    let row = rows::scoped_eth_block(MIXED).unwrap();
    let mut occupied_schedule = None;
    let check_single = |name: String, configuration, population, schedule: &mut _| {
        let (fixture, proof) = exact_single(configuration, population);
        Case {
            name,
            configuration,
            population,
            verifier: fixture.preprocessing.verifier(),
            statement: &fixture.statement,
            common: None,
            proof: &proof,
        }
        .check(schedule);
    };
    for (suffix, population) in [
        ("both-padded", BOTH_PADDED),
        ("m-only", M_ONLY),
        ("bigint-only", BIGINT_ONLY),
        ("both-exact", BOTH_EXACT),
        ("empty", EMPTY),
    ] {
        check_single(
            format!("mixed.single.{suffix}"),
            MIXED,
            population,
            &mut occupied_schedule,
        );
        let traced = Traced::scoped(&row, population, true);
        let (chunks, common) = traced.prove_joint().unwrap();
        for chunk in chunks {
            let role: Role = chunk.statement.continuation.as_ref().unwrap().role();
            Case {
                name: format!("mixed.{role:?}.{suffix}"),
                configuration: MIXED,
                population,
                verifier: traced.preprocessing.verifier(),
                statement: &chunk.statement,
                common: Some(&common),
                proof: &chunk.proof,
            }
            .check(&mut occupied_schedule);
        }
    }
    for (name, configuration, live) in [
        ("m", RV64IM, M_ONLY),
        ("xbigint", RV64I_XBIGINT, BIGINT_ONLY),
    ] {
        for (suffix, population) in [("live", live), ("empty", EMPTY)] {
            check_single(
                format!("{name}.single.{suffix}"),
                configuration,
                population,
                &mut occupied_schedule,
            );
        }
    }
}

// keep: (e) the verifier rejects the old one-sheet shape for a grown commitment
#[test]
fn grown_commitment_rejects_a_one_sheet_opening() {
    let prove = |bigint| {
        let fixture = prepare::prepare_records(RV64I_XBIGINT, population([0, 0], bigint));
        let proof = execute::prove_in_current_pool(&fixture);
        (fixture, proof)
    };
    let read = |fixture: &SingleFixture, proof: &[u8]| {
        verify(VerifyRequest::bytes(
            fixture.preprocessing.verifier(),
            &fixture.statement,
            proof,
            ByteAdmission::Execution,
            Single::default(),
        ))
    };
    let opening = |fixture, proof: &[u8]| {
        let reads = ProofReads::capture(|| read(fixture, proof)).unwrap();
        reads
            .replay(proof, || {
                Ok(
                    inspect(proof, fixture.preprocessing.verifier(), &fixture.statement)?
                        .body_offset(),
                )
            })
            .unwrap();
        reads.section_start(ReadSection::MainOpening).unwrap()
            ..reads
                .section_start(ReadSection::AuxiliaryOpening)
                .unwrap_or(proof.len())
    };
    let (one_sheet, native) = prove([5, 0]);
    let (grown, mut proof) = prove([5, 1]);
    let source = opening(&one_sheet, &native);
    let target = opening(&grown, &proof);
    drop(proof.splice(target, native[source].iter().copied()));
    assert!(read(&grown, &proof).is_err());
}

// keep: (d) the advised production Single round-trips and fits its component bounds
#[test]
fn production_block_single_stays_under_component_bounds() {
    let (fixture, proof) = exact_single(MIXED, BOTH_PADDED);
    let verifier = fixture.preprocessing.verifier();
    let request = || {
        VerifyRequest::bytes(
            verifier,
            &fixture.statement,
            &proof,
            ByteAdmission::Execution,
            Single(AdvicePolicy::Require),
        )
    };
    assert!(inspect(&proof, verifier, &fixture.statement)
        .unwrap()
        .advice()
        .is_some());
    verify(request()).unwrap();
    let checked = inspect_checked(&proof, verifier, &fixture.statement).unwrap();
    let _ = inventory::check(&checked, &proof, || {
        replay_bytes::<RecordedTranscript, _>(request())
    });
}
