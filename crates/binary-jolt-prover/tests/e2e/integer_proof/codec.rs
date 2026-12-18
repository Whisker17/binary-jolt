//! Standalone arithmetic and coverage proofs shared with the wire and grinding suites.
use super::{fixture, wire};
use crate::bitz::support::{checked, fixture_admission, guest, integer, Prepared, RV64IM};
use binary_jolt_arith::integer::{MOpcode, Record, ViewKind};
use binary_jolt_arith::{Configuration, LOG_SHEET_COLUMNS};
use binary_jolt_integer::Residue;
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::bitz::auxiliary::{commit, open};
use binary_jolt_prover::bitz::exponent::{prove as prove_exponent, BitzWitness};
use binary_jolt_prover::bitz::front::prove_with_integer;
use binary_jolt_prover::bitz::piop::{prove as prove_piop, Witness};
use binary_jolt_prover::bitz::sparse::{fixture_members, prologue};
use binary_jolt_prover::stages::hosted::prove_standalone;
use binary_jolt_prover::test_programs::asm;
use binary_jolt_transcript::schedule::Item;
use binary_jolt_transcript::LaneKeccak;
use binary_jolt_verifier::admission::Admission;
use binary_jolt_verifier::bitz::auxiliary::{self, reduce::AuxMember, AuxSource};
use binary_jolt_verifier::bitz::bridge::certificate::PointerCertificate;
use binary_jolt_verifier::bitz::bridge::claims::SourceId;
use binary_jolt_verifier::bitz::bridge::committed::CoverageProof;
use binary_jolt_verifier::bitz::exponent::{self, PublicInput};
use binary_jolt_verifier::bitz::leaves::{
    combine, query_tensor, CompiledLeaves, Piece, PieceClass, PieceWeight,
};
use binary_jolt_verifier::bitz::piop::{
    self, IntegerLayout, PiopError, Side, INNER_DEGREE, OUTER_DEGREE,
};
use binary_jolt_verifier::bitz::plan::{BitzPlan, BitzVersion, IntegerClass, PrimeSource};
use binary_jolt_verifier::bitz::prime;
use binary_jolt_verifier::bitz::proof::{
    ArithmeticProof, AuxiliaryProof, IntegerContext, IntegerProof,
};
use binary_jolt_verifier::bitz::sparse::{SparseGeometry, SparsePrologue};
use binary_jolt_verifier::error::ProofDecodeError;
use binary_jolt_verifier::points::equality_table;
use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::stages::hosted::{verify_standalone, HostSchedule, HostedMember};
use binary_jolt_verifier::stages::reduce::cycles::columns::ColumnsClaim;
use binary_jolt_verifier::transcript::BinaryJoltTranscript;
use binary_jolt_verifier::whir::WhirBits;
use jolt_field::F128;
use jolt_sumcheck::{round_pow_bits, CompressedSumcheckProof};
use jolt_transcript::{protocol_tag, verifier_transcript};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

const SESSION: &[u8] = b"integer-proof-codec";
const LHS: u64 = (-21i64) as u64;
const RHS: u64 = 3;

pub(crate) fn prepare(
    ops: &[MOpcode],
    configuration: Configuration,
    admission: &Admission,
    padded_log_t: Option<u8>,
) -> Prepared {
    let mut words = guest::operands(LHS as i32, RHS as i32);
    words.extend(ops.iter().map(|&op| guest::instruction(op, 10)));
    words.push(asm::jolt_success());
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    fixture::prepare_elf_padded_with_scheme::<WhirBits>(
        &elf,
        configuration,
        ProgramMode::Public,
        &[],
        (),
        padded_log_t,
        admission,
    )
}

fn witness(ops: &[MOpcode]) -> Witness {
    let mut witness = Witness::default();
    for &op in ops {
        witness.records[op as usize].push(op.encode(LHS, RHS));
    }
    witness
}

/// Catalog views give table zero independently of the prover's packing kernel.
fn bits(layout: &IntegerLayout, witness: &Witness) -> Vec<u64> {
    let mut bits = vec![0; (1usize << layout.log_bits()).div_ceil(64)];
    for rectangle in layout.rectangles() {
        let block = layout.blocks()[rectangle.block];
        let opcode = block.opcode().unwrap();
        for slot in 0..1usize << block.log_capacity {
            let record = witness.records[opcode as usize]
                .get(slot)
                .copied()
                .unwrap_or_else(|| opcode.dummy());
            for view in opcode.class().views() {
                let value = view.kind.value(opcode.width(), &record);
                for bit in 0..view.kind.width(opcode.width()) {
                    let logical = view.offset + bit;
                    if logical >= rectangle.first_bit
                        && logical - rectangle.first_bit < 1 << rectangle.log_width
                        && value >> bit & 1 != 0
                    {
                        let at = rectangle.offset as usize
                            + (slot << rectangle.log_width)
                            + (logical - rectangle.first_bit) as usize;
                        bits[at / 64] |= 1 << (at % 64);
                    }
                }
            }
        }
    }
    bits
}

fn vertex(value: usize, log: usize) -> Vec<F128> {
    (0..log)
        .map(|bit| F128::from_raw(((value >> bit) & 1) as u128))
        .collect()
}

fn source_word(class: PieceClass, record: &Record) -> u64 {
    match class {
        PieceClass::Native { source, .. } => match source {
            SourceId::Rs1Value => record.rs1,
            SourceId::Rs2Value => record.rs2,
            SourceId::RdOut => record.rd,
            SourceId::ShouldBranch => u64::from(record.zero_divisor),
            SourceId::JalrLowBit => u64::from(record.overflow),
            SourceId::KeysDiffer => u64::from(record.keys_differ),
            SourceId::RdPreValue
            | SourceId::Rs1Hi
            | SourceId::Rs2Hi
            | SourceId::RdPreHi
            | SourceId::Branch
            | SourceId::Position(_)
            | SourceId::PositionOneHot(_)
            | SourceId::Advice
            | SourceId::Imm
            | SourceId::RamPre
            | SourceId::RamPost
            | SourceId::GlobalTag
            | SourceId::BigintLane => panic!("not a catalog logical source"),
        },
        PieceClass::Advice(_) => record.advice,
        PieceClass::BigintAdvice { .. } | PieceClass::BigintNative { .. } => {
            panic!("M fixture has no bigint records")
        }
        PieceClass::Quotient(op) => ViewKind::Quotient.value(op.width(), record),
        PieceClass::Gap(op) => {
            ViewKind::GapWithZero.value(op.width(), record) & (op.width().mask() >> 1)
        }
        PieceClass::Auxiliary(_) => panic!("auxiliary table has no architectural record"),
    }
}

fn piece_value(
    piece: &Piece,
    layout: &IntegerLayout,
    witness: &Witness,
    tables: &BitzWitness<'_>,
) -> F128 {
    match &piece.weight {
        PieceWeight::Original(weight) => {
            let opcode = match piece.class {
                PieceClass::Native { opcode, .. }
                | PieceClass::Advice(opcode)
                | PieceClass::Quotient(opcode)
                | PieceClass::Gap(opcode) => opcode,
                PieceClass::BigintAdvice { .. } | PieceClass::BigintNative { .. } => {
                    panic!("M fixture has no bigint records")
                }
                PieceClass::Auxiliary(_) => panic!("auxiliary piece has original weight"),
            };
            let (_, block) = layout.m_blocks().find(|&(op, _)| op == opcode).unwrap();
            (0..1usize << block.log_capacity)
                .map(|slot| {
                    let record = witness.records[opcode as usize]
                        .get(slot)
                        .copied()
                        .unwrap_or_else(|| opcode.dummy());
                    let word = source_word(piece.class, &record);
                    (0..64)
                        .filter(|bit| word >> bit & 1 != 0)
                        .map(|bit| {
                            weight
                                .evaluate(&vertex(slot, block.log_capacity), &vertex(bit, 6))
                                .unwrap()
                        })
                        .sum::<F128>()
                })
                .sum()
        }
        PieceWeight::Offsets(_) => panic!("M fixture has no bigint offsets"),
        PieceWeight::Auxiliary(terms) => terms
            .iter()
            .map(|term| {
                let table = tables.table(term.table).unwrap();
                let columns = equality_table(&term.columns).unwrap();
                (0..term.rows.len() * columns.len())
                    .filter(|&at| table[at / 64] >> (at % 64) & 1 != 0)
                    .map(|at| term.rows[at % term.rows.len()] * columns[at / term.rows.len()])
                    .sum::<F128>()
            })
            .sum(),
    }
}

fn splits(
    compiled: &CompiledLeaves,
    layout: &IntegerLayout,
    witness: &Witness,
    tables: &BitzWitness<'_>,
) -> Vec<F128> {
    compiled
        .claims()
        .iter()
        .filter(|claim| claim.pieces().len() > 1)
        .flat_map(|claim| {
            claim
                .pieces()
                .iter()
                .map(|piece| piece_value(piece, layout, witness, tables))
        })
        .collect()
}

fn arithmetic(
    witness: &Witness,
    plan: &BitzPlan,
) -> (
    ArithmeticProof,
    CompressedSumcheckProof<F128>,
    Vec<u8>,
    u128,
) {
    let layout = IntegerLayout::new(&witness.counts()).unwrap();
    let mut transcript =
        jolt_transcript::prover_transcript::<LaneKeccak>(&protocol_tag(SESSION), &[0u8; 0]);
    let selected = prime::prove(
        &mut transcript,
        plan.schedule.prime,
        &BitzVersion::DEFAULT.sampler,
    )
    .unwrap();
    let q = selected.modulus.value();
    let proof = selected
        .modulus
        .with_lease(|fq| {
            let pool = fq.lease_pool(2).unwrap();
            let piop = prove_piop(&fq, &pool, &layout, witness, &mut transcript).unwrap();
            let tensor = query_tensor(&fq, &layout, &piop.query).unwrap();
            let input = PublicInput {
                prime: fq,
                tensor: &tensor.tensor,
                target: tensor.target,
                levels: &plan.schedule.levels,
            };
            let words = bits(&layout, witness);
            let tables = BitzWitness::new(&input, &words).unwrap();
            let source = AuxSource::new(&plan.schedule.levels, plan.schedule.aux.as_ref()).unwrap();
            let committed = source.clone().map(|source| {
                let rows = tables.rows().unwrap();
                commit(source, rows, &mut transcript).unwrap()
            });
            let exponent = prove_exponent(&input, &tables, &mut transcript).unwrap();
            let compiled = combine(
                &layout,
                &plan.schedule.levels,
                &exponent.claims,
                &mut transcript,
            )
            .unwrap();
            let splits = splits(&compiled, &layout, witness, &tables);
            let bound = compiled.bind(&splits, &mut transcript).unwrap();
            let (normalized, decoder) = bound.split_decoder();
            let normalized = normalized.normalize_endpoints(Default::default()).unwrap();
            let geometry = SparseGeometry::new(
                &layout,
                decoder.len(),
                source.as_ref().map(AuxSource::variables),
            )
            .unwrap();
            let (prologue_nonce, prologue) =
                prologue(&layout, &geometry, &decoder, &mut transcript).unwrap();
            let mut members = fixture_members(&prologue, witness).unwrap();
            if let Some((_, committed)) = &committed {
                members.push(
                    committed
                        .member(&normalized.auxiliary, &mut transcript)
                        .unwrap(),
                );
            }
            let schedule =
                HostSchedule::standalone(&geometry.degrees().collect::<Vec<_>>()).unwrap();
            let (rounds, outcomes) =
                prove_standalone(members, schedule.into_schedule(), &mut transcript).unwrap();
            let sparse_endpoints = prologue
                .members()
                .iter()
                .zip(&outcomes)
                .map(|(member, outcome)| {
                    member
                        .endpoint_shape()
                        .from_values(&outcome.output_claims)
                        .unwrap()
                })
                .collect();
            let auxiliary = committed.map(|(commitment, committed)| {
                let outcome = outcomes.last().unwrap();
                let partials = outcome.output_claims.as_slice().try_into().unwrap();
                let (column, row) = outcome.point.split_at(LOG_SHEET_COLUMNS);
                let claim = ColumnsClaim::new(column.to_vec(), row.to_vec(), partials);
                let opening = open(committed.into_pending(claim), &mut transcript).unwrap();
                AuxiliaryProof {
                    commitment,
                    partials,
                    opening,
                }
            });
            (
                ArithmeticProof {
                    prime_nonce: selected.nonce,
                    piop: piop.proof,
                    auxiliary,
                    partials: tables.terminal_partials().to_vec(),
                    exponent: exponent.bytes,
                    splits,
                    prologue_nonce,
                    sparse_endpoints,
                },
                rounds.proof,
            )
        })
        .unwrap();
    (proof.0, proof.1, transcript.narg_string().to_vec(), q)
}

fn verify_arithmetic(
    proof: &ArithmeticProof,
    rounds: &CompressedSumcheckProof<F128>,
    witness: &Witness,
    plan: &BitzPlan,
    narg: &[u8],
) {
    let layout = IntegerLayout::new(&witness.counts()).unwrap();
    let mut verifier = verifier_transcript::<LaneKeccak>(&protocol_tag(SESSION), &[0u8; 0], narg);
    let selected = prime::verify(
        &mut verifier,
        plan.schedule.prime,
        &BitzVersion::DEFAULT.sampler,
        proof.prime_nonce,
    )
    .unwrap();
    selected
        .with_lease(|fq| {
            assert_eq!(
                proof.piop.outer_nonce.is_some(),
                piop::draw_bits::<BinaryJoltTranscript>(layout.outer_draw_loss()).unwrap() != 0,
            );
            assert_eq!(
                proof.piop.inner_nonce.is_some(),
                piop::draw_bits::<BinaryJoltTranscript>(1).unwrap() != 0,
            );
            assert_eq!(
                proof.piop.outer.pow_nonces.len(),
                if round_pow_bits::<Residue<'_>, BinaryJoltTranscript>(OUTER_DEGREE).unwrap() == 0 {
                    0
                } else {
                    layout.log_slots()
                },
            );
            assert_eq!(
                proof.piop.inner.pow_nonces.len(),
                if round_pow_bits::<Residue<'_>, BinaryJoltTranscript>(INNER_DEGREE).unwrap() == 0 {
                    0
                } else {
                    layout.log_bits()
                },
            );
            let query = piop::verify(&fq, &layout, &proof.piop, &mut verifier).unwrap();
            let query = query_tensor(&fq, &layout, &query).unwrap();
            let input = PublicInput {
                prime: fq,
                tensor: &query.tensor,
                target: query.target,
                levels: &plan.schedule.levels,
            };
            let source = AuxSource::new(&plan.schedule.levels, plan.schedule.aux.as_ref()).unwrap();
            let committed = auxiliary::commit_session(
                source,
                proof.auxiliary.as_ref().map(|p| p.commitment.as_slice()),
                &mut verifier,
            )
            .unwrap();
            let claims =
                exponent::verify(&input, &proof.partials, &proof.exponent, &mut verifier).unwrap();
            let compiled = combine(&layout, &plan.schedule.levels, &claims, &mut verifier).unwrap();
            assert_eq!(proof.splits.len(), compiled.split_count());
            let bound = compiled.bind(&proof.splits, &mut verifier).unwrap();
            let (normalized, decoder) = bound.split_decoder();
            let normalized = normalized.normalize_endpoints(Default::default()).unwrap();
            let geometry = SparseGeometry::new(
                &layout,
                decoder.len(),
                committed.as_ref().map(|root| root.source().variables()),
            )
            .unwrap();
            let prologue = SparsePrologue::verify(
                &layout,
                &geometry,
                decoder.iter(),
                proof.prologue_nonce,
                &mut verifier,
            )
            .unwrap();
            let sparse = prologue.checks(&proof.sparse_endpoints).unwrap();
            let mut members = sparse
                .iter()
                .map(|check| check as &dyn HostedMember)
                .collect::<Vec<_>>();
            let auxiliary = committed
                .as_ref()
                .zip(proof.auxiliary.as_ref())
                .map(|(root, aux)| {
                    AuxMember::draw(
                        root.source(),
                        &normalized.auxiliary,
                        &aux.partials,
                        &mut verifier,
                    )
                    .unwrap()
                });
            if let Some(auxiliary) = &auxiliary {
                members.push(auxiliary);
            }
            let schedule =
                HostSchedule::standalone(&geometry.degrees().collect::<Vec<_>>()).unwrap();
            let endpoints = verify_standalone(
                "outer-fixture",
                &members,
                &schedule.into_schedule(),
                rounds,
                &mut verifier,
            )
            .unwrap();
            if let (Some(committed), Some(aux)) = (committed, &proof.auxiliary) {
                let pending = committed
                    .into_pending(&endpoints.last().unwrap().point, aux.partials)
                    .unwrap();
                auxiliary::open(pending, &aux.opening, &mut verifier).unwrap();
            }
        })
        .unwrap();
    verifier.check_eof().unwrap();
    assert_eq!(proof.piop.outer.rounds.len(), layout.log_slots());
    assert_eq!(proof.piop.inner.rounds.len(), layout.log_bits());
    assert_eq!(
        proof.piop.claims.len(),
        Side::ALL.len() * layout.equation_slots()
    );
    assert_eq!(
        proof.partials.len(),
        plan.schedule.levels.terminal().unwrap().columns()
    );
    let expected_endpoints = layout
        .m_blocks()
        .map(|(opcode, _)| {
            usize::from(opcode.class().comparison().is_some())
                + usize::from(IntegerClass::of_opcode(opcode).descriptor().decoder)
        })
        .sum::<usize>();
    assert_eq!(proof.sparse_endpoints.len(), expected_endpoints);
    assert_eq!(proof.auxiliary.is_some(), plan.schedule.aux.is_some());
    assert_eq!(
        exponent::proof::read_prefix::<BinaryJoltTranscript>(
            &proof.exponent,
            &plan.schedule.levels
        )
        .unwrap(),
        proof.exponent.len()
    );
}

pub(crate) fn native(ops: &[MOpcode], padded_log_t: Option<u8>) -> (Prepared, Vec<u8>, Vec<Item>) {
    let admission = fixture_admission(RV64IM, ProgramMode::Public);
    let prepared = prepare(ops, RV64IM, &admission, padded_log_t);
    let (proof, log) = wire::capture(|| {
        prove_with_integer(
            &prepared.preprocessing,
            &prepared.statement,
            &prepared.witness,
            &BinaryJoltBackend::optimized(),
        )
        .unwrap()
    });
    integer(&prepared, &proof).unwrap();
    (prepared, proof, log)
}

pub(crate) fn with_proof(
    ops: &[MOpcode],
    inspect: impl FnOnce(&IntegerProof, &IntegerContext<'_>),
) -> (IntegerProof, Option<PrimeSource>) {
    let (prepared, native, log) = native(ops, None);
    let checked = checked(&prepared, &native);
    let witness = witness(ops);
    let placement = checked.families().integer_placement().unwrap();
    let context = checked.integer_context().unwrap();
    let values = |label, kind| {
        wire::ranges(&log, label, kind)
            .flat_map(|range| wire::values(&native, range))
            .collect::<Vec<_>>()
    };
    let mut cycles = values("router.cycles", "output");
    let reads = cycles.split_off(cycles.len() - context.prepared().read_plan().len());
    let weights = cycles.split_off(cycles.len() - (context.prepared().record_draws() - 1));
    let outputs = placement
        .pointer()
        .map(|_| {
            let mut bytecode = values("memory.bytecode", "output");
            bytecode.split_off(bytecode.len() - PointerCertificate::planned_read_count(placement))
        })
        .into_iter()
        .collect();
    let coverage = CoverageProof {
        counts: *placement.counts(),
        exit: if placement.pointer().is_some() {
            values("router.slots", "exit")[0]
        } else {
            F128::default()
        },
        weights,
        reads,
        outputs,
        coverage: values("integer.coverage", "fields"),
    };
    assert_eq!(coverage.counts, witness.counts());
    let plan = context.prepared().plan().cloned();
    let arithmetic = plan.as_ref().map(|plan| arithmetic(&witness, plan));
    let proof = IntegerProof {
        registration: checked.families().registration_digest(),
        arithmetic: arithmetic.as_ref().map(|(proof, _, _, _)| proof.clone()),
        coverage,
    };
    let bytes = proof.encode(&context).unwrap();
    let decoded = IntegerProof::decode(&bytes, &context).unwrap();
    assert_eq!(decoded.encode(&context).unwrap(), bytes);
    assert_eq!(decoded, proof);
    let active = placement.pointer().is_some();
    assert_eq!(decoded.coverage.coverage.len(), usize::from(active));
    assert_eq!(
        decoded.coverage.reads.len(),
        context.prepared().read_plan().len()
    );
    assert_eq!(
        decoded
            .coverage
            .outputs
            .iter()
            .map(Vec::len)
            .collect::<Vec<_>>(),
        active
            .then(|| PointerCertificate::planned_read_count(placement))
            .into_iter()
            .collect::<Vec<_>>()
    );
    if let (Some(plan), Some((arithmetic_proof, rounds, narg, q))) = (&plan, arithmetic) {
        verify_arithmetic(&arithmetic_proof, &rounds, &witness, plan, &narg);
        if let PrimeSource::Sampled { high, .. } = plan.schedule.prime {
            let mut changed = proof.clone();
            let arithmetic = changed.arithmetic.as_mut().unwrap();
            let value = arithmetic
                .piop
                .claims
                .iter_mut()
                .find(|value| value.checked_add(q).is_some_and(|sum| sum < high))
                .unwrap();
            *value += q;
            let encoded = changed.encode(&context).unwrap();
            let decoded = IntegerProof::decode(&encoded, &context).unwrap();
            let mut verifier =
                verifier_transcript::<LaneKeccak>(&protocol_tag(SESSION), &[0u8; 0], &narg);
            let selected = prime::verify(
                &mut verifier,
                plan.schedule.prime,
                &BitzVersion::DEFAULT.sampler,
                decoded.arithmetic.as_ref().unwrap().prime_nonce,
            )
            .unwrap();
            assert_eq!(selected.value(), q);
            selected
                .with_lease(|fq| {
                    assert_eq!(
                        piop::verify(
                            &fq,
                            &IntegerLayout::new(&witness.counts()).unwrap(),
                            &decoded.arithmetic.as_ref().unwrap().piop,
                            &mut verifier
                        ),
                        Err(PiopError::Encoding)
                    );
                })
                .unwrap();
        }
    }
    assert_eq!(
        IntegerProof::decode(&[bytes.as_slice(), &[0]].concat(), &context),
        Err(ProofDecodeError::TrailingBytes)
    );
    if ops == [MOpcode::MUL] {
        for prefix in 0..bytes.len() {
            assert!(
                IntegerProof::decode(&bytes[..prefix], &context).is_err(),
                "prefix {prefix}"
            );
        }
    }
    inspect(&decoded, &context);
    (decoded, plan.as_ref().map(|p| p.schedule.prime))
}
