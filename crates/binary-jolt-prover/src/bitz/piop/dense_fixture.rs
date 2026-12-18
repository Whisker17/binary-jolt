use crate::bitz::{
    piop::{prove, prove_packed, ProverError, Witness},
    witness::{packed_bits, PackedLogical, WitnessError},
};
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_integer::Modulus;
use binary_jolt_transcript::schedule::Output;
use binary_jolt_transcript::LaneKeccak;
use binary_jolt_verifier::bitz::piop::{verify, IntegerLayout, PiopProof};
use binary_jolt_verifier::proof::stream::Stream;
use binary_jolt_verifier::transcript::{BinaryJoltTranscript, Integers128, SessionTranscript};
use jolt_transcript::{
    protocol_tag, prover_transcript, verifier_transcript, KeepChallenges, ProverTranscript,
    ScriptedTranscript,
};

const Q: u128 = (1 << 118) - 5;

fn witness(opcode: MOpcode, live: usize) -> Witness {
    let mut witness = Witness::default();
    witness.records[opcode as usize] = (0..live)
        .map(|i| match i % 7 {
            0 => opcode.encode(u64::MAX, 0),
            1 => opcode.encode(i64::MIN as u64, u64::MAX),
            2 => opcode.encode(0xffff_ffff_8000_0000, u64::MAX),
            _ => opcode.encode(
                0x1234_5678_9abc_def0 ^ ((i as u64) << 40),
                0x0fed_cba9 + i as u64,
            ),
        })
        .collect();
    if live == 0 {
        let anchor = if opcode == MOpcode::MUL {
            MOpcode::MULHU
        } else {
            MOpcode::MUL
        };
        witness.records[anchor as usize].push(anchor.encode(7, 3));
    }
    witness
}

// keep: (b) matching class totals cannot excuse a skipped live rank or missing rectangles.
#[test]
fn supplied_m_schedule_requires_canonical_spans_and_rectangles() {
    let records = witness(MOpcode::DIVU, 2);
    let mut capacities = records.counts();
    capacities[MOpcode::DIVU as usize] = 3;
    let mut layout = IntegerLayout::new(&capacities).unwrap();
    layout
        .bind_bigint_counts(&records.counts(), &Default::default())
        .unwrap();
    let schedule = |blocks, rectangles| {
        IntegerLayout::from_schedule(
            layout.log_slots(),
            layout.log_bits(),
            layout.equation_slots(),
            blocks,
            rectangles,
        )
    };
    let mut split = layout.blocks().to_vec();
    assert_eq!([split[0].records, split[1].records], [2, 0]);
    split[0].records = 1;
    split[1].records = 1;
    let tag = protocol_tag(b"bitz-invalid-schedule");
    let preamble = Integers128::new(&[Q], 1).unwrap();
    Modulus::new(Q)
        .unwrap()
        .with_lease(|fq| {
            let pool = fq.lease_pool(2).unwrap();
            for bad in [
                schedule(&split, layout.rectangles()),
                schedule(layout.blocks(), &[]),
            ] {
                assert_eq!(packed_bits(&bad, &records), Err(WitnessError::Shape));
                let mut prover = prover_transcript::<LaneKeccak>(&tag, &preamble);
                assert!(matches!(
                    prove(&fq, &pool, &bad, &records, &mut prover),
                    Err(ProverError::Shape)
                ));
            }
        })
        .unwrap();
}

// keep: (b) proving must use the reserved third slot even when its live prefix is empty.
#[test]
fn reserved_m_proof_uses_bound_layout() {
    let mut records = witness(MOpcode::DIVU, 3);
    let mut layout = IntegerLayout::new(&records.counts()).unwrap();
    let tag = protocol_tag(b"bitz-reserved-prefix");
    let preamble = Integers128::new(&[Q], 1).unwrap();
    Modulus::new(Q)
        .unwrap()
        .with_lease(|fq| {
            let pool = fq.lease_pool(2).unwrap();
            for count in [2, 0] {
                records.records[MOpcode::DIVU as usize].truncate(count);
                layout
                    .bind_bigint_counts(&records.counts(), &Default::default())
                    .unwrap();
                let mut prover = prover_transcript::<LaneKeccak>(&tag, &preamble);
                let proved = prove(&fq, &pool, &layout, &records, &mut prover).unwrap();
                let mut verifier =
                    verifier_transcript::<LaneKeccak>(&tag, &preamble, prover.narg_string());
                assert_eq!(
                    verify(&fq, &layout, &proved.proof, &mut verifier).unwrap(),
                    proved.query
                );
                verifier.check_eof().unwrap();
            }
        })
        .unwrap();
}

fn assert_roundtrip(witness: &Witness) {
    let layout = IntegerLayout::new(&witness.counts()).unwrap();
    Modulus::new(Q)
        .unwrap()
        .with_lease(|fq| {
            let pool = fq.lease_pool(2).unwrap();
            let preamble = Integers128::new(&[Q], 1).unwrap();
            let tag = protocol_tag(b"bitz-piop-wire-roundtrip");
            let mut transcript: BinaryJoltTranscript =
                prover_transcript::<LaneKeccak>(&tag, &preamble);
            let mut emitted = Output::default();
            let logical = PackedLogical::new(&layout, witness).unwrap();
            let proved =
                prove_packed(&fq, &pool, &logical, &mut transcript, Some(&mut emitted)).unwrap();
            let wire = proved.proof.to_bytes().unwrap();
            assert_eq!(emitted.into_bytes(), wire);
            let proof = PiopProof::from_bytes(&wire, &layout).unwrap();
            let narg = transcript.narg_string();
            let mut verifier = verifier_transcript::<LaneKeccak>(&tag, &preamble, narg);
            let query = verify(&fq, &layout, &proof, &mut verifier).unwrap();
            verifier.check_eof().unwrap();
            assert_eq!(query, proved.query);
            assert_eq!(proof.to_bytes().unwrap(), wire);
            let mut bytes = Stream::new(&wire, 56);
            let mut verifier = verifier_transcript::<LaneKeccak>(&tag, &preamble, &[]);
            let query = verifier
                .integer_query_stream(&fq, &layout, &mut bytes)
                .unwrap();
            bytes.finish().unwrap();
            assert_eq!(query, proved.query);
        })
        .unwrap();
}

// Counts 1, 8 and 9 exercise scalar, full and odd prefix folds. Count 0
// omits the class and keeps a singleton of a different class in the layout.
#[test]
fn piop_wire_roundtrips_at_window_boundaries() {
    for opcode in MOpcode::ALL {
        for live in [0, 1, 8, 9] {
            assert_roundtrip(&witness(opcode, live));
        }
    }
    let mut mixed = Witness::default();
    for (i, opcode) in MOpcode::ALL.into_iter().enumerate() {
        mixed.records[opcode as usize] =
            witness(opcode, [1, 8, 9][i % 3]).records[opcode as usize].clone();
    }
    assert_roundtrip(&mixed);
}

// keep: (d) The caller binds geometry and counts once, before entering the PIOP.
#[test]
fn shared_outer_uses_previously_bound_geometry_and_counts() {
    let mut mixed = Witness::default();
    for (index, opcode) in MOpcode::ALL.into_iter().enumerate() {
        mixed.records[opcode as usize] =
            std::mem::take(&mut witness(opcode, index + 1).records[opcode as usize]);
    }
    let layout = IntegerLayout::from_shared(&mixed.counts(), 7, 9).unwrap();
    let tag = protocol_tag(b"bitz-piop-shared-outer-binding");
    let mut words = vec![
        layout.log_slots() as u128,
        layout.shared_width().unwrap() as u128,
    ];
    words.extend(mixed.counts().map(u128::from));
    let preamble = Integers128::new(&words, words.len()).unwrap();
    Modulus::new(Q)
        .unwrap()
        .with_lease(|fq| {
            let pool = fq.lease_pool(2).unwrap();
            let native = prover_transcript::<LaneKeccak>(&tag, &preamble);
            let mut prover = ScriptedTranscript::scripted_by(native, KeepChallenges);
            let proved = prove(&fq, &pool, &layout, &mixed, &mut prover).unwrap();
            let proof = PiopProof::from_bytes(&proved.proof.to_bytes().unwrap(), &layout).unwrap();
            assert!(prover
                .absorbed()
                .iter()
                .all(|message| message.len() != words.len() * 8));

            let narg = prover.narg_string();
            let native = verifier_transcript::<LaneKeccak>(&tag, &preamble, narg);
            let mut verifier = ScriptedTranscript::scripted_by(native, KeepChallenges);
            assert_eq!(
                verify(&fq, &layout, &proof, &mut verifier).unwrap(),
                proved.query
            );
            for word in 0..words.len() {
                let mut changed = words.clone();
                changed[word] ^= 1;
                let different = Integers128::new(&changed, words.len()).unwrap();
                let mut verifier = verifier_transcript::<LaneKeccak>(&tag, &different, narg);
                assert!(
                    verify(&fq, &layout, &proof, &mut verifier).is_err(),
                    "changing bound word {word} accepted"
                );
            }
        })
        .unwrap();
}

#[test]
fn piop_rejects_switching_row_layouts_with_the_same_wire_shape() {
    let witness = witness(MOpcode::MUL, 8);
    let counts = witness.counts();
    let per_class = IntegerLayout::new(&counts).unwrap();
    let shared = IntegerLayout::from_shared(&counts, 3, 8).unwrap();
    let tag = protocol_tag(b"bitz-piop-row-layout-switch");
    Modulus::new(Q)
        .unwrap()
        .with_lease(|fq| {
            let pool = fq.lease_pool(2).unwrap();
            for (layout, switched) in [(&per_class, &shared), (&shared, &per_class)] {
                let words = [Q, u128::from(layout.shared_width().is_some())];
                let preamble = Integers128::new(&words, 2).unwrap();
                let native = prover_transcript::<LaneKeccak>(&tag, &preamble);
                let mut prover = ScriptedTranscript::scripted_by(native, KeepChallenges);
                let proved = prove(&fq, &pool, layout, &witness, &mut prover).unwrap();
                let wire = proved.proof.to_bytes().unwrap();
                let proof = PiopProof::from_bytes(&wire, layout).unwrap();
                let narg = prover.narg_string();
                let native = verifier_transcript::<LaneKeccak>(&tag, &preamble, narg);
                let mut verifier = ScriptedTranscript::scripted_by(native, KeepChallenges);
                assert_eq!(
                    verify(&fq, layout, &proof, &mut verifier).unwrap(),
                    proved.query
                );
                let proof = PiopProof::from_bytes(&wire, switched).unwrap();
                let other = [Q, u128::from(switched.shared_width().is_some())];
                let preamble = Integers128::new(&other, 2).unwrap();
                let native = verifier_transcript::<LaneKeccak>(&tag, &preamble, narg);
                let mut verifier = ScriptedTranscript::scripted_by(native, KeepChallenges);
                assert!(verify(&fq, switched, &proof, &mut verifier).is_err());
            }
        })
        .unwrap();
}
