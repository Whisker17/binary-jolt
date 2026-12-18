//! Generated batch windows and the transcript event schedule of complete proofs.

use crate::{
    support::{self, Event, RecordedTranscriptExt},
    wire,
};
use binary_jolt_arith::Layout;
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    commitment::transparent::TransparentBits,
    prover::{prove, prove_with_transcript},
};
use binary_jolt_verifier::{
    claims::{image_init::ImageInitEvalSymbolic, router_short_lane::RouterShortLaneSymbolic},
    grinding::VectorProver,
    proof::{geometry, inspect, inspect_checked},
    public::ram_init,
    stages::{
        memory::bytecode::MemoryBytecodeBatchSumchecks,
        memory::image::MemoryImageBatchSumchecks,
        memory::read::MemoryReadBatchSumchecks,
        memory::value::MemoryValueBatchSumchecks,
        memory::{
            bytecode as memory_bytecode, image as memory_image, read as memory_read,
            value as memory_value,
        },
        reduce::cycles as reduce_cycles,
        reduce::cycles::ReduceCyclesBatchSumchecks,
        router::cycles::RouterCyclesBatchSumchecks,
        router::{cycles as router_cycles, slots as router_slots},
        spartan::lane as spartan_outer,
        spartan::lane::SpartanLaneBatchSumchecks,
    },
    transcript::RecordedTranscript,
    verifier::{read_router, replay_bytes, verify, ByteAdmission, Single, VerifyRequest},
};
use jolt_field::{CanonicalBytes, F128};
use jolt_protocol_traits::expr::SymbolicSumcheck;
use jolt_sumcheck::BatchPrelude;
use jolt_verifier::stages::relations::ConcreteSumcheck;
use serde_json::Value;
use std::slice::Iter;

fn expect_word(events: &mut Iter<'_, Event>, value: u64) {
    assert_eq!(
        events.next(),
        Some(&Event::Absorb(value.to_le_bytes().to_vec()))
    );
}
fn expect_field(events: &mut Iter<'_, Event>, value: F128) {
    let mut body = vec![0; 16];
    value.to_bytes_le(&mut body);
    assert_eq!(events.next(), Some(&Event::Absorb(body)));
}
fn expect_fields(events: &mut Iter<'_, Event>, values: &[F128]) {
    let mut body = vec![0; 16 * values.len()];
    for (value, bytes) in values.iter().zip(body.as_chunks_mut::<16>().0) {
        value.to_bytes_le(bytes);
    }
    if !values.is_empty() {
        assert_eq!(events.next(), Some(&Event::Absorb(body)));
    }
}
fn expect_challenges(events: &mut Iter<'_, Event>, count: usize) {
    let mut seen = 0;
    while seen < count {
        let Some(Event::Challenges(values)) = events.next() else {
            panic!("expected a field draw")
        };
        assert_ne!(values.as_slice(), []);
        seen += values.len();
    }
    assert_eq!(seen, count);
}
fn expect_nonce(events: &mut Iter<'_, Event>, nonces: &mut Iter<'_, u64>) {
    expect_word(events, *nonces.next().unwrap());
    assert_eq!(events.next(), Some(&Event::Squeeze(8)));
}

/// Rounds and degree of each batch, then each member's first round and round count.
type Reference = ([usize; 8], [usize; 8], [Vec<(usize, usize)>; 8]);

fn reference(log_ram: usize, log_image: usize, reduce_degree: usize) -> Reference {
    let read = 22 + log_ram;
    (
        [28, 17, 22, read, log_image, 22, 20, 22],
        [3, 2, 5, 3, 2, 4, 2, reduce_degree],
        [
            vec![(0, 28)],
            vec![(0, 17)],
            vec![(0, 22); 5],
            vec![(read - 27, 27), (0, read), (0, log_ram)],
            vec![(0, log_image)],
            vec![(0, 22); 2],
            vec![(0, 20)],
            vec![(0, 22); 4],
        ],
    )
}

// Read present members in declaration order before geometry reduces their degrees to a maximum.
macro_rules! assert_degrees {
    ($batch:ident, $expected:expr, batch = $name:ident, label = $label:literal,
     aggregates = $aggregates:tt, shape = $shape:ident,
     members = [$({name: $field:ident, relation: $relation:ident, presence: $presence:ident},)+]) => {{
        let degrees = [$(assert_degrees!(@member $batch.$field $presence)),+];
        assert_eq!(degrees.into_iter().flatten().collect::<Vec<_>>(), $expected, $label);
    }};
    (@member $batch:ident.$field:ident required) => {
        Some($batch.$field.degree())
    };
    (@member $batch:ident.$field:ident optional) => {
        $batch.$field.as_ref().map(|member| member.degree())
    };
}

// keep: (c) the generated batch schedule has the specified rounds, degrees, windows and output counts
#[test]
fn generated_schedule_matches_both_reference_layouts() {
    let small = Layout::new(4, 5, 0).unwrap();
    for log_t in [0, usize::MAX] {
        assert!(MemoryReadBatchSumchecks::for_geometry(log_t, &small).is_err());
        assert!(MemoryValueBatchSumchecks::for_geometry(log_t, &small).is_err());
    }
    for (a, m, reduce_degree, elements, total_rounds) in
        [(20, 2, 6, 618, 175), (23, 22, 7, 689, 198)]
    {
        let schedule = geometry(22, 20, a, Some(m)).unwrap();
        let schedule: Vec<_> = schedule.hosts().map(|(_, batch)| batch).collect();
        let (rounds, degrees, windows) = reference(a, m, reduce_degree);
        assert_eq!(schedule.len(), rounds.len());
        for (i, batch) in schedule.iter().enumerate() {
            assert_eq!(
                (batch.max_num_vars, batch.max_degree),
                (rounds[i], degrees[i]),
                "batch {i}"
            );
            let members: Vec<_> = batch.members.iter().map(|m| m.windows[0]).collect();
            assert_eq!(members, windows[i], "batch {i}");
        }
        assert_eq!(
            schedule
                .iter()
                .map(|batch| batch.max_num_vars * batch.max_degree)
                .sum::<usize>(),
            elements
        );
        assert_eq!(
            schedule
                .iter()
                .map(|batch| batch.max_num_vars)
                .sum::<usize>(),
            total_rounds
        );
        let layout = Layout::new(20, a, 0).unwrap();
        let outer = SpartanLaneBatchSumchecks::<F128>::for_geometry(22).unwrap();
        let cycles = RouterCyclesBatchSumchecks::<F128>::for_geometry(22, &layout).unwrap();
        let read = MemoryReadBatchSumchecks::<F128>::for_geometry(22, &layout).unwrap();
        let value = MemoryValueBatchSumchecks::<F128>::for_geometry(22, &layout).unwrap();
        let bytecode = MemoryBytecodeBatchSumchecks::<F128>::for_geometry(22, &layout).unwrap();
        let reduce = ReduceCyclesBatchSumchecks::<F128>::for_geometry(22, &layout).unwrap();
        assert_eq!(outer.spartan_outer.degree(), 3);
        assert_eq!(RouterShortLaneSymbolic::new(()).degree(), 2);
        binary_jolt_verifier::router_cycles_batch_sumchecks_members!(assert_degrees cycles, [3, 5, 4, 5, 4],);
        binary_jolt_verifier::memory_read_batch_sumchecks_members!(assert_degrees read, [3; 3],);
        assert_eq!(ImageInitEvalSymbolic::new(m).degree(), 2);
        binary_jolt_verifier::memory_value_batch_sumchecks_members!(assert_degrees value, [4; 2],);
        assert_eq!(bytecode.bytecode_read_address.degree(), 2);
        binary_jolt_verifier::reduce_cycles_batch_sumchecks_members!(assert_degrees reduce, [6, reduce_degree, 2, 3],);

        // The instantiated batches place their members where the symbolic envelope does.
        for (i, concrete) in [
            (0, outer.geometry()),
            (2, cycles.geometry()),
            (3, read.geometry()),
            (4, MemoryImageBatchSumchecks::geometry_for_image(m)),
            (5, value.geometry()),
            (6, bytecode.geometry()),
            (7, reduce.geometry()),
        ] {
            let concrete = concrete.unwrap();
            assert_eq!(
                (concrete.max_num_vars, concrete.max_degree),
                (rounds[i], degrees[i]),
                "batch {i}"
            );
            assert!(
                concrete
                    .members
                    .iter()
                    .map(|member| &member.windows)
                    .eq(schedule[i].members.iter().map(|member| &member.windows)),
                "batch {i}"
            );
        }
        let wires = [
            outer
                .spartan_outer
                .symbolic()
                .expected_output_openings::<F128>()
                .len(),
            RouterShortLaneSymbolic::new(())
                .expected_output_openings::<F128>()
                .len(),
            cycles.output_claim_count(),
            read.output_claim_count(),
            ImageInitEvalSymbolic::new(m)
                .expected_output_openings::<F128>()
                .len(),
            value.output_claim_count(),
            bytecode.output_claim_count(),
            reduce.bits_reduction.wire_output_openings().len(),
        ];
        assert_eq!(wires, [3, 5, 18, 7, 256, 4, 257, 256]);
        assert_eq!(wires.into_iter().sum::<usize>(), 806);
    }
}

// keep: (c) all eight live batches use the member windows specified by the proof envelope
#[test]
fn concrete_member_windows_match_the_envelope_schedule_on_a_counting_loop() {
    let (statement, verifier, witness) = support::counting_loop();
    let preprocessing = verifier;
    let proof = prove(
        &preprocessing,
        &statement,
        &witness,
        &BinaryJoltBackend::optimized(),
    )
    .unwrap();
    let checked = inspect_checked(&proof, preprocessing.verifier(), &statement).unwrap();
    let schedule = geometry(
        checked.log_T(),
        checked.log_K_bytecode(),
        checked.log_K_ram(),
        checked.program_shape().log_image_words(),
    )
    .unwrap();
    let schedule: Vec<_> = schedule.hosts().map(|(_, batch)| batch).collect();
    let check_batch = |index: usize, concrete: BatchPrelude<F128>| {
        let envelope = schedule[index];
        assert_eq!(
            (concrete.max_num_vars, concrete.max_degree),
            (envelope.max_num_vars, envelope.max_degree),
            "batch index {index}",
        );
        assert_eq!(
            concrete
                .members
                .iter()
                .map(|member| member.windows.as_slice())
                .collect::<Vec<_>>(),
            envelope
                .members
                .iter()
                .map(|member| member.windows.as_slice())
                .collect::<Vec<_>>(),
            "member windows of batch index {index}",
        );
    };
    let header = inspect(&proof, preprocessing.verifier(), &statement).unwrap();
    let mut router = read_router::<_, RecordedTranscript>(&checked, &header, None, &[]).unwrap();
    let router_cycles_output = router.read_cycles(&checked).unwrap().output;
    let spartan_outer_output = router.outer;
    let router_slots_output = router.slots;
    let channel = &mut router.channel;
    let mut geometry_probe = binary_jolt_verifier::transcript::recorded_fixture(b"geometry-probe");
    let mut geometry_vectors = VectorProver::for_statement(checked.phase_plan().unwrap());
    check_batch(
        0,
        spartan_outer::verify::from_log_T(
            checked.log_T(),
            &mut geometry_probe,
            &mut geometry_vectors,
        )
        .unwrap()
        .geometry()
        .unwrap(),
    );
    check_batch(
        1,
        router_slots::verify::from_upstream(&checked, &spartan_outer_output)
            .unwrap()
            .batch
            .geometry()
            .unwrap(),
    );
    check_batch(
        2,
        router_cycles::verify::from_upstream(&checked, &spartan_outer_output, &router_slots_output)
            .unwrap()
            .batch
            .geometry()
            .unwrap(),
    );
    check_batch(
        3,
        memory_read::verify::from_upstream(
            &checked,
            &mut geometry_probe,
            &mut geometry_vectors,
            &router_slots_output,
            &router_cycles_output,
        )
        .unwrap()
        .batch
        .geometry()
        .unwrap(),
    );
    let memory_read_output = memory_read::verify::verify_stream(
        &checked,
        channel,
        &mut router.phases,
        &router_slots_output,
        &router_cycles_output,
    )
    .unwrap()
    .output;
    check_batch(
        4,
        MemoryImageBatchSumchecks::<F128>::geometry_for_image(
            checked.static_geometry().unwrap().log_image_words(),
        )
        .unwrap(),
    );
    let memory_image_output = memory_image::verify::verify_stream(
        &checked,
        channel,
        &router_slots_output,
        &memory_read_output,
    )
    .unwrap();
    check_batch(
        5,
        memory_value::verify::from_upstream(
            &checked,
            &router_slots_output,
            &memory_read_output,
            Some(&memory_image_output),
            &Default::default(),
            Default::default(),
            ram_init::evaluate_words,
        )
        .unwrap()
        .batch
        .geometry()
        .unwrap(),
    );
    let memory_value_output = memory_value::verify::verify_stream(
        &checked,
        channel,
        &router_slots_output,
        &memory_read_output,
        Some(&memory_image_output),
        &Default::default(),
        Default::default(),
        |_, _| None,
    )
    .unwrap();
    let bytecode_inputs = memory_bytecode::verify::from_upstream(
        &checked,
        &router_slots_output,
        &router_cycles_output,
        &memory_read_output,
        &memory_value_output,
        None,
    )
    .unwrap();
    check_batch(6, bytecode_inputs.batch.geometry().unwrap());
    let memory_bytecode_output = bytecode_inputs
        .verify_native_stream(&checked, channel)
        .unwrap();
    check_batch(
        7,
        reduce_cycles::verify::from_upstream(
            &checked,
            &router_slots_output,
            &router_cycles_output,
            &memory_read_output,
            &memory_value_output,
            &memory_bytecode_output,
        )
        .unwrap()
        .batch
        .geometry()
        .unwrap(),
    );
    // The full stream verifies the reduction and the committed opening together.
    verify(VerifyRequest::bytes(
        preprocessing.verifier(),
        &statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();
}

// keep: (d) every transcript event of a complete proof follows the specified order and frozen states
#[test]
fn complete_transcript_follows_the_prescribed_schedule() {
    let (statement, verifier, witness) = support::counting_loop();
    let preprocessing = verifier;
    let ((proof, prover), items) = wire::capture(|| {
        prove_with_transcript::<TransparentBits, RecordedTranscript>(
            &preprocessing,
            &statement,
            &witness,
            &BinaryJoltBackend::optimized(),
        )
        .unwrap()
    });
    let verified = replay_bytes::<RecordedTranscript, _>(VerifyRequest::bytes(
        preprocessing.verifier(),
        &statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();
    assert_eq!(prover.events(), verified.events());
    assert_eq!(prover.batch_states(), verified.batch_states());
    let n_ch = witness.layout().chunks().count();
    check_frozen_states(&verified);

    let t = usize::from(witness.trace_exponent().unwrap().get());
    let a = witness.layout().log_K_ram();
    let b = witness.layout().log_K_bytecode();
    assert_eq!(
        (
            t,
            b,
            a,
            preprocessing
                .key()
                .unwrap()
                .metadata()
                .geometry
                .log_image_words()
        ),
        (6, 3, 5, 2)
    );

    // The expected stream, written independently of generated batch metadata.
    let image = wire::ranges(&items, "memory.image", "input").collect::<Vec<_>>();
    assert_eq!(image.len(), 1);
    let image_input = wire::values(&proof, image[0].clone())[0];
    let start = verified.grinds().first().unwrap().event;
    let mut events = verified.events()[start..].iter();
    let aggregate = items
        .iter()
        .filter(|i| i.kind == "nonce")
        .map(|i| u64::from_le_bytes(proof[i.range.clone()].try_into().unwrap()))
        .collect::<Vec<_>>();
    let mut nonces = aggregate.iter();
    for (batch, label) in [
        "spartan.outer",
        "router.slots",
        "router.cycles",
        "memory.read",
        "memory.image",
        "memory.value",
        "memory.bytecode",
        "reduce.cycles",
    ]
    .into_iter()
    .enumerate()
    {
        let rounds = wire::ranges(&items, label, "fields").collect::<Vec<_>>();
        let outputs = wire::outputs(&proof, &items, label);
        assert_eq!(outputs.len(), [3, 5, 18, 7, 256, 4, 257, 256][batch]);
        let tau_lengths: &[usize] = match batch {
            0 => &[12],
            3 => &[5],
            _ => &[],
        };
        for &len in tau_lengths {
            expect_nonce(&mut events, &mut nonces);
            expect_challenges(&mut events, len);
        }
        // `reduce.cycles` draws `μ_c` per chunk after its seven coefficients.
        for _ in 0..[0, 2, 0, 3, 0, 2, 17, 7 + n_ch][batch] {
            assert!(matches!(events.next(), Some(Event::Challenges(_))));
        }
        if batch == 3 {
            expect_challenges(&mut events, 1);
        }
        let input_count = [1, 1, 5, 3, 1, 2, 1, 4][batch];
        if batch == 4 {
            expect_field(&mut events, image_input);
        }
        for _ in 0..input_count {
            assert!(matches!(events.next(), Some(Event::Challenges(_))));
        }
        assert_eq!(rounds.len(), [12, 17, 6, 11, 2, 6, 3, 6][batch]);
        for round in rounds {
            let coefficients = wire::values(&proof, round);
            assert_eq!(coefficients.len(), [3, 2, 5, 3, 2, 4, 2, 3][batch]);
            expect_fields(&mut events, &coefficients);
            expect_nonce(&mut events, &mut nonces);
            expect_challenges(&mut events, 1);
        }
        for value in outputs {
            expect_field(&mut events, value);
        }
        if matches!(batch, 4 | 6) {
            expect_challenges(&mut events, 8);
        }
    }
    assert_eq!(nonces.next(), None);
    expect_challenges(&mut events, 8);
    assert_eq!(events.next(), None);
    let after_6a = verified.batch_event_ends()[6] + 1;
    let draws: Vec<_> = verified.events()[after_6a..after_6a + 7 + n_ch]
        .iter()
        .map(|event| {
            if let Event::Challenges(value) = event {
                assert_eq!(value.len(), 1);
                value[0]
            } else {
                panic!("batch `reduce.cycles` scalar preceded by an absorption")
            }
        })
        .collect();
    let mut before_6b = verified.inner_at(after_6a);
    let batch = ReduceCyclesBatchSumchecks::<F128>::for_geometry(t, witness.layout()).unwrap();
    let challenges = batch.draw_challenges(&mut before_6b).unwrap();
    let bits = &challenges.bits_reduction;
    let ram = &challenges.ram_ra_product;
    assert_eq!(
        draws,
        vec![
            bits.variant_bits,
            bits.pos_ra_0,
            bits.pos_ra_1,
            bits.should_branch,
            bits.inc,
            ram.read,
            ram.val
        ]
        .into_iter()
        .chain(challenges.chunk_mirror.mu.iter().copied())
        .collect::<Vec<_>>()
    );
}

fn check_frozen_states(verified: &RecordedTranscript) {
    let vectors: Value =
        serde_json::from_str(include_str!("../vectors/digest_vectors.json")).unwrap();
    let frozen = &vectors["sha3"]["transcript"];
    assert_eq!(
        serde_json::json!(verified.batch_event_ends()),
        frozen["batch_ends"]
    );
    assert_eq!(
        verified.events().len() as u64,
        frozen["event_count"].as_u64().unwrap()
    );
    for (state, expected) in verified
        .batch_states()
        .iter()
        .zip(frozen["batch_states"].as_array().unwrap())
    {
        let lanes: Vec<_> = state
            .lanes
            .iter()
            .flat_map(|lane| lane.to_le_bytes())
            .collect();
        assert_eq!(hex::encode(lanes), expected["lanes"].as_str().unwrap());
        assert_eq!(
            state.absorb_pos as u64,
            expected["absorb_pos"].as_u64().unwrap()
        );
        assert_eq!(
            state.squeeze_pos as u64,
            expected["squeeze_pos"].as_u64().unwrap()
        );
    }
    assert_eq!(frozen["nonce_sites"], 65);
    assert_eq!(frozen["round_count_words"], 0);
    assert_eq!(frozen["fixed_width_rounds"], 63);
}
