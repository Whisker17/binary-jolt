//! Committed program static-column order under `rv64i_zicclsm`. If a face's
//! column point were drawn before its columns were absorbed, a prover could
//! move the columns along the kernel of every public form the batches read
//! and still pass the static opening at that early point. The protocol order
//! rejects the same columns at the opening.
use super::zicclsm;
use crate::halt_columns::halt_column_weights;
use crate::support::{self, Event, Program, RecordedTranscript};
use crate::wire;
use binary_jolt_arith::Codec;
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::commitment::transparent::{TransparentBits, TransparentStaticOpening};
use binary_jolt_prover::prover::{prove_with_transcript, ProverPreprocessing};
use binary_jolt_verifier::commitment::{Face, FaceClaim, StaticOpening};
use binary_jolt_verifier::error::BinaryJoltVerifierError;

use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::proof::{inspect, inspect_checked};
use binary_jolt_verifier::public::bytecode::{BytecodeReadPoints, BytecodeWeights};
use binary_jolt_verifier::public::image_init::word_weights;
use binary_jolt_verifier::stages::memory::bytecode::Output as MemoryBytecodeBatchOutput;
use binary_jolt_verifier::stages::memory::image::Output as MemoryImageBatchOutput;
use binary_jolt_verifier::stages::{
    memory::bytecode as memory_bytecode, memory::image as memory_image,
    memory::read as memory_read, memory::value as memory_value,
};
use binary_jolt_verifier::statement::Statement;

use binary_jolt_verifier::transcript::with_recorded_absorb_override;
use binary_jolt_verifier::verifier::{verify, ByteAdmission, Single, VerifyRequest};
use jolt_field::{CanonicalBytes, Field, One, Zero, F128};
use jolt_transcript::{FieldTranscript, Transcript};
use std::cell::{Cell, RefCell};

type Faces = (
    MemoryImageBatchOutput,
    MemoryBytecodeBatchOutput,
    BytecodeReadPoints<F128>,
    BytecodeWeights<F128>,
);

/// Replays the verifier through batch `memory.bytecode`, returning both faces,
/// the public bytecode points, and the configured weights at the 17
/// coefficients drawn on the transcript the batch begins with.
fn faces(
    preprocessing: &ProverPreprocessing<TransparentBits>,
    statement: &Statement,
    proof: &[u8],
    recorded: &RecordedTranscript,
) -> Faces {
    let header = inspect(proof, preprocessing.verifier(), statement).unwrap();
    let checked = inspect_checked(proof, preprocessing.verifier(), statement).unwrap();
    let mut router = binary_jolt_verifier::verifier::read_router::<_, RecordedTranscript>(
        &checked,
        &header,
        None,
        &[],
    )
    .unwrap();
    let router_cycles_output = router.read_cycles(&checked).unwrap().output;
    let router_slots_output = router.slots;
    let channel = &mut router.channel;
    let memory_read_output = memory_read::verify::verify_stream(
        &checked,
        channel,
        &mut router.phases,
        &router_slots_output,
        &router_cycles_output,
    )
    .unwrap()
    .output;
    let memory_image_output = memory_image::verify::verify_stream(
        &checked,
        channel,
        &router_slots_output,
        &memory_read_output,
    )
    .unwrap();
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
    let inputs = memory_bytecode::verify::from_upstream(
        &checked,
        &router_slots_output,
        &router_cycles_output,
        &memory_read_output,
        &memory_value_output,
        None,
    )
    .unwrap();
    let relation = &inputs.batch.bytecode_read_address;
    let mut before = recorded.inner_at(channel.transcript.events().len());
    let challenges = inputs.batch.draw_challenges(&mut before).unwrap();
    let coefficients = &challenges.bytecode_read_address;
    assert_eq!(
        (
            coefficients.exit,
            coefficients.capture,
            coefficients.straddle
        ),
        (None, None, None)
    );
    let mut raw = recorded.inner_at(channel.transcript.events().len());
    let draws = (0..17)
        .map(|_| raw.challenge().unwrap())
        .collect::<Vec<F128>>();
    assert_eq!(
        [coefficients.imm, coefficients.kappa],
        [draws[0], draws[16]]
    );
    let weights = relation.public_weights(coefficients).unwrap();
    let points = relation.public_points().clone();
    let memory_bytecode_output = inputs.verify_native_stream(&checked, channel).unwrap();
    (memory_image_output, memory_bytecode_output, points, weights)
}

thread_local! {
    static SUBSTITUTED_COLUMNS: RefCell<Option<(usize, Vec<F128>)>> = const { RefCell::new(None) };
}
thread_local! {
    static ABSORB_INDEX: Cell<usize> = const { Cell::new(0) };
}

fn substitute_columns(bytes: &mut Vec<u8>) {
    let index = ABSORB_INDEX.with(|value| {
        let index = value.get();
        value.set(index + 1);
        index
    });
    SUBSTITUTED_COLUMNS.with(|cell| {
        if let Some((first, columns)) = cell.borrow().as_ref() {
            if let Some(column) = index
                .checked_sub(*first)
                .and_then(|offset| columns.get(offset))
            {
                assert_eq!(bytes.len(), 16);
                column.to_bytes_le(bytes.as_mut_slice());
            }
        }
    });
}

/// A nonzero vector in the kernel of `equations`, checked against each one.
fn null_vector(mut equations: Vec<Vec<F128>>, variables: usize) -> Vec<F128> {
    let mut pivots = Vec::new();
    for column in 0..variables {
        let row = pivots.len();
        let Some(pivot) = (row..equations.len()).find(|r| equations[*r][column] != F128::zero())
        else {
            continue;
        };
        equations.swap(row, pivot);
        let inverse = equations[row][column].inverse().unwrap();
        for value in &mut equations[row] {
            *value *= inverse;
        }
        let normalized = equations[row].clone();
        for (other, equation) in equations.iter_mut().enumerate() {
            if other != row {
                let scale = equation[column];
                for (value, pivot_value) in equation.iter_mut().zip(&normalized) {
                    *value -= scale * *pivot_value;
                }
            }
        }
        pivots.push(column);
    }
    let free = (0..variables)
        .find(|column| !pivots.contains(column))
        .unwrap();
    let mut vector = vec![F128::zero(); variables];
    vector[free] = F128::one();
    for (row, pivot) in pivots.into_iter().enumerate() {
        vector[pivot] = -equations[row][free];
    }
    for equation in equations {
        assert_eq!(
            equation
                .iter()
                .zip(&vector)
                .map(|(a, b)| *a * *b)
                .sum::<F128>(),
            F128::zero()
        );
    }
    vector
}

/// The halt weight and the five bytecode folds, including the Zicclsm width
/// terms in the router fold. Each fold contributes its change from zero columns.
fn bytecode_forms(
    weights: &BytecodeWeights<F128>,
    codec: &Codec,
    row_point: &[F128],
    panic: bool,
) -> Vec<[F128; 256]> {
    let affine = |columns: &[F128; 256]| weights.from_columns(columns, codec, row_point).unwrap();
    let baseline = affine(&[F128::zero(); 256]);
    let mut forms = vec![[F128::zero(); 256]; 6];
    forms[0] = halt_column_weights(codec.configuration(), panic);
    for y in 0..256 {
        let mut basis = [F128::zero(); 256];
        basis[y] = F128::one();
        for (h, fold) in affine(&basis).into_iter().enumerate() {
            forms[h + 1][y] = fold - baseline[h];
        }
    }
    forms
}

#[test]
fn static_columns_must_precede_their_role_challenges_under_zicclsm() {
    let (statement, preprocessing, witness) =
        support::program_fixture_under(Program::CountingLoop, 8, ProgramMode::Committed, zicclsm());
    let (proof, recorded) = prove_with_transcript::<TransparentBits, RecordedTranscript>(
        &preprocessing,
        &statement,
        &witness,
        &BinaryJoltBackend::optimized(),
    )
    .unwrap();
    let (image, bytecode, public_points, weights) =
        faces(&preprocessing, &statement, &proof, &recorded);
    let metadata = preprocessing.verifier().program().metadata();
    let codec = Codec::for_configuration(zicclsm(), metadata.lowest_address, metadata.pc_base);
    let columns: Vec<usize> = recorded
        .draws()
        .iter()
        .filter(|draw| draw.caller.file().ends_with("/src/transcript.rs") && draw.fields == 8)
        .map(|draw| draw.event)
        .collect();
    assert_eq!(columns.len(), 2);
    for (face, point) in [Face::Image, Face::Bytecode].into_iter().zip(columns) {
        let event = point - 256;
        assert!(recorded.events()[event..point]
            .iter()
            .all(|event| matches!(event, Event::Absorb(bytes) if bytes.len() == 16)));
        let mut early = recorded.inner_at(event);
        let rho = early.challenge_vector(8).unwrap();
        let original = match face {
            Face::Image => image.face_claim(),
            Face::Bytecode => bytecode.face_claim().unwrap(),
        };
        let (pairs, forms) = match face {
            Face::Image => {
                // Native PoW checks are byte squeezes; field events here are round coordinates.
                let m = metadata.geometry.log_image_words();
                let mut u: Vec<_> = recorded.events()[..event]
                    .iter()
                    .rev()
                    .filter_map(|event| {
                        if let Event::Challenges(value) = event {
                            value.first().copied()
                        } else {
                            None
                        }
                    })
                    .take(m)
                    .collect();
                u.reverse();
                (
                    vec![0, 1],
                    vec![word_weights(&u[..2], &public_points.r_bit).unwrap()],
                )
            }
            Face::Bytecode => (
                vec![0, 23, 45, 46, 58, 64, 89, 119, 120, 127],
                bytecode_forms(&weights, &codec, original.row_point, statement.device.panic),
            ),
        };
        let equations = forms
            .iter()
            .map(|form| {
                pairs
                    .iter()
                    .map(|y| rho[7] * form[*y] + (F128::one() + rho[7]) * form[*y + 128])
                    .collect()
            })
            .collect();
        let solution = null_vector(equations, pairs.len());
        let mut columns = original.columns.to_vec();
        for (y, scale) in pairs.into_iter().zip(solution) {
            columns[y] += scale * rho[7];
            columns[y + 128] += scale * (F128::one() + rho[7]);
        }
        assert_ne!(columns, original.columns);
        for form in &forms {
            let fold =
                |values: &[F128]| form.iter().zip(values).map(|(a, b)| *a * *b).sum::<F128>();
            assert_eq!(fold(&columns), fold(original.columns));
        }
        if face == Face::Bytecode {
            // The production fold itself, not only its linearization, is unchanged.
            let forged: &[F128; 256] = columns.as_slice().try_into().unwrap();
            let honest: &[F128; 256] = original.columns.try_into().unwrap();
            assert_eq!(
                weights
                    .from_columns(forged, &codec, original.row_point)
                    .unwrap(),
                weights
                    .from_columns(honest, &codec, original.row_point)
                    .unwrap()
            );
        }
        for value in &columns {
            early.append(value);
        }
        let forged = FaceClaim {
            row_point: original.row_point,
            column_point: &rho,
            columns: &columns,
        };
        let opening = match face {
            Face::Image => StaticOpening {
                geometry: metadata.geometry,
                bytecode: bytecode.face_claim().unwrap(),
                image: Some(forged),
            },
            Face::Bytecode => StaticOpening {
                geometry: metadata.geometry,
                bytecode: forged,
                image: Some(image.face_claim()),
            },
        };
        // At the early point the forged columns open correctly.
        TransparentBits::verify_static_opening(
            &(),
            preprocessing.key().unwrap().static_state(),
            &opening,
            &TransparentStaticOpening,
            &mut early,
        )
        .unwrap();
        let absorb_index = recorded.events()[..event]
            .iter()
            .enumerate()
            .filter(|(index, event)| {
                matches!(event, Event::Absorb(_))
                    && !matches!(recorded.events().get(index + 1), Some(Event::Squeeze(8)))
            })
            .count();
        SUBSTITUTED_COLUMNS.with(|cell| *cell.borrow_mut() = Some((absorb_index, columns.clone())));
        ABSORB_INDEX.with(|value| value.set(0));
        let ((mut changed, _), items) = wire::capture(|| {
            with_recorded_absorb_override(substitute_columns, || {
                prove_with_transcript::<TransparentBits, RecordedTranscript>(
                    &preprocessing,
                    &statement,
                    &witness,
                    &BinaryJoltBackend::optimized(),
                )
                .unwrap()
            })
        });
        SUBSTITUTED_COLUMNS.with(|cell| *cell.borrow_mut() = None);
        let (label, skip) = match face {
            Face::Image => ("memory.image", 0),
            Face::Bytecode => ("memory.bytecode", 1),
        };
        let ranges = wire::ranges(&items, label, "output")
            .skip(skip)
            .collect::<Vec<_>>();
        assert_eq!(ranges.len(), columns.len());
        for (range, value) in ranges.into_iter().zip(columns) {
            changed[range].copy_from_slice(&value.to_raw().to_le_bytes());
        }
        // Every batch accepts the forged columns; the opening, at the point
        // drawn after them, does not.
        assert!(
            matches!(
                verify(VerifyRequest::bytes(
                    preprocessing.verifier(),
                    &statement,
                    &changed,
                    ByteAdmission::Execution,
                    Single::default()
                )),
                Err(BinaryJoltVerifierError::Opening(_))
            ),
            "{face:?}"
        );
    }
}
