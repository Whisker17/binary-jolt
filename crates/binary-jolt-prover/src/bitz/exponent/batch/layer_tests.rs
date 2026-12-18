#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "one fixed single-level batch"
)]

use super::*;
use binary_jolt_integer::{with_modulus, ProofPrime};
use binary_jolt_transcript::{inspect_prover_lane, LaneKeccak};
use binary_jolt_verifier::{
    bitz::{
        exponent::{batch::BatchLayer, verify},
        plan::{BitzVersion, Levels},
    },
    transcript::BinaryJoltTranscript,
};
use jolt_transcript::{protocol_tag, session_id, ProverState};

fn transcript() -> BinaryJoltTranscript {
    ProverState::<LaneKeccak>::new(&session_id(), &protocol_tag(b"batch-layer-tests"))
}

fn single_level(
    rows: u8,
    check: impl FnOnce(&PublicInput<'_, '_>, &BitzWitness<'_>, Batch<'_>, BatchLayer),
) {
    let words: [u64; 64] = std::array::from_fn(|i| (i as u64 + 1) * 0x9e37_79b9);
    let levels = Levels::checked(12, &[rows], &BitzVersion::DEFAULT).unwrap();
    with_modulus((1 << 89) - 1, |prime: ProofPrime<'_>| {
        let factors = (0..12)
            .map(|i| [prime.from_canonical(3 + i).unwrap(), prime.one()])
            .collect();
        let tensor = CoefficientTensor::new(factors);
        let target = tensor
            .table(&prime, 0..12)
            .into_iter()
            .enumerate()
            .filter(|&(i, _)| (words[i / 64] >> (i % 64)) & 1 != 0)
            .fold(prime.zero(), |sum, (_, weight)| prime.add(sum, weight));
        let input = PublicInput {
            prime,
            tensor: &tensor,
            target,
            levels: &levels,
        };
        let witness = BitzWitness::new(&input, &words).unwrap();
        let batch = Batch::new(&levels);
        let layer = batch.layers().next().unwrap();
        check(&input, &witness, batch, layer);
    })
    .unwrap();
}

// keep: (e) a changed child product is rejected after the children are absorbed and before the child draw
#[test]
fn changed_children_are_rejected_before_the_child_draw() {
    single_level(8, |input, witness, batch, layer| {
        assert_eq!((batch.slot_log(), layer.parent_vars()), (0, 4));
        let partials = witness.terminal_partials();
        let mut bytes = prove(input, witness, &mut transcript(), None)
            .unwrap()
            .bytes;
        let first_child = 8 + (16 * ARITY + 8) * layer.parent_vars();
        bytes[first_child] ^= 1;
        let mut verifier = transcript();
        assert!(matches!(
            verify(input, partials, &bytes, &mut verifier),
            Err(BitzError::LayerProduct { layer: 0 })
        ));

        let fields = |at: usize| -> Vec<F128> {
            let (values, _) = bytes[at..at + 16 * ARITY].as_chunks::<16>();
            values
                .iter()
                .map(|value| F128::from_raw(u128::from_le_bytes(*value)))
                .collect()
        };
        let mut expected = transcript();
        bind_terminal_partials(&mut expected, partials).unwrap();
        let bits = batch.root_grind_bits::<BinaryJoltTranscript>().unwrap();
        let _ = expected.public_grind(bits).unwrap();
        let _: Vec<F128> = expected.challenge_vector(batch.column_log()).unwrap();
        for round in 0..layer.parent_vars() {
            expected.append_private(&fields(8 + (16 * ARITY + 8) * round));
            let bits = layer
                .round_grind_bits::<BinaryJoltTranscript>(round)
                .unwrap();
            let _ = expected.public_grind(bits).unwrap();
            let _: F128 = expected.challenge().unwrap();
        }
        absorb(
            &mut expected,
            &Fields128::new(&fields(first_child), ARITY).unwrap(),
        );
        assert_eq!(
            inspect_prover_lane(&verifier),
            inspect_prover_lane(&expected)
        );
    });
}

// keep: (e) the prover refuses a layer claim its children miss and leaves the transcript at the head
#[test]
fn prover_refuses_a_changed_layer_claim_before_sending_children() {
    single_level(12, |input, witness, _, layer| {
        assert_eq!(layer.parent_vars(), 0);
        let partials = witness.terminal_partials();
        let rows = row_bases(input, &input.level_tensors().unwrap());
        let mut transcript = transcript();
        let mut head = forest_head(
            input,
            partials,
            &rows,
            (&mut transcript, None),
            |requests, padded, columns| cpu_forests(witness, requests, padded, columns),
        )
        .unwrap()
        .unwrap();
        head.2.value += F128::one();
        let before = inspect_prover_lane(&transcript);
        let result = prove_layers(
            input,
            partials,
            &rows,
            head,
            Chains::new(Some(input.levels), None),
            (&mut transcript, None),
            None,
        );
        assert!(matches!(
            result,
            Err(BitzProveError::Bitz(BitzError::LayerProduct { layer: 0 }))
        ));
        assert_eq!(inspect_prover_lane(&transcript), before);
    });
}
