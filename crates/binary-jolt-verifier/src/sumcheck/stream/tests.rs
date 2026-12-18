#![expect(
    clippy::unwrap_used,
    reason = "fixed admitted schedules and fixture grinds"
)]

use super::*;
use crate::{
    proof::stream::Stream,
    transcript::{recorded_fixture, RecordedTranscript},
};
use jolt_sumcheck::grind_round;
use jolt_transcript::Transcript;

const LABEL: &[u8] = b"native-round-stream";

fn round(
    prover: &mut RecordedTranscript,
    bytes: &mut Vec<u8>,
    index: usize,
    width: usize,
    claim: F128,
) -> (F128, F128) {
    let coefficients = (0..width)
        .map(|i| F128::from_raw((((index + 1) as u128) << 64) | (i as u128 + 1)))
        .collect::<Vec<_>>();
    append_scheduled_round(prover, &coefficients);
    for coefficient in &coefficients {
        bytes.extend_from_slice(&coefficient.to_raw().to_le_bytes());
    }
    let mut nonces = Vec::new();
    grind_round::<F128, _>(width, index, &mut nonces, prover).unwrap();
    for nonce in nonces {
        bytes.extend_from_slice(&nonce.to_le_bytes());
    }
    let challenge = prover.challenge().unwrap();
    let value = eval_round_wire(WireFormat::Compressed, &coefficients, claim, challenge);
    (challenge, value)
}

// keep: (d) the shared router exit and optional port fields interrupt the rounds exactly once.
#[test]
fn prefix_stream_binds_exit_before_the_tail() {
    let schedule = PrefixExit::new(4, 1, &[&[3, 2]]).unwrap();
    let exit = F128::from_raw(17);
    let memory = F128::from_raw(39);
    let deltas = [F128::from_raw(11), F128::from_raw(15)];
    for providers in [0, 2] {
        let mut bytes = Vec::new();
        let mut prover = recorded_fixture(LABEL);
        let mut point = Vec::new();
        let mut claim = F128::default();
        let mut residual = F128::default();
        for (index, width) in [3, 2, 1, 1].into_iter().enumerate() {
            if index == 2 {
                residual = claim - exit;
                claim = exit;
                for value in [exit, memory, deltas[0], deltas[1]]
                    .into_iter()
                    .take(if providers == 0 { 1 } else { 4 })
                {
                    bytes.extend_from_slice(&value.to_raw().to_le_bytes());
                    prover.append(&value);
                }
            }
            let (challenge, value) = round(&mut prover, &mut bytes, index, width, claim);
            point.push(challenge);
            claim = value;
        }
        let mut channel = Channel {
            stream: Stream::new(&bytes, 56),
            transcript: recorded_fixture(LABEL),
        };
        let reduced = channel
            .reduce_prefix("router.slots", &schedule, F128::default(), providers)
            .unwrap();
        channel.stream.finish().unwrap();
        assert_eq!(reduced.point, point);
        assert_eq!(
            (reduced.value, reduced.residual, reduced.exit),
            (claim, residual, exit)
        );
        assert_eq!(reduced.port_exit.memory, (providers > 0).then_some(memory));
        assert_eq!(reduced.port_exit.deltas, deltas.split_at(providers).0);
        assert_eq!(channel.transcript.events(), prover.events());
    }
}

// keep: (e) a zero-bit round leaves the next coefficients in place and a malformed inline nonce fails there.
#[test]
fn ordinary_stream_checks_inline_nonce_at_its_own_offset() {
    let schedule = degree_schedule(&[1, 2]).unwrap();
    let mut bytes = vec![0];
    let mut prover = recorded_fixture(LABEL);
    let (first, claim) = round(&mut prover, &mut bytes, 0, 1, F128::default());
    let (second, expected) = round(&mut prover, &mut bytes, 1, 2, claim);
    assert_eq!(bytes.len(), 1 + 16 + 32 + 8);
    let verify = |bytes: &[u8]| {
        let mut channel = Channel {
            stream: Stream::new(bytes.split_at(1).1, 80),
            transcript: recorded_fixture(LABEL),
        };
        let reduced = channel.reduce_rounds("memory.value", &schedule, F128::default())?;
        channel.stream.finish()?;
        Ok::<_, BinaryJoltVerifierError>(reduced)
    };
    let reduced = verify(&bytes).unwrap();
    assert_eq!(reduced.point.as_slice(), &[first, second]);
    assert_eq!(reduced.value, expected);
    *bytes.last_mut().unwrap() |= 0x80;
    assert!(matches!(
        verify(&bytes),
        Err(BinaryJoltVerifierError::Wire {
            at: 128,
            error: ProofDecodeError::ProofShape
        })
    ));
    bytes.truncate(bytes.len() - 1);
    assert!(matches!(
        verify(&bytes),
        Err(BinaryJoltVerifierError::Wire {
            at: 128,
            error: ProofDecodeError::Truncated
        })
    ));
}
