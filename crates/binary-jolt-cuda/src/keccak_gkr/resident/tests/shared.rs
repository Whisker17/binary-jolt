use binary_jolt_keccak::{
    gkr_schedule_with_ticks, prove_ticked_tail, verify_head, verify_tail, Challenger,
};
use jolt_field::{One, Zero, F128};
use jolt_transcript::{FieldTranscript, Transcript};

use super::{bjk_host_resident, bytes_field, field_bytes, host, native, sponge, EndState, Fixture};

const MEMBERS: u64 = 573_440;

fn host_point(tick: usize, round: usize) -> F128 {
    match round {
        1 => F128::zero(),
        2 => F128::one(),
        _ => F128::from_raw((0x1234_abcd << 64) | (0x8900 + (64 * tick + round) as u128)),
    }
}

fn evaluate(member: &[F128; 6], factored: bool, x: F128) -> F128 {
    let factor = if factored {
        member[4] + x * (member[4] + member[5])
    } else {
        F128::one()
    };
    factor * (member[0] + x * (member[1] + x * (member[2] + x * member[3])))
}

// The host reference supplies singular points directly. The native peer uses
// the shared duplex, and records K's two slot triples, child and selector.
pub(super) fn compare_shared(
    f: &mut Fixture,
    receipt: &[u8],
    peer_rounds: usize,
    trace: Option<&[[F128; 8]]>,
) {
    let shape = f.plan.geometry.shape;
    let ticked = f.binding.ticked;
    let ticks = shape.ticked_layers(ticked).unwrap();
    let k_rounds = shape.layer_rounds();
    assert!(ticks > 0);
    if let Some(rows) = trace {
        assert_eq!(rows.len(), ticks);
    }
    let (proof, _) = f.decode(receipt);
    let fields = bytes_field(&f.read(f.binding.control + MEMBERS, ticks * k_rounds * 6 * 16));
    let mut members = fields.as_chunks::<6>().0.iter();
    let mut cpu = native();
    let mut replay = native();
    let schedule = gkr_schedule_with_ticks(shape, ticked).unwrap();
    let mut backend = f.witness.cpu_backend().unwrap();
    let mut prover = f
        .statement
        .prove_ticked_head(&mut cpu, &schedule, &mut backend)
        .unwrap();
    let (mut adapter, mut verifier) =
        verify_head(&mut replay, &f.statement, &proof, ticked).unwrap();
    for _ in 0..shape.depth() - ticks {
        prover.prove_layer(&mut cpu).unwrap();
        verifier = verifier.verify_layer(&mut adapter).unwrap();
    }
    for tick in 0..ticks {
        let row = trace.map(|rows| &rows[tick]);
        let (product, alpha) = prover.tick_prologue(&mut cpu).unwrap();
        let (mu, kappa, mut value) = verifier.layer_prologue(&mut adapter).unwrap();
        assert_eq!(product, value);
        assert_eq!(alpha, [adapter.sample(), adapter.sample()]);
        if let Some(log) = row {
            assert_eq!(&log[..3], &[product, alpha[0], alpha[1]]);
        }
        let initial = F128::from_raw((shape.depth() - ticks + tick + 1) as u128);
        let mut peer = initial;
        let mut point = Vec::with_capacity(k_rounds);
        for round in 0..k_rounds.max(peer_rounds) {
            let factored = round < shape.y_vars();
            let member = (round < k_rounds).then(|| {
                let (coefficients, equality) =
                    prover.tick_round(point.last().copied(), round).unwrap();
                let member = members.next().unwrap();
                assert_eq!(&member[..4], &coefficients);
                let (lo, hi) = equality.unwrap_or_default();
                assert_eq!(&member[4..], &[lo, hi]);
                assert_eq!(
                    evaluate(member, factored, F128::zero())
                        + evaluate(member, factored, F128::one()),
                    value
                );
                member
            });
            let rho = if row.is_some() {
                let term = member.map_or_else(F128::zero, |m| evaluate(m, factored, F128::zero()));
                let active = if round < peer_rounds {
                    peer
                } else {
                    F128::zero()
                };
                let message = alpha[0] * active + alpha[1] * term;
                cpu.append(&message);
                adapter.transcript().append(&message);
                let rho: F128 = cpu.challenge().unwrap();
                assert_eq!(rho, adapter.transcript().challenge().unwrap());
                rho
            } else {
                host_point(tick, round)
            };
            if round < peer_rounds {
                peer = (peer + rho) * F128::from_raw((round + 2) as u128);
            }
            if let Some(member) = member {
                value = evaluate(member, factored, rho);
                point.push(rho);
                if round + 1 == k_rounds {
                    prover.bind_tick_terminal(rho).unwrap();
                }
            }
        }
        if let Some(log) = row {
            assert_eq!(log[6], peer);
            cpu.append(&peer);
            adapter.transcript().append(&peer);
        } else {
            let expected = (0..peer_rounds).fold(initial, |v, i| {
                (v + host_point(tick, i)) * F128::from_raw((i + 2) as u128)
            });
            assert_eq!(peer, expected);
        }
        prover.tick_terminals(&mut cpu).unwrap();
        let terminal = verifier.layer_terminals(&mut adapter).unwrap();
        if let Some(log) = row {
            assert_eq!(&log[3..6], &terminal);
            let selector: F128 = cpu.challenge().unwrap();
            assert_eq!(selector, adapter.transcript().challenge().unwrap());
            assert_eq!(log[7], selector);
        }
        let (pack, local) = point.split_at(shape.y_vars());
        let (term, lanes, bits) = verifier
            .layer_term(kappa, terminal, local.try_into().unwrap())
            .unwrap();
        let prefix = verifier
            .pack_segment_point()
            .iter()
            .zip(pack)
            .fold(F128::one(), |eq, (&tau, &rho)| {
                eq * (F128::one() + tau + rho)
            });
        assert_eq!(prefix * term, value);
        verifier.set_pack_segment_point(pack).unwrap();
        verifier.layer_draw(&mut adapter, mu, terminal, &lanes, bits);
        prover.tick_beta(&mut cpu).unwrap();
    }
    assert!(members.next().is_none());
    let (expected, claims) = prove_ticked_tail(&mut cpu, &schedule, prover).unwrap();
    assert_eq!(proof.messages, expected.messages);
    assert_eq!(proof.nonces, expected.nonces);
    assert_eq!(verify_tail(adapter, verifier).unwrap(), claims);
    assert_eq!(f.claims(), claims);
    let end = sponge(&EndState::capture(&cpu).unwrap());
    assert_eq!(sponge(&EndState::capture(&replay).unwrap()), end);
    assert_eq!(f.read(f.binding.duplex, 208), end);
}

// keep: (d) Both common-round suffix directions preserve the wrapper wire and the terminal identity.
#[test]
fn end_aligned_ticks() {
    for (n, counts, ticked) in [
        (9, [Some(1), None], 3 << 10),
        (11, [Some(513), Some(1)], 1 << 11),
    ] {
        let mut f = host(n, counts, ticked);
        let k = f.plan.geometry.shape.layer_rounds();
        let points: Vec<_> = (0..ticked.count_ones() as usize)
            .flat_map(|tick| (0..k).map(move |round| host_point(tick, round)))
            .collect();
        f.driver
            .upload(f.binding.common, &field_bytes(&points))
            .unwrap();
        f.driver.synchronize().unwrap();
        // SAFETY: the fixture owns all host ranges including the supplied K challenges.
        unsafe { bjk_host_resident(&raw const f.binding) };
        let receipt = f.receipt();
        compare_shared(&mut f, &receipt, 18, None);
    }
}
