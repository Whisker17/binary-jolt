#![expect(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    reason = "fixed test links with checked fixture construction"
)]

use crate::error::{BinaryJoltVerifierError, ProofDecodeError};
use crate::proof::{stream::Stream, CycleInputs, LinkPresence, RouterCycleValues};
use crate::stages::hosted::{append_outputs, verify_standalone, HostSchedule, HostedMember};
use crate::stages::router::cycles::ports::tests::{f, router, INC};
use crate::stages::router::cycles::ports::{
    check_port_advice_coverage, ClassLink, ClassLinkValues, FlagLink, FlagLinkValues, IncOwner,
    PortLinkValues, PortLinks,
};
use crate::stages::router::cycles::verify::{check_advice_coverage, expand};
use crate::stages::router::cycles::RouterCyclesBatchSumchecks;
use crate::transcript::recorded_fixture;
use binary_jolt_arith::{Addon, Configuration, Layout};
use binary_jolt_isa::{BigintFlavour, KeccakCall, PortCall};
use jolt_field::F128;
use jolt_sumcheck::CompressedSumcheckProof;
use jolt_transcript::{Encoding, TranscriptEvent};
use jolt_verifier::VerifierError;

/// The Keccak family over its four flavours and the first `classes` Xbigint
/// classes, each with `2^1` records.
fn links(flags: bool, classes: u8) -> PortLinks {
    let calls: Vec<_> = (0..)
        .map_while(KeccakCall::from_index)
        .map(PortCall::Keccak)
        .collect();
    PortLinks {
        flags: flags
            .then(|| FlagLink::new(512, &calls, 1).unwrap())
            .into_iter()
            .collect(),
        classes: (0..classes)
            .map(|c| ClassLink::new(BigintFlavour::from_index(c).unwrap(), 1).unwrap())
            .collect(),
    }
}

fn values(links: &PortLinks, inc_link: Option<F128>) -> PortLinkValues {
    PortLinkValues {
        flags: links
            .flags
            .iter()
            .map(|_| FlagLinkValues {
                z_link: f(11),
                weights: vec![f(21), f(22), f(23), f(24)],
                count: f(31),
            })
            .collect(),
        classes: links
            .classes
            .iter()
            .zip(0..)
            .map(|(_, c)| ClassLinkValues {
                z_link: f(12 + c),
                weight: f(41 + c),
            })
            .collect(),
        inc_link,
    }
}

fn encoded(value: F128) -> Vec<u8> {
    value.encode().as_ref().to_vec()
}

/// Independent sent cells for the fixed router fixture, with no exit or straddle.
fn wire(presence: LinkPresence, inputs: &[u128], outputs: &[u128]) -> Vec<u8> {
    let mut cells = Vec::new();
    cells.extend_from_slice(inputs);
    cells.extend(1..=10);
    if presence.advice() {
        cells.push(65);
    }
    cells.extend(50..=57);
    cells.extend_from_slice(outputs);
    cells.into_iter().flat_map(u128::to_le_bytes).collect()
}

fn read(
    bytes: &[u8],
    links: &PortLinks,
    presence: LinkPresence,
) -> Result<(RouterCycleValues, usize), BinaryJoltVerifierError> {
    let mut stream = Stream::new(bytes, 0);
    let inputs = CycleInputs::read(&mut stream, presence, links)?;
    let mut outputs = inputs.read_native(&mut stream, Configuration::RV64I)?;
    outputs.read_ports(&mut stream, links)?;
    let values = outputs.read_straddle(&mut stream)?;
    Ok((values, bytes.len() - stream.position()))
}

/// The challenge vectors `events` draws, in order.
fn draws(events: &[TranscriptEvent<F128>]) -> Vec<&[F128]> {
    events
        .iter()
        .filter_map(|event| match event {
            TranscriptEvent::Challenges(values) => Some(values.as_slice()),
            TranscriptEvent::Absorb(_) | TranscriptEvent::Squeeze(_) => None,
        })
        .collect()
}

/// Zbc shares the cycle gather while Keccak and two classes use port links.
struct Mixed {
    batch: RouterCyclesBatchSumchecks<F128>,
    router: RouterCycleValues,
    links: PortLinks,
    owner: Option<IncOwner>,
    values: PortLinkValues,
}

fn mixed() -> Mixed {
    let configuration = Configuration::RV64I.with(Addon::Zbc);
    let layout = Layout::new_with_configuration(1, 5, 0, configuration).unwrap();
    let short = vec![F128::default(); 17];
    let batch = RouterCyclesBatchSumchecks::new(&layout, vec![F128::default(); 10], short).unwrap();
    let links = links(true, 2);
    let owner = links.inc_owner(LinkPresence {
        binary: true,
        ..LinkPresence::default()
    });
    assert_eq!(owner, Some(IncOwner::Flag));
    Mixed {
        batch,
        router: router(None, f(65)),
        values: values(&links, Some(INC)),
        links,
        owner,
    }
}

// keep: (d) Zbc draws no link challenges before Keccak and the classes
#[test]
fn port_link_draws_follow_key_and_class_order() {
    let Mixed { batch, links, .. } = mixed();
    let mut transcript = recorded_fixture(b"port-links");
    let before = transcript.events().len();
    let _ = batch.draw_challenges(&mut transcript).unwrap();
    let ports = links.draw(&mut transcript).unwrap();
    let mut expected: Vec<Vec<F128>> = Vec::new();
    let flag = &ports.flags[0];
    let coefficients = flag
        .ports
        .iter()
        .copied()
        .chain([flag.keep, flag.lane, flag.code]);
    expected.extend([coefficients.collect(), flag.r_link.clone()]);
    for class in &ports.classes {
        let coefficients = class.registers.iter().copied().chain([class.inc]);
        expected.extend([class.r_link.clone(), coefficients.collect()]);
    }
    assert_eq!(
        expected.iter().map(Vec::len).collect::<Vec<_>>(),
        [6, 1, 1, 4, 1, 3]
    );
    assert_eq!(draws(&transcript.events()[before..]), expected);
}

// keep: (d) Keccak transmits the shared increment once at slot 4 even with Zbc present
#[test]
fn one_inc_cell_is_absorbed_at_the_first_port() {
    let Mixed {
        batch,
        router,
        links,
        owner,
        values,
    } = mixed();
    let inc = encoded(INC);
    let presence = LinkPresence {
        binary: true,
        flags: true,
        ported: true,
        ..LinkPresence::default()
    };
    assert!(values.matches(&links, owner));
    let section = wire(
        presence,
        &[11, 12, 13],
        &[21, 22, 23, 24, INC.to_raw(), 31, 41, 42],
    );
    let (mut decoded, remaining) = read(&section, &links, presence).unwrap();
    assert_eq!(remaining, 0);
    assert_eq!(std::mem::take(&mut decoded.ports), values);
    assert_eq!(decoded, router);
    let cells = section.chunks(inc.len());
    assert_eq!(cells.filter(|&cell| cell == inc.as_slice()).count(), 1);

    let draws = links.draw(&mut recorded_fixture(b"port-links")).unwrap();
    let members = links
        .members(&draws, &values, &router, 10, &[F128::default(); 6])
        .unwrap();
    let members: Vec<&dyn HostedMember> = members.iter().map(|m| m as &dyn HostedMember).collect();
    let mut transcript = recorded_fixture(b"port-links");
    let before = transcript.absorbed().len();
    let claims = expand(&router);
    append_outputs(&mut transcript, &batch.opening_values(&claims), &members);
    let absorbed = transcript.absorbed()[before..].to_vec();

    let native = batch.opening_values(&claims);
    let wire: Vec<_> = values
        .flags
        .iter()
        .flat_map(|flag| flag.weights.iter().copied().chain([INC, flag.count]))
        .chain(values.classes.iter().map(|class| class.weight))
        .map(|value| value.to_raw().to_le_bytes())
        .collect();
    assert_eq!(&absorbed[native.len()..], wire);
    let slots: Vec<_> = absorbed
        .iter()
        .enumerate()
        .filter_map(|(index, &bytes)| (bytes == inc.as_slice()).then_some(index))
        .collect();
    assert_eq!(slots, [native.len() + 4]);
}

// keep: (b) Xgf128 has no native link to own the port increment
#[test]
fn gf_leaves_the_increment_to_the_first_port() {
    let presence = LinkPresence {
        gf: true,
        binary: true,
        flags: true,
        ported: true,
        ..LinkPresence::default()
    };
    let links = links(true, 1);
    assert_eq!(links.inc_owner(presence), Some(IncOwner::Flag));
    let bytes = wire(presence, &[11, 12], &[21, 22, 23, 24, INC.to_raw(), 31, 41]);
    let (decoded, remaining) = read(&bytes, &links, presence).unwrap();
    assert_eq!(remaining, 0);
    assert!(decoded.matches_presence(presence));
    assert_eq!(decoded.ports, values(&links, Some(INC)));
}

// keep: (e) the first port link writes inc_link and a key without that cell is rejected
#[test]
fn port_only_key_owns_the_increment_cell() {
    let none = LinkPresence::default();
    assert_eq!(links(true, 1).inc_owner(none), Some(IncOwner::Flag));
    assert_eq!(links(false, 2).inc_owner(none), Some(IncOwner::Class));
    assert_eq!(links(false, 0).inc_owner(none), None);

    let links = links(true, 1);
    let owner = links.inc_owner(none);
    let honest = values(&links, Some(INC));
    let presence = LinkPresence {
        flags: true,
        ported: true,
        ..none
    };
    let bytes = wire(presence, &[11, 12], &[21, 22, 23, 24, INC.to_raw(), 31, 41]);
    let inc = encoded(INC);
    let slot = RouterCycleValues::elements(Configuration::RV64I, presence) + 6;
    assert_eq!(
        &bytes[slot * inc.len()..(slot + 1) * inc.len()],
        inc.as_slice()
    );
    let (decoded, remaining) = read(&bytes, &links, presence).unwrap();
    assert_eq!((decoded.ports, remaining), (honest, 0));
    assert!(!values(&links, None).matches(&links, owner));
    let draws = links.draw(&mut recorded_fixture(b"port-links")).unwrap();
    assert!(matches!(
        links.members(&draws, &values(&links, None), &router(None, f(65)), 0, &[F128::default(); 6]),
        Err(VerifierError::StageClaimSumcheckFailed { reason, .. })
            if reason == "a port link needs inc_link and Advice(r_3)"
    ));
}

// keep: (e) a lone flag member's terminal reads inc_link, so a changed cell is rejected
#[test]
fn single_flag_terminal_rejects_a_changed_inc_cell() {
    let links = links(true, 0);
    let router = router(None, f(65));
    let draws = links.draw(&mut recorded_fixture(b"port-links")).unwrap();
    let verify = |values: &PortLinkValues| {
        let members = links
            .members(&draws, values, &router, 0, &[F128::default(); 6])
            .unwrap();
        let members: Vec<&dyn HostedMember> =
            members.iter().map(|m| m as &dyn HostedMember).collect();
        let degrees: Vec<_> = members.iter().map(|m| m.degrees()).collect();
        let schedule = HostSchedule::standalone(&degrees).unwrap().into_schedule();
        let proof = CompressedSumcheckProof {
            round_polynomials: Vec::new(),
            pow_nonces: Vec::new(),
        };
        verify_standalone(
            "router.cycles",
            &members,
            &schedule,
            &proof,
            &mut recorded_fixture(b"port-links"),
        )
        .map(|_| ())
    };
    let mut honest = values(&links, Some(INC));
    let members = links
        .members(&draws, &honest, &router, 0, &[F128::default(); 6])
        .unwrap();
    honest.flags[0].z_link = members[0].expected_final_claim(&[]).unwrap();
    verify(&honest).unwrap();
    let mut tampered = honest;
    tampered.inc_link = Some(INC + f(1));
    assert!(matches!(
        verify(&tampered),
        Err(VerifierError::StageClaimSumcheckFailed { reason, .. })
            if reason == "the reduced claim disagrees with the native and hosted outputs"
    ));
}

// keep: (d) port link values round-trip under each owner and every truncation is rejected
#[test]
fn port_link_values_round_trip_and_reject_truncation() {
    let inc = INC.to_raw();
    for (flags, classes, binary, inputs, outputs) in [
        (
            true,
            2,
            false,
            &[11, 12, 13][..],
            &[21, 22, 23, 24, inc, 31, 41, 42][..],
        ),
        (false, 2, false, &[12, 13], &[41, inc, 42]),
        (
            true,
            2,
            true,
            &[11, 12, 13],
            &[21, 22, 23, 24, INC.to_raw(), 31, 41, 42],
        ),
        (false, 0, false, &[], &[]),
    ] {
        let presence = LinkPresence {
            flags,
            ported: classes != 0,
            binary,
            ..LinkPresence::default()
        };
        let links = links(flags, classes);
        let owner = links.inc_owner(presence);
        let port_owner = matches!(owner, Some(IncOwner::Flag | IncOwner::Class));
        let values = values(&links, port_owner.then_some(INC));
        let bytes = wire(presence, inputs, outputs);
        let expected = RouterCycleValues::elements(Configuration::RV64I, presence)
            + links.wire_elements(presence).unwrap();
        assert_eq!(bytes.len(), 16 * expected);
        let mut padded = bytes.clone();
        padded.push(7);
        let (decoded, remaining) = read(&padded, &links, presence).unwrap();
        assert_eq!((decoded.ports, remaining), (values, 1));
        for len in 0..bytes.len() {
            assert!(
                matches!(
                    read(&bytes[..len], &links, presence),
                    Err(BinaryJoltVerifierError::Wire {
                        error: ProofDecodeError::Truncated,
                        ..
                    })
                ),
                "{len}"
            );
        }
    }
    let links = links(true, 0);
    let mut short = values(&links, Some(INC));
    short.flags[0].weights.truncate(3);
    assert!(!short.matches(&links, Some(IncOwner::Flag)));
}

// keep: (e) advice coverage rejects Advice(r_3) that omits or alters a port family's count
#[test]
fn advice_coverage_adds_one_count_per_port_family() {
    let count_m = f(70);
    let links = links(true, 1);
    let ports = values(&links, None);
    let count_p = ports.flags[0].count;
    let mut honest = router(None, count_m + count_p);
    honest.ports = ports;
    check_port_advice_coverage(&honest, count_m, None).unwrap();

    let rejected = |result: Result<(), VerifierError>| {
        matches!(
            result,
            Err(VerifierError::StageClaimSumcheckFailed { stage, reason })
                if stage == "router.cycles" && reason == "advice coverage disagrees with Advice(r_3)"
        )
    };
    let mut missing = honest.clone();
    missing.advice = Some(count_m);
    assert!(rejected(check_advice_coverage(&missing, count_m)));
    let mut altered = honest;
    altered.ports.flags[0].count += F128::from_raw(1);
    assert!(rejected(check_port_advice_coverage(
        &altered, count_m, None
    )));
}
