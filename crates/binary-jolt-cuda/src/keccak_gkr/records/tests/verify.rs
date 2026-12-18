//! Replay the exact split and native wire from the device through the verifier.
use super::super::{placement, Records, Routed, Routing};
use super::{duplex, read, PortPartition};
use crate::keccak_gkr::{bytes_field, field_bytes, split::tests::check_receipt, Driver};
use binary_jolt_arith::keccak::KeccakNative;
use binary_jolt_transcript::LaneKeccak;
use binary_jolt_verifier::grinding::{PhaseTable, VectorProver};
use binary_jolt_verifier::stages::link::keccak::{PartitionGeometry, Proof, SplitTargets};
use jolt_field::F128;
use jolt_transcript::ProverState;

fn routes(routed: &Routed<'_>, parts: Option<&[PortPartition<'_>]>) -> Vec<PartitionGeometry> {
    match parts {
        Some(parts) => parts
            .iter()
            .map(|p| p.geometry.routing(p.shape).unwrap())
            .collect(),
        None => placement::routes(routed.plan, routed.records.trace_bits as usize),
    }
}

pub(super) fn native_vectors(r: &Records) -> VectorProver {
    let native =
        KeccakNative::from_local_logs(r.bits.map(|k| (k != 0).then_some(k as u8))).unwrap();
    let phases = PhaseTable::for_phases(Routing::native_phases(native)).unwrap();
    VectorProver::for_statement(phases.planned_phases())
}

pub(super) fn native(
    routed: &Routed<'_>,
    parts: Option<&[PortPartition<'_>]>,
    proof: &Proof,
    mut t: ProverState<LaneKeccak>,
) -> Routing {
    let mut v = native_vectors(&routed.records);
    let mut route = Routing::joint(routes(routed, parts), (&mut t, &mut v)).unwrap();
    let _ = route
        .native_statement(&proof.output_lanes, &proof.output_flags, (&mut t, &mut v))
        .unwrap();
    route
}

pub(super) fn verify_route(
    driver: &mut dyn Driver,
    routed: &Routed<'_>,
    mut transcript: ProverState<LaneKeccak>,
    wire: &[u8],
    parts: Option<&[PortPartition<'_>]>,
) -> (Proof, Vec<u8>) {
    let r = routed.records().unwrap();
    let partitions: Vec<_> = r
        .bits
        .into_iter()
        .enumerate()
        .filter(|&(_, k)| k != 0)
        .collect();
    let corners = partitions.len();
    let outputs = bytes_field(&read(driver, r.evaluations(), 27 * 16 * corners));
    let mut output_lanes = Vec::new();
    let mut output_flags = Vec::new();
    for values in outputs.as_chunks::<27>().0 {
        output_lanes.push(values[..25].try_into().unwrap());
        output_flags.push(values[25..].try_into().unwrap());
    }
    let (address, bytes) = routed.proof_range().unwrap();
    let split =
        SplitTargets::from_bytes(corners, r.bits[0] != 0, &read(driver, address, bytes)).unwrap();
    let proof = Proof {
        output_lanes,
        output_flags,
        reduction: routed.plan.native().proof(0, wire).unwrap(),
        split,
    };
    let mut vectors = native_vectors(r);
    let route = Routing::joint(routes(routed, parts), (&mut transcript, &mut vectors)).unwrap();
    let mut claims = route
        .verify(&proof, (&mut transcript, &mut vectors))
        .unwrap();
    check_nonces(driver, r.nonce, vectors.finish().unwrap().0);
    let gathers = check_receipt(driver, routed.receipt, &mut claims, &mut transcript);
    let targets = routed.targets().unwrap();
    assert_eq!(
        read(driver, targets.gather, 32),
        field_bytes(&gathers.map(|g| g.value))
    );
    if parts.is_none() {
        assert_eq!(
            read(driver, routed.writer().unwrap().duplex, 208),
            duplex(&transcript)
        );
    }

    let mut tensors = Vec::new();
    for point in 0..3 {
        for (corner, &(provider, bits)) in partitions.iter().enumerate() {
            let mut emit = |kind: u32, value: F128| {
                tensors.extend(
                    [provider as u32, kind, point, bits]
                        .into_iter()
                        .flat_map(u32::to_le_bytes),
                );
                tensors.extend(value.to_raw().to_le_bytes());
            };
            if point == 0 {
                emit(0, proof.split.middle.checkpoints[corner]);
            } else if point == 1 {
                if provider == 0 {
                    let [a, b] = proof.split.input_short_flags.unwrap();
                    emit(1, a);
                    emit(2, b);
                }
                emit(0, proof.split.inputs.checkpoints[corner]);
            } else {
                let [a, b] = proof.output_flags[corner];
                emit(1, a);
                emit(2, b);
            }
        }
    }
    assert_eq!(read(driver, targets.tensor, 32 * targets.claims), tensors);
    (proof, duplex(&transcript))
}

use super::{words, Fixture, Hosted};
use binary_jolt_prover::stages::{
    hosted::prove_standalone,
    link::keccak::port_link::{address_share, finish_link, link_provers},
};
use binary_jolt_verifier::stages::{
    hosted::HostSchedule,
    link::keccak_port::link::{late_link, EarlyLink, LINK_MEMBER_COUNT},
    router::cycles::ports::FlagLinkDraw,
};
use jolt_sumcheck::round_pow_bits;

fn check_nonces(d: &mut dyn Driver, ptr: u64, expected: Vec<u64>) {
    let bytes: Vec<_> = expected
        .into_iter()
        .flat_map(|n| u16::try_from(n).unwrap().to_le_bytes())
        .collect();
    assert_eq!(read(d, ptr, bytes.len()), bytes);
}

fn phases(parts: &[PortPartition<'_>]) -> PhaseTable {
    PhaseTable::for_phases(parts.iter().map(|p| p.shape.record_phase())).unwrap()
}

pub(super) fn tape(d: &mut dyn Driver, f: &Fixture) -> u64 {
    let parts = f.parts();
    let mut header = [f.inputs[0], 0, 0, 0];
    let mut degrees = Vec::new();
    for (p, (_, _, bits)) in parts.iter().zip(phases(&parts).phases()) {
        assert_eq!(p.shape.record_bits(), f.rounds());
        header[1 + p.shape.partition().index()] = bits.map_or(0, |v| v.get().into());
        degrees.extend(p.shape.link_degrees().unwrap());
    }
    let schedule =
        HostSchedule::standalone(&degrees.iter().map(Vec::as_slice).collect::<Vec<_>>()).unwrap();
    let width = schedule.degrees()[0];
    assert!(schedule.degrees().iter().all(|&d| d == width));
    header[3] = round_pow_bits::<F128, ProverState<LaneKeccak>>(width)
        .unwrap()
        .into();
    let mut tape = words(&header);
    tape.resize(5120, 0);
    super::upload(d, &tape)
}

pub(super) fn early(
    d: &mut dyn Driver,
    hosted: &Hosted<'_>,
    parts: &[PortPartition<'_>],
    inputs: [u64; 2],
    tape: u64,
    transcript: &mut ProverState<LaneKeccak>,
) {
    let mut vectors = VectorProver::for_statement(phases(parts).planned_phases());
    let mut provers = Vec::new();
    let mut openings = Vec::new();
    for p in parts {
        let idx = p.shape.partition().index();
        let view = hosted.partitions().unwrap()[idx].unwrap();
        let input = bytes_field(&read(d, inputs[idx], 68 * 16));
        let draw = FlagLinkDraw {
            ports: input[60..63].to_vec(),
            lane: input[63],
            keep: F128::default(),
            code: F128::default(),
            r_link: input[30..30 + p.shape.record_bits()].to_vec(),
        };
        let link = EarlyLink {
            draw: &draw,
            z_link: input[67],
            weights: &input[64..66],
            count: input[66],
            r_bit: &input[54..60],
            r_3: &input[..p.shape.cycle_layout().bits()],
        };
        let family = &p.geometry.port().family;
        let late = late_link(family, &draw).unwrap();
        let address = address_share(family, p.records, &late, link.r_bit).unwrap();
        assert_eq!(read(d, view.address, 16), field_bytes(&[address]));
        let lane = (&mut *transcript, &mut vectors);
        let (draw, members) = link_provers(p.shape, p.records, &link, address, lane).unwrap();
        openings.push((view, draw, link.r_3.to_vec()));
        provers.extend(members);
    }
    let schedule =
        HostSchedule::standalone(&provers.iter().map(|p| p.degrees()).collect::<Vec<_>>()).unwrap();
    let (recorded, outcomes) =
        prove_standalone(provers, schedule.into_schedule(), transcript).unwrap();
    let proof = recorded.proof;
    let mut nonces = vectors.finish().unwrap().0;
    nonces.extend(proof.pow_nonces);
    check_nonces(d, tape + 32, nonces);
    for (t, round) in proof.round_polynomials.iter().enumerate() {
        let wire = field_bytes(round.coeffs_except_linear_term());
        assert_eq!(read(d, tape + 96 + 128 * t as u64, wire.len()), wire);
    }
    for ((p, (view, draw, cycles)), group) in parts
        .iter()
        .zip(openings)
        .zip(outcomes.as_chunks::<LINK_MEMBER_COUNT>().0)
    {
        let (wire, claims) = finish_link(p.shape, p.geometry, &cycles, &draw, group).unwrap();
        assert_eq!(read(d, view.wire, 16 * view.outputs), field_bytes(&wire));
        assert_eq!(
            read(d, view.point, 16 * group[0].point.len()),
            field_bytes(&group[0].point)
        );
        assert_eq!(
            read(d, view.linear, 16 * view.outputs),
            field_bytes(&claims.iter().map(|c| c.value).collect::<Vec<_>>())
        );
    }
}
