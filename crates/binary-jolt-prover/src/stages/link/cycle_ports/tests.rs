#![expect(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    reason = "fixed eight-cycle traces with checked fixture construction"
)]

mod trace;

use crate::prover::backend::HostedDeviceSpec;
use crate::stages::hosted::{prove_standalone, HostedProver};
use binary_jolt_verifier::claims::router_cycle::ports::PortCells;
use binary_jolt_verifier::points::lift;
use binary_jolt_verifier::proof::RouterCycleValues;
use binary_jolt_verifier::stages::hosted::{verify_standalone, HostSchedule, HostedMember};
use binary_jolt_verifier::stages::router::cycles::ports::{
    check_port_advice_coverage, ClassLinkValues, FlagLinkValues, PortLinkValues, PortLinks,
};
use binary_jolt_verifier::transcript::{recorded_fixture, RecordedTranscript};
use jolt_field::{One, Zero, F128};
use jolt_verifier::VerifierError;
use trace::{
    draws, f, links, r_bit, record_sums, trace_sums, Case, CLASS_CYCLES, KECCAK_CYCLES, LOG_T,
};

/// A proof of the members of `links` over `case`, verified with the sent
/// targets, router cells and port values the prover's outputs give.
struct Run {
    claims: Vec<F128>,
    outputs: Vec<Vec<F128>>,
    router: RouterCycleValues,
    values: PortLinkValues,
    verified: Result<(), VerifierError>,
}

impl Run {
    fn new(links: &PortLinks, case: &Case) -> Self {
        let mut transcript: RecordedTranscript = recorded_fixture(b"port-links");
        let draws = links.draw(&mut transcript).unwrap();
        let provers = case.provers(links, &draws);
        assert!(provers.iter().all(|prover| {
            match prover.device_spec() {
                Some(HostedDeviceSpec::PortLink(spec)) => {
                    spec.terms().len() > 0
                        && spec
                            .outputs
                            .iter()
                            .all(|&column| column < spec.columns().len())
                }
                _ => false,
            }
        }));
        let claims: Vec<_> = provers.iter().map(HostedProver::input_claim).collect();
        let degrees: Vec<_> = provers.iter().map(|p| p.degrees().to_vec()).collect();
        let degrees: Vec<_> = degrees.iter().map(Vec::as_slice).collect();
        let schedule = HostSchedule::standalone(&degrees).unwrap().into_schedule();
        let boxed = provers
            .into_iter()
            .map(|p| Box::new(p) as Box<dyn HostedProver>)
            .collect();
        let mut prover = transcript.fork();
        let (recorded, outcomes) = prove_standalone(boxed, schedule.clone(), &mut prover).unwrap();
        let outputs: Vec<_> = outcomes.into_iter().map(|o| o.output_claims).collect();

        let flags = links.flags.len();
        let first = &outputs[0];
        let (registers, inc_link, advice, imm) = if flags == 0 {
            (2, first[1], F128::one(), F128::zero())
        } else {
            (5, first[4], first[8], first[9])
        };
        let mut router = RouterCycleValues {
            straddle: None,
            rs1_value: first[registers],
            rs2_value: first[registers + 1],
            rd_pre_value: first[registers + 2],
            imm,
            fall_through_pc: F128::zero(),
            pc_plus_imm: F128::zero(),
            pc: F128::zero(),
            next_pc: F128::zero(),
            variant_bits: F128::zero(),
            variant: F128::zero(),
            advice: Some(advice),
            shift_kind: F128::zero(),
            pos_ra_0: F128::zero(),
            pos_ra_1: F128::zero(),
            ram_read_value: F128::zero(),
            access_kind: F128::zero(),
            inc: None,
            key_kind: F128::zero(),
            branch: F128::zero(),
            should_branch: F128::zero(),
            exit: None,
            common_inc_link: None,
            ports: PortLinkValues::default(),
        };
        let values = PortLinkValues {
            flags: outputs[..flags]
                .iter()
                .zip(&claims)
                .map(|(out, &z_link)| FlagLinkValues {
                    z_link,
                    weights: out[..4].to_vec(),
                    count: out[10],
                })
                .collect(),
            classes: outputs[flags..]
                .iter()
                .zip(&claims[flags..])
                .map(|(out, &z_link)| ClassLinkValues {
                    z_link,
                    weight: out[0],
                })
                .collect(),
            inc_link: Some(inc_link),
        };
        router.ports = values.clone();
        let verified = links
            .members(&draws, &values, &router, LOG_T, &r_bit())
            .and_then(|members| {
                let members: Vec<&dyn HostedMember> =
                    members.iter().map(|m| m as &dyn HostedMember).collect();
                verify_standalone(
                    "router.cycles",
                    &members,
                    &schedule,
                    &recorded.proof,
                    &mut transcript,
                )
                .map(|_| ())
            });
        Self {
            claims,
            outputs,
            router,
            values,
            verified,
        }
    }

    fn coverage(&self) -> Result<(), VerifierError> {
        check_port_advice_coverage(&self.router, F128::zero(), None)
    }
}

/// The sent `z_link` targets, flag families then classes, in the order their
/// record hosts take them.
fn sent(values: &PortLinkValues) -> Vec<F128> {
    let flags = values.flags.iter().map(|link| link.z_link);
    flags
        .chain(values.classes.iter().map(|link| link.z_link))
        .collect()
}

fn assert_rejected(result: &Result<(), VerifierError>, expected: &str) {
    assert!(
        matches!(result, Err(VerifierError::StageClaimSumcheckFailed { reason, .. }) if reason == expected),
        "{result:?}"
    );
}

// keep: (c) the proven targets equal the trace-side and record-side sums computed directly
#[test]
fn port_link_members_match_direct_cycle_sums() {
    let links = links(true, true);
    let case = Case::honest(&links);
    let draws = draws(&links);
    let targets = record_sums(&links, &draws, &[0, 1, 2, 3]);
    assert_eq!(trace_sums(&links, &draws, &case), targets);
    let run = Run::new(&links, &case);
    assert_eq!(run.claims, targets);
    assert!(run.verified.is_ok(), "{:?}", run.verified);
    assert_eq!(sent(&run.values), targets);
    assert_eq!(run.outputs[0][4], run.outputs[1][1]);
}

// keep: (c) a class link has one weight and the cell at slot 1, and ignores Advice and Imm
#[test]
fn class_link_uses_one_weight_and_no_advice_terms() {
    let links = links(false, true);
    let mut case = Case::honest(&links);
    let targets = record_sums(&links, &draws(&links), &[]);
    let run = Run::new(&links, &case);
    assert!(run.verified.is_ok(), "{:?}", run.verified);
    assert_eq!(sent(&run.values), targets);
    assert_eq!(run.outputs[0].len(), 2 + links.classes[0].registers.len());
    assert_eq!(run.values.inc_link, Some(run.outputs[0][1]));
    for &j in &CLASS_CYCLES {
        case.cycles[j].advice = F128::zero();
        case.cycles[j].imm = f(77);
    }
    assert_eq!(sent(&Run::new(&links, &case).values), targets);
}

/// A proof over `case` verifies, and its sent target differs from the
/// honest record-side sum its record host reduces.
fn assert_target_rejected(links: &PortLinks, case: &Case) {
    let run = Run::new(links, case);
    assert!(run.verified.is_ok(), "{:?}", run.verified);
    let targets = record_sums(links, &draws(links), &[0, 1, 2, 3]);
    assert_ne!(sent(&run.values), targets);
}

// keep: (e) a call whose Imm carries another flavour's code, or whose Advice is zero, misses the record-side sum
#[test]
fn wrong_advice_code_is_rejected() {
    let links = links(true, false);
    let other = lift(u64::from(links.flags[0].flavours[1].code), &r_bit()).unwrap();
    let changes: [&dyn Fn(&mut PortCells); 2] = [
        &|cycle| {
            cycle.imm = other;
        },
        &|cycle| {
            cycle.advice = F128::zero();
        },
    ];
    for change in changes {
        let mut case = Case::honest(&links);
        change(&mut case.cycles[KECCAK_CYCLES[0]]);
        assert_target_rejected(&links, &case);
    }
}

// keep: (e) an executed advice call with no live record fails the port-aware coverage check
#[test]
fn missing_record_is_rejected() {
    let links = links(true, false);
    let mut case = Case::honest(&links);
    Run::new(&links, &case).coverage().unwrap();
    case.keccak[2].flavour = None;
    let missing = Run::new(&links, &case);
    assert!(missing.verified.is_ok(), "{:?}", missing.verified);
    let targets = record_sums(&links, &draws(&links), &[0, 1, 3]);
    assert_eq!(sent(&missing.values), targets);
    assert_rejected(
        &missing.coverage(),
        "advice coverage disagrees with Advice(r_3)",
    );
}

// keep: (e) a nonzero register increment at a memory-only call misses the record-side sum
#[test]
fn changed_rd_is_rejected() {
    let links = links(true, false);
    let mut case = Case::honest(&links);
    case.cycles[KECCAK_CYCLES[0]].inc_link = f(9);
    assert_target_rejected(&links, &case);
}
