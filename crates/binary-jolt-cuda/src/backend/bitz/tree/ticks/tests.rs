//! Synthetic resident cursors for geometries outside the release guest fixture.
#![expect(
    clippy::unwrap_used,
    reason = "fixtures have checked shapes and fixed schedules"
)]

use super::batch::{
    eval_raw_quartic, interpolate_raw_quartic, raw_quartic, BatchPhase, BatchRound,
    GLOBAL_STATE_FIELDS,
};
use super::joint::{
    abi::{
        DeviceCommand, DeviceCursorCounts, DeviceHeader, DeviceReceipt, ErrorLatch, JointError,
        JointInvocation, LeaseRange, ScheduleArenaLayout, LEASE_LIMIT_BYTES, OP_CHILDREN,
        OP_COLUMNS, OP_LEAVES, OP_ROOTS, OP_ROUND, OP_SELECTOR, OP_SLOTS, TICK_ERR_BOUNDS,
        TICK_ERR_CLAIM, TICK_ERR_GRIND, TICK_ERR_ORDER, TICK_ERR_POLY, TICK_OK,
    },
    bitz::RealBitzProducer,
    device::{
        host_ffi, BitzBatchStepKind, ResidentBitzBatch, ResidentBitzBatchLayer,
        ResidentBitzBatchStep, ResidentJointDispatch, TickContextBinding,
    },
    drain::{drain_and_encode, ResidentDrain},
    driver::{
        AbsentBridge, BigintBridgeProducer, GrindProvider, JointDriver, KeccakProducer,
        RegistrationReceipt, SpongeGrindProvider,
    },
    keccak::{with_real_keccak, KeccakFaults},
    plan::{GraphCache, JointPlan},
};
use super::ticks::{
    bounded_grind, reserve, Front, Mix, Op, Plan, PlanError, Round, Step, Writer, CAPACITY,
};
use super::{row_bases, TreeLayout};
use crate::bitz::tree::launch::{StepBind, StepRound, TreeArgs, TreeOperation, TreeStep};
#[cfg(feature = "cuda")]
use crate::device::Device;
#[cfg(not(feature = "cuda"))]
use crate::device::ProofContext;
use crate::device::{DeviceTable, Shape as DeviceShape, BITZ_FRONT, OUTER};
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_integer::{Modulus, ProofPrime, Residue};
use binary_jolt_keccak::{
    EventSchedule, OutputClaim, PermutationStatement, Shape, Witness as KeccakWitness,
};
use binary_jolt_prover::bitz::exponent::BitzWitness;
use binary_jolt_transcript::{
    schedule::{Channel, ValueRange},
    ScriptedLaneInspection,
};
use binary_jolt_verifier::{
    bitz::{
        bridge::{
            claims::SourceId,
            ports::{register_port_gathers, PortGatherEndpoint},
        },
        exponent::{
            batch::Batch, gkr::combine_children, proof::ProofWriter,
            verify as verify_standalone_bitz, verify_joint_chains, PublicInput,
        },
        leaves::{combine as combine_leaves, CompiledLeaves},
        piop::IntegerLayout,
        plan::{BitzVersion, Levels},
        tensor::CoefficientTensor,
    },
    chains::Chains,
    grinding::{
        GrindBits, GroupKind, PhaseGroups, PhaseSite, PhaseTable, VectorChallenges, VectorProver,
    },
    hash_suite::HashSuite,
    transcript::{recorded_fixture, PreparedTranscript, RecordedTranscript},
};
use jolt_field::F128;
use jolt_poly::{eval_round_wire, WireFormat};
use jolt_transcript::FieldTranscript;

const ZERO: F128 = F128::from_raw(0);
const ONE: F128 = F128::from_raw(1);

fn levels(n: u8, rows: &[u8]) -> Levels {
    Levels::checked(n, rows, &BitzVersion::XBIGINT).unwrap()
}

fn chains(b: &Levels, depth: usize) -> Chains<'_> {
    let k = (depth != 0).then(|| Shape::new(9, depth).unwrap());
    Chains::new((!b.is_empty()).then_some(b), k)
}

fn schedule(b: &Levels, depth: usize, front: Front) -> Plan {
    Plan::lower(chains(b, depth), b, front).unwrap()
}

// keep: (d) An empty forest has no operations. A present zero-round layer still has children.
#[test]
fn absence_and_empty_prefixes() {
    let none = Levels::absent();
    let zero = levels(2, &[2]);
    let ops = |b, depth| {
        schedule(b, depth, Front::default())
            .commands()
            .iter()
            .map(|c| c.op)
            .collect::<Vec<_>>()
    };
    assert_eq!(ops(&none, 0), [Op::Outer]);
    assert_eq!(
        ops(&zero, 0),
        [
            Op::BitzHead,
            Op::Roots,
            Op::BeginLayer(ValueRange { start: 3, len: 0 }),
            Op::Children,
            Op::Check,
            Op::Selector { bits: 1 },
            Op::Leaves,
            Op::Normalize,
            Op::Outer
        ]
    );
    let shared = ops(&zero, 12);
    let start = shared
        .iter()
        .position(|&op| matches!(op, Op::BeginLayer(_)))
        .unwrap();
    assert_eq!(
        &shared[start..start + 3],
        &[
            Op::BeginLayer(ValueRange {
                start: (start + 3) as u32,
                len: 17
            }),
            Op::BindInput,
            Op::Prologue
        ]
    );
    let rounds: Vec<_> = shared
        .iter()
        .filter_map(|op| if let Op::Round(r) = op { Some(r) } else { None })
        .collect();
    assert_eq!(rounds.len(), 17);
    assert!(rounds
        .iter()
        .all(|r| r.bitz == Step::Pad && r.degree == 3 && r.bits == 2));
    assert_eq!(rounds.last().unwrap().keccak, Step::Last);
    assert_eq!(
        &shared[start + 20..start + 25],
        &[
            Op::Children,
            Op::Terminals,
            Op::Check,
            Op::Selector { bits: 1 },
            Op::Beta
        ]
    );
    let one = schedule(&levels(3, &[2]), 0, Front::default());
    let draw = one
        .commands()
        .iter()
        .find(|c| matches!(c.op, Op::Columns { .. }))
        .unwrap();
    assert_eq!(draw.op, Op::Columns { bits: 0 });
    assert_eq!(draw.challenges, 0..1);
    assert!(draw.nonces.is_empty());
}

// keep: (c) Layers end together, while each member starts at coordinate zero.
#[test]
fn end_aligned_layers_and_offset_zero_rounds() {
    let b = levels(12, &[12]);
    for depth in [0, 4, 6, 12] {
        let plan = schedule(&b, depth, Front::default());
        let ops: Vec<_> = plan.commands().iter().map(|cmd| cmd.op).collect();
        let mut seen = Vec::new();
        let mut leading = 0;
        for (entry, c) in plan.commands().iter().enumerate() {
            match c.op {
                Op::KeccakLayer { rounds } => {
                    assert_eq!(
                        Some(rounds as usize),
                        chains(&b, depth).keccak_shape().map(|s| s.layer_rounds())
                    );
                    assert_eq!((c.bitz, c.keccak), (None, Some(leading)));
                    leading += 1;
                }
                Op::BeginLayer(span) => {
                    let start = span.start as usize;
                    let end = start + span.len as usize;
                    if c.keccak.is_none() {
                        assert_eq!(span.len, u32::from(c.bitz.unwrap()) * 2);
                        if span.len == 0 {
                            assert_eq!(start, entry + 1);
                        } else {
                            assert_eq!(ops[entry..start], [c.op, Op::BindInput]);
                        }
                        assert_eq!(
                            ops[end..end + 3],
                            [Op::Children, Op::Check, Op::Selector { bits: 1 }]
                        );
                        assert!(matches!(ops[end + 3], Op::BeginLayer(_) | Op::Leaves));
                    }
                    for (i, cmd) in plan.commands()[start..end].iter().enumerate() {
                        assert!(matches!(cmd.op, Op::Round(r) if r.index as usize==i));
                        assert_eq!(cmd.op.channel(), Some(Channel::Private));
                        assert_eq!((cmd.bitz, cmd.keccak), (c.bitz, c.keccak));
                    }
                    assert_eq!(plan.commands()[end].op, Op::Children);
                    seen.push((c.bitz, c.keccak));
                }
                Op::Round(r) => {
                    let length = u32::from(c.bitz.unwrap()) * 2;
                    assert_eq!(
                        r.bitz,
                        if r.index >= length {
                            Step::Pad
                        } else if r.index + 1 == length {
                            Step::Last
                        } else {
                            Step::Active
                        }
                    );
                    if c.keccak.is_none() {
                        assert_eq!(
                            (r.keccak, r.degree, r.bits, c.writer),
                            (Step::Absent, 4, 2, Writer::Bitz)
                        );
                    } else if r.index == 0 {
                        assert_eq!(r.keccak, Step::Active);
                    }
                }
                _ => {}
            }
        }
        assert_eq!(usize::from(leading), depth.saturating_sub(6));
        let pairs: Vec<_> = (0u8..6)
            .map(|i| (Some(i), (depth as u8 + i).checked_sub(6)))
            .collect();
        assert_eq!(seen, pairs);
    }
}

fn register_ram(transcript: &mut RecordedTranscript) -> [F128; 2] {
    let endpoints = [SourceId::RamPre, SourceId::RamPost].map(|source| PortGatherEndpoint {
        source,
        value: ONE,
        weights: Vec::new(),
    });
    register_port_gathers(&endpoints, transcript)
        .unwrap()
        .map(|gather| gather.value)
}

// keep: (d) Registration consumes the post-split cursor in a shared proof and precedes standalone K.
#[test]
fn split_and_registration_order() {
    let bitz = schedule(
        &levels(12, &[12]),
        0,
        Front {
            registration: true,
            mixed: false,
        },
    );
    let tail: Vec<_> = bitz
        .commands()
        .iter()
        .rev()
        .take(4)
        .map(|cmd| cmd.op)
        .collect();
    assert_eq!(
        tail,
        [Op::Outer, Op::BigintRegistration, Op::Normalize, Op::Leaves]
    );
    for b in [Levels::absent(), levels(12, &[12])] {
        for mixed in [false, true] {
            for registration in [false, true] {
                let plan = schedule(
                    &b,
                    12,
                    Front {
                        mixed,
                        registration,
                    },
                );
                // Let the verifier order the protected draws, including the optional bridge.
                let mut sites = vec![PhaseSite::KeccakLow];
                if mixed {
                    sites.push(PhaseSite::KeccakTop);
                }
                if registration {
                    sites.insert(0, PhaseSite::BigintRegistration);
                }
                let phases = PhaseTable::for_phases(sites.into_iter().map(|site| {
                    let mut group = PhaseGroups::new(site);
                    group.push(GroupKind::Point { len: 2 }, 0);
                    group
                }))
                .unwrap()
                .with_shared_ticks(!b.is_empty())
                .planned_phases();
                let mut oracle = recorded_fixture(b"ticks-vectors");
                let mut reference = VectorProver::for_statement(phases.clone());
                for phase in &phases {
                    assert_eq!(
                        reference.draw(&mut oracle, phase.site(), 2).unwrap().len(),
                        2
                    );
                }
                let expected_ram = register_ram(&mut oracle);
                let mut vectors = VectorProver::for_statement(phases);
                let mut transcript = recorded_fixture(b"ticks-vectors");
                let mut before_registration = None;
                let mut vector = 0;
                let mut boundaries = vec![];
                for c in plan.commands() {
                    let sites: &[_] = match c.op {
                        Op::KeccakHead if mixed => &[PhaseSite::KeccakLow, PhaseSite::KeccakTop],
                        Op::KeccakHead => &[PhaseSite::KeccakLow],
                        Op::BigintRegistration => &[PhaseSite::BigintRegistration],
                        _ => &[],
                    };
                    if c.op == Op::BigintRegistration && !b.is_empty() {
                        before_registration = Some(transcript.fork());
                    }
                    assert_eq!(c.vectors.start, vector);
                    for &site in sites {
                        assert_eq!(vectors.draw(&mut transcript, site, 2).unwrap().len(), 2);
                        vector += 1;
                    }
                    assert_eq!(c.vectors.end, vector);
                    if c.op == Op::RegisterRam {
                        let actual = register_ram(&mut transcript);
                        assert_eq!(actual, expected_ram, "RAM must use the latest transcript");
                        assert_eq!(transcript.state(), oracle.state());
                        if registration && !b.is_empty() {
                            let mut stale = before_registration.take().unwrap();
                            assert_ne!(register_ram(&mut stale), expected_ram);
                        }
                    }
                    if matches!(
                        c.op,
                        Op::KeccakHead
                            | Op::Leaves
                            | Op::Normalize
                            | Op::KeccakTail
                            | Op::Split
                            | Op::BigintRegistration
                            | Op::RegisterRam
                            | Op::Outer
                    ) {
                        boundaries.push(c.op);
                    }
                }
                assert!(vectors.finish().is_ok());
                let mut expected = vec![Op::KeccakHead];
                if !b.is_empty() {
                    expected.extend([Op::Leaves, Op::Normalize]);
                }
                expected.extend([Op::KeccakTail, Op::Split]);
                if registration {
                    expected.insert(
                        if b.is_empty() { 0 } else { expected.len() },
                        Op::BigintRegistration,
                    );
                }
                expected.extend([Op::RegisterRam, Op::Outer]);
                assert_eq!(boundaries, expected);
            }
        }
    }
}

/// Replay deterministic writer cursors with the smallest and largest valid
/// nonce at every site. Check inline LE words independently of the codec.
fn wire(plan: &Plan, writer: Writer, seed: u128, last: bool) -> Vec<u8> {
    let mut codec = ProofWriter::default();
    let mut fields = vec![];
    let mut count = 0;
    for c in plan.commands().iter().filter(|c| c.writer == writer) {
        assert_eq!(
            c.fields.start as usize * 16 + count as usize * 8,
            fields.len()
        );
        assert_eq!(c.nonces.start, count);
        for i in c.fields.clone() {
            let value = seed + u128::from(i);
            fields.extend(value.to_le_bytes());
            codec.values(&[F128::from_raw(value)]);
        }
        let bits = match c.op {
            Op::Round(r) => r.bits,
            Op::Columns { bits } | Op::Slots { bits } | Op::Selector { bits } => bits,
            _ => 0,
        };
        let nonce = GrindBits::new(bits).map(|b| if last { b.nonce_bound() - 1 } else { 0 });
        codec.nonce(bits, nonce).unwrap();
        if let Some(n) = nonce {
            fields.extend(n.to_le_bytes());
            count += 1;
        }
        assert_eq!(c.nonces.end, count);
    }
    assert_eq!(fields.len() as u64, plan.bytes(writer));
    assert_eq!(fields, codec.finish());
    fields
}

// keep: (d) Historical controls have distinct populations but the two large cuts share geometry.
#[test]
fn control_allocations_and_wire() {
    for (cut, m, x, n, rows, bitz, shared) in [
        (2, 66_162, 255_910, 29, &[11, 11, 12, 12][..], 608, 14_232),
        (1, 121_795, 648_997, 31, &[11; 6], 704, 15_424),
        (6, 2_525_924, 66_384, 31, &[11; 6], 704, 15_424),
    ] {
        let b = levels(n, rows);
        let shape = Chains::new(Some(&b), Some(Shape::new(18, 12).unwrap()));
        assert_eq!(shape.ticked_keccak(), 0xfc0);
        let plan = Plan::lower(
            shape,
            &b,
            Front {
                mixed: true,
                registration: true,
            },
        )
        .unwrap();
        assert!(size_of_val(plan.commands()) <= 65_536);
        assert_eq!(plan.bytes(Writer::Bitz), bitz);
        assert_eq!(plan.bytes(Writer::Shared), shared);
        let k = shape.keccak_shape().unwrap();
        let mask = shape.ticked_keccak();
        let native = EventSchedule::new(k, mask).unwrap();
        let nonce_count = native.nonce_bits().unwrap().len();
        assert_eq!((k.proof_len_with_ticks(mask), nonce_count), (1076, 198));
        // K's two-partition fixture includes 62 output/split and 40 early fields.
        let k_bytes = (k.proof_len_with_ticks(mask) + 62 + 40) * 16 + nonce_count * 8;
        assert_eq!(
            k_bytes as u64 + bitz + shared,
            if cut == 2 { 35_272 } else { 36_560 }
        );
        let mut active = [0; 3];
        let mut widths = [0; 2];
        let mut ends = [0; 2];
        let mut challenge = 0;
        for c in plan.commands() {
            assert_eq!(c.challenges.start, challenge);
            challenge = c.challenges.end;
            if let Op::Round(r) = c.op {
                let pad = r.bitz == Step::Pad;
                assert_eq!((r.degree, r.bits), if pad { (3, 2) } else { (5, 3) });
                assert_eq!(c.fields.len(), r.degree as usize);
                assert_eq!(c.nonces.len(), 1);
                assert_eq!(c.challenges.len(), 1);
                active[if pad {
                    1
                } else if r.keccak == Step::Pad {
                    2
                } else {
                    0
                }] += 1;
                widths[usize::from(pad)] += 1;
                ends[0] += usize::from(r.bitz == Step::Last);
                ends[1] += usize::from(r.keccak == Step::Last);
            }
        }
        assert_eq!(ends, [6, 6]);
        assert_eq!(
            (active, widths),
            if cut == 2 {
                ([147, 9, 9], [156, 9])
            } else {
                ([154, 2, 20], [174, 2])
            }
        );
        let seed = ((m as u128) << 64) | x as u128;
        for last in [false, true] {
            assert_eq!(
                wire(&plan, Writer::Shared, seed, last).len(),
                shared as usize
            );
            let b_len = wire(&plan, Writer::Bitz, seed, last).len();
            assert_eq!(b_len as u64, bitz);
        }
    }
}

// keep: (c) The independent prelude scales each terminal by precisely its inactive suffix.
#[test]
fn padded_claims_and_zero_equality_coordinate() {
    for (b, log) in [
        (levels(2, &[2]), 9),
        (levels(31, &[11; 6]), 18),
        (levels(32, &[11; 6]), 9),
    ] {
        let chains = Chains::new(Some(&b), Some(Shape::new(log, 12).unwrap()));
        let plan = Plan::lower(chains, &b, Front::default()).unwrap();
        for tick in chains.ticks().filter(|t| t.bitz.is_some()) {
            let weights = [F128::from_raw(3), F128::from_raw(5)];
            let inputs = [F128::from_raw(7), F128::from_raw(11)];
            let prelude = tick.prelude(inputs, weights).unwrap();
            for erase in [false, true] {
                let mut mix = Mix::new(inputs, weights);
                assert_eq!(mix.sum(), prelude.claimed_sum);
                let mut point = vec![];
                let mut raw = inputs;
                let mut prefix = ONE;
                let mut cofactor = inputs[0];
                for c in plan
                    .commands()
                    .iter()
                    .filter(|c| c.keccak.map(usize::from) == tick.keccak)
                {
                    let Op::Round(r) = c.op else { continue };
                    // At tau = 0 the raw claim fixes the constant term only.
                    let mut b_poly = vec![cofactor, ONE, ZERO, ZERO, ONE];
                    super::ticks::weight_equality(&mut b_poly, prefix, ZERO);
                    assert_eq!(
                        b_poly,
                        [
                            prefix * cofactor,
                            prefix * (cofactor + ONE),
                            prefix,
                            ZERO,
                            prefix,
                            prefix
                        ]
                    );
                    let k_poly = [ONE, raw[1], ZERO, ZERO];
                    let polys = [
                        if r.bitz == Step::Pad {
                            &[][..]
                        } else {
                            &b_poly[..]
                        },
                        if r.keccak == Step::Pad {
                            &[][..]
                        } else {
                            &k_poly[..]
                        },
                    ];
                    let rho = if erase && polys.iter().any(|p| p.is_empty()) {
                        ONE
                    } else {
                        F128::from_raw(2 + u128::from(r.index))
                    };
                    let pending = mix.prepare(r, polys).unwrap();
                    assert_eq!(pending.wire().len(), r.degree as usize);
                    pending.bind(rho).unwrap();
                    if !polys[0].is_empty() {
                        prefix *= ONE + rho;
                        cofactor += rho + rho * rho * rho * rho;
                        raw[0] = prefix * cofactor;
                    }
                    if !polys[1].is_empty() {
                        raw[1] = ONE + rho * raw[1];
                    }
                    point.push(rho);
                }
                assert_eq!(point.len(), prelude.max_num_vars);
                let scales = [0, 1].map(|i| prelude.member_output_scale(i, &point).unwrap());
                assert_eq!(
                    mix.sum(),
                    weights[0] * scales[0] * raw[0] + weights[1] * scales[1] * raw[1]
                );
                assert!(mix.terminal(raw));
                for i in [0, 1] {
                    let mut changed = raw;
                    changed[i] += ONE;
                    assert_eq!(mix.terminal(changed), scales[i] == ZERO);
                }
            }
        }
    }
}

// keep: (b) Search completes a batch before selecting its minimum and includes the final nonce.
#[test]
fn competing_hits_last_nonce_and_exhaustion() {
    let mut attempted = false;
    assert_eq!(
        bounded_grind(0, |_| {
            attempted = true;
            false
        }),
        Ok(None)
    );
    assert!(!attempted);
    assert_eq!(bounded_grind(26, |_| false), Err(PlanError::Difficulty));
    let mut trials = vec![];
    assert_eq!(
        bounded_grind(1, |n| {
            trials.push(n);
            matches!(n, 34 | 43 | 65)
        }),
        Ok(Some(34))
    );
    assert_eq!(trials.len(), 64);
    assert_eq!(bounded_grind(1, |n| n == 255), Ok(Some(255)));
    assert_eq!(
        bounded_grind(1, |n| {
            assert!(n < 256);
            false
        }),
        Err(PlanError::Exhausted)
    );
}

// keep: (e) Plan limits, cursor arithmetic, geometry and participant widths fail closed.
#[test]
fn rejects_invalid_ranges_and_polynomials() {
    let mut cursor = u32::MAX - 1;
    assert_eq!(reserve(&mut cursor, 2), Err(PlanError::Overflow));
    assert_eq!(cursor, u32::MAX - 1);
    let b = levels(12, &[12]);
    let shape = chains(&b, 6);
    let n = schedule(&b, 6, Front::default()).commands().len();
    for capacity in [n - 1, CAPACITY + 1] {
        assert_eq!(
            Plan::with_capacity(shape, &b, Front::default(), capacity).err(),
            Some(PlanError::Capacity)
        );
    }
    assert!(Plan::with_capacity(shape, &b, Front::default(), n).is_ok());
    assert_eq!(
        Plan::lower(shape, &Levels::absent(), Front::default()).err(),
        Some(PlanError::Geometry)
    );
    assert_eq!(
        Plan::lower(
            chains(&b, 0),
            &b,
            Front {
                mixed: true,
                registration: false
            }
        )
        .err(),
        Some(PlanError::Geometry)
    );
    let r = Round {
        index: 0,
        bitz: Step::Active,
        keccak: Step::Active,
        degree: 5,
        bits: 3,
    };
    let mut mix = Mix::new([ONE; 2], [ONE; 2]);
    assert_eq!(
        mix.prepare(r, [&[ZERO; 5], &[ZERO; 4]]).err(),
        Some(PlanError::Polynomial)
    );
    assert_eq!(
        mix.prepare(r, [&[ZERO; 6], &[ZERO; 4]]).err(),
        Some(PlanError::Claim)
    );
}

mod joint_tests;
mod resident_tests;
