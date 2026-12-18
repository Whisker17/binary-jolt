//! Tests for stride-32 port specialization and straddle Address support in
//! `reduce_natives`.

#![expect(clippy::unwrap_used, reason = "test fixtures panic on invalid setup")]

use std::collections::BTreeMap;
use std::sync::Arc;

use binary_jolt_arith::{Addon, Configuration, Layout};
use binary_jolt_isa::{BigintFlavour, PortCall};
use binary_jolt_prover::prover::backend::{
    HostedDeviceSpec, PortCarrierSpec, PortSendSpec, PortTableSpec,
};
use binary_jolt_prover::stages::hosted::device::SymbolicPortFamily;
use binary_jolt_prover::stages::hosted::HostedProver;
use binary_jolt_prover::stages::link::ports::{
    FactoredPortWeights, Lanes, PortRecord, PortWitness,
};
use binary_jolt_prover::state::ProofScope;
use binary_jolt_verifier::bitz::bridge::claims::SourceId;
use binary_jolt_verifier::bitz::bridge::ports::{PortLaneWeight, PortView};
use binary_jolt_verifier::bitz::bridge::weights::{Omega, OmegaTensor};
use binary_jolt_verifier::points::{eq, eq_index, lift};
use binary_jolt_verifier::public::routes::SHORT_VARIABLES;
use binary_jolt_verifier::stages::link::pointer::{MirrorCoefficients, PointerLayout};
use binary_jolt_verifier::stages::link::record::RecordRelation;
use binary_jolt_verifier::stages::memory::read::ports::{RamPortFields, RamPortPlan};
use binary_jolt_verifier::stages::reduce::cycles::bits_reduction::{
    BitsColumnClaim, BitsReductionInputClaims,
};
use binary_jolt_verifier::stages::reduce::cycles::{
    BitsReduction, BitsReductionChallenges, BytecodeReadCycle, ChunkMirror, ChunkMirrorChallenges,
    RamRaProduct, RamRaProductChallenges,
};
use binary_jolt_verifier::stages::reduce::ports::{
    family_members, member_targets, FamilyBound, FamilyDraws, FamilyLowering, Functional, LateLink,
    LinkSelector, LinkTerm, PortFamily, PortGeometry, PortLink, PortMember, PortPoints, PortReads,
    PortSegments, Selector, TileTable, WordSource,
};
use binary_jolt_verifier::statement::FamilyDescriptor;
use jolt_field::{Zero, F128};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, RoundGroupKey, SumcheckError};

use super::compact::{COMPACT_HOT_SLOTS, COMPACT_MAX_SLOTS};
use super::lower;
use super::{
    expected_port_relations, CompactPortFamilyImage, PortProjectionCapacities, PortProjectionPlan,
    PortSourceBinding, PORT_MAX_DEGREE,
};
use crate::device::schedule::bytecode::projection::{Family, Group};
use crate::device::schedule::hosted_records::{HostedRecordError, RecordImage, MAX_WIDTH};
use crate::device::schedule::ram::ports::{
    CompactPortIdentity, CompactPortKind, ValidatedCompactPortSlot,
};
use crate::device::schedule::reduce_natives::NativesInputs;
use crate::device::{Shape, MEMORY_BYTECODE};

const CONFIG: Configuration = Configuration::ALL_ON.with(Addon::Xbigint);
const CYCLE_BITS: usize = 26;
const RAM_BITS: usize = 25;
const ORIGIN: u64 = 0x7c00_0000;

fn rand_fields(mut state: u128) -> impl Iterator<Item = F128> {
    std::iter::from_fn(move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        Some(F128::from_raw(state))
    })
}

fn take_fields(it: &mut impl Iterator<Item = F128>, n: usize) -> Vec<F128> {
    it.take(n).collect()
}

fn out_word(call: usize, lane: usize) -> u64 {
    ((call * 64 + lane) as u64 ^ 0x51ed).wrapping_mul(0xd6e8_feb8_6659_fd93)
}

fn ram_layout(chunks: usize, origin: u64) -> Layout {
    Layout::new_with_configuration(19, RAM_BITS, origin, CONFIG)
        .unwrap()
        .with_read_address_counts(7, chunks)
        .unwrap()
}

struct FamilyFixture {
    geometry: PortGeometry,
    records: Vec<PortRecord>,
    members: Vec<PortMember>,
    targets: Vec<F128>,
    parameters: FamilyDraws,
    points: PortPoints,
    pushed: Option<FactoredPortWeights>,
}

struct TestCarrier {
    family: Arc<SymbolicPortFamily>,
    member: usize,
    relation: RecordRelation,
    input: F128,
    send: Option<TestSend>,
}

struct TestSend {
    family: PortFamily,
    points: PortPoints,
    mirror: Vec<Vec<MirrorCoefficients>>,
    opened: BTreeMap<Functional, usize>,
    tables: Vec<PortTableSpec>,
}

impl ProveRounds<F128> for TestCarrier {
    fn num_rounds(&self) -> usize {
        self.family.members()[self.member].degrees.len()
    }

    fn prove_round(
        &mut self,
        _bind: Option<F128>,
        _round: usize,
        _previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        Err(SumcheckError::backend(HostedRecordError::Unsupported))
    }

    fn finish_rounds(&mut self, _bind: F128) -> Result<(), SumcheckError<F128>> {
        Err(SumcheckError::backend(HostedRecordError::Unsupported))
    }
}

impl HostedProver for TestCarrier {
    fn device_spec(&self) -> Option<HostedDeviceSpec<'_>> {
        Some(HostedDeviceSpec::PortCarrier(PortCarrierSpec {
            relation: self.relation,
            kernel: None,
            symbolic: self.family.member_spec(self.member),
            send: self.send.as_ref().map(|send| PortSendSpec {
                family: &send.family,
                points: &send.points,
                mirror: &send.mirror,
                opened: &send.opened,
                tables: &send.tables,
                replay: None,
            }),
        }))
    }

    fn degrees(&self) -> &[usize] {
        &self.family.members()[self.member].degrees
    }

    fn serial_group(&self) -> Option<&RoundGroupKey> {
        Some(self.family.identity())
    }

    fn input_claim(&self) -> F128 {
        self.input
    }

    fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
        Ok(Vec::new())
    }
}

fn build_virtual_fixture(
    id: usize,
    family: PortFamily,
    records: Vec<PortRecord>,
    seed: u128,
) -> FamilyFixture {
    let mut rng = rand_fields(seed);
    let r_bit = take_fields(&mut rng, 6);
    let points = PortPoints {
        straddle: None,
        a_ram: take_fields(&mut rng, RAM_BITS),
        r_bit: r_bit.clone(),
        r_4: take_fields(&mut rng, CYCLE_BITS),
        r_5: take_fields(&mut rng, CYCLE_BITS),
        r_3: Some(take_fields(&mut rng, CYCLE_BITS)),
    };
    let mirror: Vec<_> = family
        .bases
        .iter()
        .map(|b| {
            MirrorCoefficients::split(b, &take_fields(&mut rng, MirrorCoefficients::draws(b)))
                .unwrap()
        })
        .collect();
    let ports = family.lowering.ports();
    let writes = family.lowering.writes();
    let parameters = FamilyDraws {
        tau: take_fields(&mut rng, family.records),
        eta: take_fields(&mut rng, ports),
        mu: writes.then(|| rng.next().unwrap()),
        mu_prime: writes.then(|| rng.next().unwrap()),
        mirror: mirror.clone(),
        group: Vec::new(),
    };
    let virtual_fold = rng.next().unwrap();

    let omegas: Vec<_> = (0..ports)
        .map(|_| {
            let t = OmegaTensor::scalar_window(0, take_fields(&mut rng, family.records)).unwrap();
            Omega::tensors(vec![t]).unwrap()
        })
        .collect();
    let mut lane_terms = Vec::new();
    for (p, omega) in omegas.iter().enumerate() {
        lane_terms.push(PortLaneWeight {
            source: SourceId::RamPre,
            port: p,
            lane: 0,
            coefficient: rng.next().unwrap(),
            omega,
        });
        lane_terms.push(PortLaneWeight {
            source: SourceId::RamPost,
            port: p,
            lane: (1usize << family.lane_bits()).saturating_sub(1).min(1),
            coefficient: rng.next().unwrap(),
            omega,
        });
    }
    let pushed = FactoredPortWeights::from_lanes(
        ports,
        family.lane_bits(),
        family.records,
        &r_bit,
        &lane_terms,
    )
    .unwrap();

    let reads = PortReads::compile(
        &family,
        &points,
        &vec![F128::zero(); family.lane_bits()],
        Some(&mirror),
    )
    .unwrap();
    let fields = RamPortFields {
        virtual_readers: 1,
        read_writers: usize::from(writes),
        value_writers: usize::from(writes),
    };
    let mut members = family_members(&family, &reads, &parameters, virtual_fold, fields).unwrap();

    let at = |pt: &[F128], idx| eq_index(pt, idx).unwrap();
    let bit = |w| lift(w, &points.r_bit).unwrap();
    let mut access = F128::zero();
    let [mut written, mut protected, mut residual] = [F128::zero(); 3];
    for (g, rec) in records.iter().enumerate() {
        let Some(flavour) = rec.flavour else {
            continue;
        };
        let r4 = at(&points.r_4, rec.cycle);
        let r5 = at(&points.r_5, rec.cycle);
        for (port, low) in family.lowering.flavours()[flavour].ports.iter().enumerate() {
            if low.words == 0 {
                continue;
            }
            for lane in 0..low.words {
                let row = (g << family.lane_bits()) + lane;
                let ram = at(&points.a_ram, rec.bases[port] + lane);
                access += virtual_fold * pushed.evaluate_row(port, PortView::In, row) * ram * r4;
            }
            if let Some((_, ws)) = rec
                .words
                .iter()
                .find(|(source, _)| *source == WordSource::Increment(port))
            {
                for (lane, &w) in ws.iter().enumerate() {
                    let row = (g << family.lane_bits()) + lane;
                    let d = bit(w);
                    let ram = at(&points.a_ram, rec.bases[port] + lane);
                    written += d * ram * r5;
                    protected += d * ram * r4;
                    residual += d * pushed.evaluate_row(port, PortView::Out, row);
                }
            }
        }
    }
    let bound = FamilyBound {
        link: None,
        access: Some(access),
        written: writes.then_some(written),
        protected: writes.then_some(protected),
        residual: writes.then_some(residual),
        ..FamilyBound::default()
    };
    let mut targets = member_targets(&family, &parameters, &bound).unwrap();

    let is_class = matches!(family.selector, Selector::Tiles(_));
    let link_record = take_fields(&mut rng, family.records);
    let terms: Vec<_> = family
        .lowering
        .active()
        .map(|(flag, port, _)| LinkTerm {
            port,
            coefficient: rng.next().unwrap(),
            selector: if is_class {
                LinkSelector::Live
            } else {
                LinkSelector::Flag(flag)
            },
        })
        .collect();
    let [mut link_target, mut link_weight] = [F128::zero(); 2];
    for (g, rec) in records.iter().enumerate() {
        let e = at(&link_record, g);
        if is_class && rec.flavour.is_some() {
            link_weight += e * at(points.r_3.as_ref().unwrap(), rec.cycle);
        }
        for term in &terms {
            if matches!(term.selector, LinkSelector::Flag(h) if Some(h) != rec.flavour)
                || rec.flavour.is_none()
            {
                continue;
            }
            let addr = family.ram.lowest_address() + 8 * rec.bases[term.port] as u64;
            link_target += e * term.coefficient * bit(addr);
        }
    }
    let late_link = LateLink {
        link: PortLink {
            record: link_record,
            terms,
        },
        target: link_target,
        weight: is_class.then_some(link_weight),
    };
    let built = family
        .link_members(&reads, &points, &late_link.family())
        .unwrap();
    for (member, claim) in built {
        members.push(member);
        targets.push(claim);
    }

    FamilyFixture {
        geometry: PortGeometry {
            id,
            family,
            rects: Vec::new(),
        },
        records,
        members,
        targets,
        parameters,
        points,
        pushed: Some(pushed),
    }
}

fn build_bigint_fixture(
    index: u8,
    chunks: usize,
    records_log: usize,
    live: u32,
    seed: u128,
) -> FamilyFixture {
    let flavour = BigintFlavour::from_index(index).unwrap();
    let call = PortCall::Bigint(flavour);
    let writer = flavour.ports().iter().position(|p| p.output).unwrap();
    let source = WordSource::Increment(writer);
    let cycle = PointerLayout::affine(CYCLE_BITS, 9).unwrap();
    let bases = vec![PointerLayout::affine(RAM_BITS, chunks).unwrap(); writer + 1];
    let segments = PortSegments::bigint(&cycle, &bases, writer, 2);
    let family = PortFamily::new(
        FamilyLowering::new(&[call]).unwrap(),
        records_log,
        Selector::Tiles(TileTable::one_class(index, live, records_log).unwrap()),
        cycle,
        bases,
        ram_layout(chunks, ORIGIN),
        segments,
    )
    .unwrap();
    let records: Vec<_> = (0..live as usize)
        .map(|g| {
            let mut b = vec![14 + 3 * g; writer + 1];
            if g + 1 == live as usize {
                b.fill((1 << RAM_BITS) - 4);
            }
            let ws: Vec<u64> = (0..4).map(|l| out_word(g, l)).collect();
            PortRecord {
                flavour: Some(0),
                cycle: 7 + 9 * g,
                bases: b,
                words: vec![(source, Lanes::from(ws.as_slice()))],
            }
        })
        .collect();
    build_virtual_fixture(RamPortPlan::family(call), family, records, seed)
}

fn fixture_group(fixture: &FamilyFixture) -> Group {
    let family = &fixture.geometry.family;
    let reads = PortReads::compile(
        family,
        &fixture.points,
        &vec![F128::zero(); family.lane_bits()],
        Some(&fixture.parameters.mirror),
    )
    .unwrap();
    let fields = family
        .endpoint(
            &reads,
            &fixture.points,
            &vec![F128::zero(); family.lane_bits()],
        )
        .unwrap()
        .len();
    let degrees = fixture
        .members
        .iter()
        .map(|m| m.check().degrees())
        .collect();
    Group {
        family: Family::Port {
            id: fixture.geometry.id,
        },
        degrees,
        sender: 0,
        fields,
    }
}

fn prepare_fixture_carriers(fixtures: &[FamilyFixture]) -> Vec<TestCarrier> {
    let mut carriers = Vec::new();
    for f in fixtures {
        let dummy = |_: usize, _: PortView, _: usize| F128::zero();
        let push_box: Box<dyn Fn(usize, PortView, usize) -> F128 + Sync + '_> = match &f.pushed {
            Some(w) => Box::new(move |p, v, r| w.evaluate_row(p, v, r)),
            None => Box::new(dummy),
        };
        let witness = PortWitness {
            family: &f.geometry.family,
            points: &f.points,
            records: &f.records,
            mirror: Some(&f.parameters.mirror),
            pushed: push_box.as_ref(),
        };
        let member_refs: Vec<_> = f.members.iter().collect();
        let tables = witness
            .family_symbolic(&member_refs, f.records.len())
            .unwrap();
        let mut send = Some(TestSend {
            family: f.geometry.family.clone(),
            points: f.points.clone(),
            mirror: f.parameters.mirror.clone(),
            opened: tables.opened,
            tables: tables.tables,
        });
        for ((member, port_member), &input) in f.members.iter().enumerate().zip(&f.targets) {
            carriers.push(TestCarrier {
                family: Arc::clone(&tables.family),
                member,
                relation: port_member.check().relation(),
                input,
                send: send.take(),
            });
        }
    }
    carriers
}

// keep: (e) generic 16-wide path stays capped at MAX_WIDTH=16 while compact port lowering rejects invalid sender specs, degree>=32, u32 offset overflow, and FactoredPortWeights mismatches
#[test]
fn stride32_rejections_and_factored_mismatch_preserve_generic_16_path() {
    assert_eq!(MAX_WIDTH, 16);
    assert!(matches!(
        lower::offset(usize::MAX),
        Err(HostedRecordError::Shape(_))
    ));
    let mul = build_bigint_fixture(0, 8, 2, 3, 0x6006);
    let grp = fixture_group(&mul);
    let relations = expected_port_relations(&mul.geometry, grp.degrees.len()).unwrap();
    let carriers = prepare_fixture_carriers(&[mul]);
    let sender = &carriers[0];

    let spec_enum = sender.device_spec().unwrap();
    assert!(matches!(
        RecordImage::lower(&spec_enum, sender.degrees()),
        Err(HostedRecordError::Unsupported | HostedRecordError::Degree { .. })
    ));

    let boxed: Vec<Box<dyn HostedProver>> = carriers
        .into_iter()
        .map(|c| Box::new(c) as Box<dyn HostedProver>)
        .collect();
    let good = CompactPortFamilyImage::lower(
        &boxed,
        &grp,
        &relations,
        &build_bigint_fixture(0, 8, 2, 3, 0x6006).geometry.family,
        3,
    )
    .unwrap();
    assert!(good.peak_slots <= COMPACT_MAX_SLOTS);
    assert_eq!(good.num_fields as usize, grp.fields);

    // Degree > PORT_MAX_DEGREE must be rejected.
    let mut bad_grp = grp.clone();
    bad_grp.degrees[0][0] = PORT_MAX_DEGREE + 1;
    assert!(CompactPortFamilyImage::lower(
        &boxed,
        &bad_grp,
        &relations,
        &build_bigint_fixture(0, 8, 2, 3, 0x6006).geometry.family,
        3,
    )
    .is_err());

    // Fail-closed geometry mismatch on FactoredPortWeights in PortWitness::family_with_factored.
    let bad_pushed = build_bigint_fixture(0, 8, 3, 3, 0x6007);
    let mul_ref = build_bigint_fixture(0, 8, 2, 3, 0x6008);
    let member_refs: Vec<_> = mul_ref.members.iter().collect();
    let witness = PortWitness {
        family: &mul_ref.geometry.family,
        points: &mul_ref.points,
        records: &mul_ref.records,
        mirror: Some(&mul_ref.parameters.mirror),
        pushed: &|_, _, _| F128::zero(),
    };
    assert!(witness
        .family_with_factored(&member_refs, bad_pushed.pushed.as_ref())
        .is_err());
}

// keep: (c) compact symbolic lowering stays O(1) in T and live with peak_slots<=24 at log_records=20 and fits PortProjectionCapacities
#[test]
fn factored_pushed_weights_stay_sublinear_at_log_records_20() {
    let mul = build_bigint_fixture(0, 8, 20, 3, 0x7777);
    let grp = fixture_group(&mul);
    let relations = expected_port_relations(&mul.geometry, grp.degrees.len()).unwrap();
    let caps = PortProjectionCapacities::for_family(&mul.geometry, &grp, 26).unwrap();
    let expected_family = mul.geometry.family.clone();
    let carriers: Vec<Box<dyn HostedProver>> = prepare_fixture_carriers(&[mul])
        .into_iter()
        .map(|c| Box::new(c) as Box<dyn HostedProver>)
        .collect();
    let lowered =
        CompactPortFamilyImage::lower(&carriers, &grp, &relations, &expected_family, 3).unwrap();
    assert!(lowered.peak_slots <= COMPACT_MAX_SLOTS);
    assert!(
        lowered.pub_tables.len() <= caps.pub_tables && lowered.pub_tables.len() < 32_768,
        "pub_tables blew up: {} (cap {})",
        lowered.pub_tables.len(),
        caps.pub_tables
    );
    assert!(
        lowered.fold_state.len() <= caps.fold_state && lowered.fold_state.len() < 65_536,
        "fold_state blew up: {} (cap {})",
        lowered.fold_state.len(),
        caps.fold_state
    );
    assert!(
        lowered.meta.len() <= caps.meta && lowered.meta.len() < 32_768,
        "meta blew up: {} (cap {})",
        lowered.meta.len(),
        caps.meta
    );
}

// keep: (c) NativesInputs::column_weights matches verifier BitsReduction::column_weights with straddle Address support
#[test]
fn reduce_natives_column_weights_includes_straddle_support() {
    let mut rng = rand_fields(0xabc1_def2);
    let layout = Layout::new(4, 6, 0x7fff_8000).unwrap();
    let log_t = 4usize;
    let r_3 = take_fields(&mut rng, log_t);
    let r_4 = take_fields(&mut rng, log_t);
    let r_5 = take_fields(&mut rng, log_t);
    let x = take_fields(&mut rng, SHORT_VARIABLES);
    let a_bytecode = take_fields(&mut rng, layout.log_K_bytecode());
    let a_ram = take_fields(&mut rng, layout.log_K_ram());
    let point = take_fields(&mut rng, log_t);

    let bits = BitsReduction::new(&layout, r_3.clone(), r_5.clone(), x.clone()).unwrap();
    let bytecode = BytecodeReadCycle::new(
        &layout,
        [F128::from_raw(2); 5],
        a_bytecode.clone(),
        r_3.clone(),
        r_4.clone(),
        r_5.clone(),
    )
    .unwrap();
    let ram = RamRaProduct::new(&layout, a_ram.clone(), r_4.clone(), r_5.clone()).unwrap();
    let mirror = ChunkMirror::new(&layout, &a_bytecode, &a_ram, &x, r_3.clone()).unwrap();

    let bits_challenges = BitsReductionChallenges {
        variant_bits: rng.next().unwrap(),
        pos_ra_0: rng.next().unwrap(),
        pos_ra_1: rng.next().unwrap(),
        should_branch: rng.next().unwrap(),
        inc: rng.next().unwrap(),
        inc_link: None,
        bridge: None,
        straddle: Some(BitsColumnClaim {
            support: vec![(0, F128::from_raw(0x111)), (5, F128::from_raw(0x222))],
            value: F128::from_raw(0x333),
        }),
    };
    let bits_claims = BitsReductionInputClaims::default();
    let ram_challenges = RamRaProductChallenges {
        read: F128::from_raw(1),
        val: F128::from_raw(1),
    };
    let mirror_challenges = ChunkMirrorChallenges {
        mu: vec![F128::from_raw(1); mirror.chunks().len()],
    };
    let inputs = NativesInputs {
        bits: &bits,
        bits_challenges: &bits_challenges,
        bits_claims: &bits_claims,
        bytecode: &bytecode,
        ram: &ram,
        ram_challenges: &ram_challenges,
        mirror: &mirror,
        mirror_challenges: &mirror_challenges,
    };

    let [w3, w5] = inputs.column_weights().unwrap();
    let expected = bits.column_weights(&point, &bits_challenges).unwrap();
    let eq3 = eq(&r_3, &point).unwrap();
    let eq5 = eq(&r_5, &point).unwrap();
    for (col, &want) in expected.iter().enumerate() {
        assert_eq!(eq3 * w3[col] + eq5 * w5[col], want, "column {col}");
    }
}

// keep: (e) PortProjectionPlan fails closed on wrong family_id, foreign ProofScope, and out-of-range sizing while accepting empty live=0 bindings
#[test]
fn port_projection_plan_binding_and_sizing_invariants() {
    let mul = build_bigint_fixture(0, 8, 20, 3, 0x9999);
    let grp = fixture_group(&mul);
    assert!(PortProjectionCapacities::for_family(&mul.geometry, &grp, 0).is_err());
    assert!(PortProjectionCapacities::for_family(&mul.geometry, &grp, 27).is_err());

    let mut shape = Shape::new(CYCLE_BITS as u32, 1, Vec::new());
    let plan =
        PortProjectionPlan::declare(&mut shape, &mul.geometry, &grp, MEMORY_BYTECODE, 0).unwrap();
    let scope_a = ProofScope::issue().unwrap();
    let scope_b = ProofScope::issue().unwrap();
    assert!(plan.check_bound_proof(scope_a).is_err());

    let wrong_family = PortSourceBinding::CompactScatter {
        slot: ValidatedCompactPortSlot {
            slot: 0,
            family_id: mul.geometry.id + 1,
            kind: CompactPortKind::KeccakSponge,
            record_bits: mul.geometry.family.records,
            capacity: plan.declared_capacities().capacity,
            live: 0,
            headers: None,
            words: None,
        },
        identity: CompactPortIdentity {
            proof: scope_a,
            generation: 1,
            log_t: CYCLE_BITS as u32,
            address_bits: RAM_BITS as u32,
            lowest_address: ORIGIN,
            families_count: 1,
        },
        prefix: None,
    };
    assert!(plan.bind_source(wrong_family).is_err());

    let empty_ok = PortSourceBinding::CompactScatter {
        slot: ValidatedCompactPortSlot {
            slot: 0,
            family_id: mul.geometry.id,
            kind: CompactPortKind::KeccakSponge,
            record_bits: mul.geometry.family.records,
            capacity: plan.declared_capacities().capacity,
            live: 0,
            headers: None,
            words: None,
        },
        identity: CompactPortIdentity {
            proof: scope_a,
            generation: 1,
            log_t: CYCLE_BITS as u32,
            address_bits: RAM_BITS as u32,
            lowest_address: ORIGIN,
            families_count: 1,
        },
        prefix: None,
    };
    plan.bind_source(empty_ok).unwrap();
    assert!(plan.check_bound_proof(scope_a).is_ok());
    assert!(plan.check_bound_proof(scope_b).is_err());
    plan.clear_source();
    assert!(plan.check_bound_proof(scope_a).is_err());
}

// keep: (c) production CompactPortDriver::enqueue matches CPU PortWitness::family across m in 0..=4 with non-power-of-two live, Pushed columns, and blocks > 1
#[cfg(feature = "test-utils")]
#[test]
fn compact_port_enqueue_host_mirror_matches_cpu_for_m_0_to_4_and_multi_block() {
    use binary_jolt_verifier::bitz::bridge::ports::{
        OffsetGather, PortGeometry as BridgePortGeometry, PortPrefix, PortProvider,
    };
    use binary_jolt_verifier::stages::memory::read::ports::RamPortFamily;
    use binary_jolt_verifier::stages::reduce::ports::PushedWeight;

    use super::compact::PortHeaderKind;
    use super::{HostMirrorSession, HostPortSource};
    use crate::device::schedule::ram::ports::Prefix;

    let cases: &[(usize, u32)] = &[(0, 1), (1, 1), (1, 2), (2, 3), (3, 5), (4, 11)];
    for &(m, live) in cases {
        let fixture = build_bigint_fixture(0, 8, m, live, 0x9100 + m as u128 * 97 + live as u128);
        let family = &fixture.geometry.family;
        let lane_bits = family.lane_bits();
        let ports = family.lowering.ports();
        let total_vars = lane_bits + m;

        // Build matching Prefix weights via PortPrefix + Prefix::for_single_family so both
        // CPU `PortWitness::family` and `port_weight_core` evaluate identical `Pushed` columns.
        let mut rng = rand_fields(0x55a0 + m as u128 * 31 + live as u128);
        let provider = PortProvider::Bigint(0);
        let bridge_geom = BridgePortGeometry {
            provider,
            ports,
            words: 4,
            lane_bits,
            records: m,
        };
        let mut pre = OffsetGather::new(SourceId::RamPre);
        let mut post = OffsetGather::new(SourceId::RamPost);
        let omegas: Vec<Omega> = (0..ports)
            .map(|_| {
                let t = OmegaTensor::scalar_window(0, take_fields(&mut rng, m)).unwrap();
                Omega::tensors(vec![t]).unwrap()
            })
            .collect();
        for (p, omega) in omegas.iter().enumerate() {
            pre.add_port_weight(provider, p * 4, rng.next().unwrap(), omega)
                .unwrap();
            post.add_port_weight(provider, p * 4 + 1, rng.next().unwrap(), omega)
                .unwrap();
        }
        let port_prefix = PortPrefix::new(
            [bridge_geom].into_iter(),
            [(&pre, rng.next().unwrap()), (&post, rng.next().unwrap())],
            &fixture.points.r_bit,
            &[F128::zero()],
        )
        .unwrap()
        .unwrap();
        let weights = port_prefix.weights(fixture.geometry.id).unwrap();
        let ram_family = RamPortFamily {
            id: fixture.geometry.id,
            writes: true,
            lowering: family.lowering.clone(),
        };
        let prefix_fields = Prefix::for_single_family(&ram_family, weights).unwrap();

        // Recompute member targets against these `PortPrefix` weights so claims match.
        let pushed_fn = |port: usize, view: PortView, row: usize| {
            let pt: Vec<F128> = (0..total_vars)
                .map(|b| F128::from_raw(((row >> b) & 1) as u128))
                .collect();
            weights.evaluate(port, view, &pt).unwrap()
        };
        let witness = PortWitness {
            family,
            points: &fixture.points,
            records: &fixture.records,
            mirror: Some(&fixture.parameters.mirror),
            pushed: &pushed_fn,
        };
        let member_refs: Vec<_> = fixture.members.iter().collect();
        let mut cpu = witness.family(&member_refs).unwrap();
        let sym = witness
            .family_symbolic(&member_refs, fixture.records.len())
            .unwrap();
        let grp = fixture_group(&fixture);
        let rels = expected_port_relations(&fixture.geometry, grp.degrees.len()).unwrap();
        let carriers: Vec<Box<dyn HostedProver>> = rels
            .iter()
            .copied()
            .enumerate()
            .map(|(i, relation)| {
                Box::new(TestCarrier {
                    family: Arc::clone(&sym.family),
                    member: i,
                    relation,
                    input: cpu.provers[i].input_claim(),
                    send: (i == 0).then(|| TestSend {
                        family: family.clone(),
                        points: fixture.points.clone(),
                        mirror: fixture.parameters.mirror.clone(),
                        opened: sym.opened.clone(),
                        tables: sym.tables.clone(),
                    }),
                }) as Box<dyn HostedProver>
            })
            .collect();

        let mut shape = Shape::new(CYCLE_BITS as u32, 1, Vec::new());
        let plan =
            PortProjectionPlan::declare(&mut shape, &fixture.geometry, &grp, MEMORY_BYTECODE, 0)
                .unwrap();
        let mut headers = Vec::with_capacity(4 * fixture.records.len());
        let mut deltas = Vec::with_capacity(4 * fixture.records.len());
        for rec in &fixture.records {
            headers.push(rec.cycle as u32);
            headers.push(rec.bases[0] as u32);
            headers.push(rec.bases[1] as u32);
            headers.push(rec.bases[2] as u32);
            deltas.extend_from_slice(&rec.words[0].1[..4]);
        }
        let source = HostPortSource {
            header_kind: PortHeaderKind::Call4,
            live: fixture.records.len(),
            capacity: plan.declared_capacities().capacity,
            flavour_base: 0,
            flavour_count: 1,
            word_stride: 4,
            word_offset: 0,
            word_count: 4,
            headers_u32: Some(headers),
            keys_u64: None,
            words_u64: Some(deltas),
            prefix: Some(prefix_fields),
        };
        let mut mirror = HostMirrorSession::from_host_source(&plan, &carriers, source).unwrap();
        let challenges: Vec<F128> = take_fields(&mut rng, total_vars);
        let dev = mirror.eval_all(&challenges).unwrap();
        assert_eq!(
            mirror.max_blocks_used(),
            (1u32 << (total_vars - 1)).div_ceil(2),
            "m={m}, live={live}"
        );

        let mut cpu_claims: Vec<F128> = cpu.provers.iter().map(|p| p.input_claim()).collect();
        for (r, &ch) in challenges.iter().enumerate() {
            for (mi, prover) in cpu.provers.iter_mut().enumerate() {
                let offset = total_vars - prover.num_rounds();
                let Some(local) = r.checked_sub(offset) else {
                    continue;
                };
                let prev = (local > 0).then(|| challenges[r - 1]);
                let poly = prover.prove_round(prev, local, cpu_claims[mi]).unwrap();
                let deg = grp.degrees[mi][local];
                let coeffs = poly.coefficients();
                let mut expected_wire = Vec::with_capacity(deg + 1);
                for j in 0..=deg {
                    let from = if j == 0 {
                        0
                    } else if j == deg {
                        1
                    } else {
                        j + 1
                    };
                    expected_wire.push(coeffs.get(from).copied().unwrap_or_default());
                }
                assert_eq!(
                    dev.rounds[mi][local], expected_wire,
                    "m={m}, live={live}, member={mi}, round={local}"
                );
                cpu_claims[mi] = poly.evaluate(ch);
            }
        }
        let last_ch = *challenges.last().unwrap();
        for prover in &mut cpu.provers {
            if prover.num_rounds() > 0 {
                prover.finish_rounds(last_ch).unwrap();
            }
        }
        let HostedDeviceSpec::Port(cpu_sender) = cpu.provers[0].device_spec().unwrap() else {
            unreachable!();
        };
        let (lane_ch, _) = challenges.split_at(lane_bits);
        let end_reads = PortReads::compile(
            family,
            &fixture.points,
            lane_ch,
            Some(&fixture.parameters.mirror),
        )
        .unwrap();
        let end_fields = family
            .endpoint(&end_reads, &fixture.points, lane_ch)
            .unwrap();
        assert_eq!(dev.outputs.len(), end_fields.len());
        for (i, field) in end_fields.iter().enumerate() {
            let (tbl, constant) = field
                .functionals
                .iter()
                .find_map(|(func, c)| Some((*cpu.opened.get(func)?, *c)))
                .unwrap();
            let opened = cpu_sender.kernel.table_endpoint(tbl).unwrap();
            assert_eq!(
                dev.outputs[i],
                opened + constant,
                "m={m}, live={live}, field={i}"
            );
        }
    }
}

fn assert_descriptor_port_capacities(
    descriptor: &FamilyDescriptor,
    seed: u128,
) -> (Vec<usize>, bool) {
    use binary_jolt_arith::straddle::Family as StraddleFamily;
    use binary_jolt_arith::FamilyKind;
    use binary_jolt_verifier::stages::reduce::ports::{LinkDraws, StraddlePoints};

    use super::lower::RankLayout;
    use crate::device::{fits, DEVICE_BYTES};

    let log_t = descriptor.log_T();
    let (ram_plan, links, port_families) = descriptor.staged_ports().unwrap();
    let ram_fields = ram_plan.fields(port_families.protected());
    let schedule = port_families.schedule();
    let mut member_degrees = schedule.members.iter();
    let mut shape = Shape::new(log_t as u32, 1, Vec::new());
    let mut rng = rand_fields(seed);
    let mut ids = Vec::with_capacity(port_families.families().len());
    let mut saw_aliased_witness_cols = false;

    for (slot, (geometry, &fields)) in port_families
        .families()
        .iter()
        .zip(&schedule.fields)
        .enumerate()
    {
        let family = &geometry.family;
        let id = geometry.id;
        let has_flag_link = links.flags.iter().any(|l| l.family == id);
        let has_class_link = links.classes.iter().any(|l| l.family == id);
        let count =
            family.members().len() + usize::from(has_flag_link) + 2 * usize::from(has_class_link);
        let degrees: Vec<Vec<usize>> = member_degrees
            .by_ref()
            .take(count)
            .map(|degrees| degrees.to_vec())
            .collect();
        assert_eq!(degrees.len(), count, "family {id}: schedule degree count");
        let grp = Group {
            family: Family::Port { id },
            degrees,
            sender: 0,
            fields,
        };
        let caps = PortProjectionCapacities::for_family(geometry, &grp, log_t).unwrap();
        let _plan =
            PortProjectionPlan::declare(&mut shape, geometry, &grp, MEMORY_BYTECODE, slot).unwrap();

        let cycle_bits = family.cycle.bits();
        let ram_bits = family.ram.log_K_ram();
        let straddle = family.lowering.straddle_family().map(|kind| {
            let draw = LinkDraws {
                alpha: [rng.next().unwrap(), rng.next().unwrap()],
                u: take_fields(&mut rng, family.records),
            };
            let links = [
                (kind == StraddleFamily::StraddleLoad).then(|| draw.clone()),
                (kind == StraddleFamily::StraddleStore).then_some(draw),
            ];
            let tiles = descriptor
                .records()
                .unwrap()
                .class_tiles(FamilyKind::from_code(kind.kind()).unwrap())
                .unwrap();
            let mut gather = Omega::default();
            for tile in tiles.tiles() {
                let tensor = OmegaTensor::word_window(
                    tile.global_start as usize,
                    take_fields(&mut rng, tile.log_size as usize),
                    &std::array::from_fn(|_| rng.next().unwrap()),
                )
                .unwrap();
                gather.add_scaled(rng.next().unwrap(), &Omega::tensors(vec![tensor]).unwrap());
            }
            let mut trace = [None, None];
            trace[kind as usize] = Some(gather);
            StraddlePoints {
                r_3: take_fields(&mut rng, cycle_bits),
                links,
                trace,
            }
        });
        let points = PortPoints {
            straddle,
            a_ram: take_fields(&mut rng, ram_bits),
            r_bit: take_fields(&mut rng, 6),
            r_4: take_fields(&mut rng, cycle_bits),
            r_5: take_fields(&mut rng, cycle_bits),
            r_3: (!links.classes.is_empty()).then(|| take_fields(&mut rng, cycle_bits)),
        };
        let mut mirror: Vec<_> = family
            .bases
            .iter()
            .map(|b| {
                MirrorCoefficients::split(b, &take_fields(&mut rng, MirrorCoefficients::draws(b)))
                    .unwrap()
            })
            .collect();
        if family.lowering.straddle_family().is_some() {
            mirror.push(
                MirrorCoefficients::split(
                    &family.cycle,
                    &take_fields(&mut rng, MirrorCoefficients::draws(&family.cycle)),
                )
                .unwrap(),
            );
        }
        let parameters = family.parameters(ram_fields);
        let draws = FamilyDraws {
            mu: parameters.protected.then(|| rng.next().unwrap()),
            mu_prime: parameters.residual.then(|| rng.next().unwrap()),
            tau: take_fields(&mut rng, parameters.tau),
            eta: take_fields(&mut rng, parameters.bounds),
            mirror,
            group: Vec::new(),
        };
        let reads = PortReads::compile(
            family,
            &points,
            &vec![F128::zero(); family.lane_bits()],
            Some(&draws.mirror),
        )
        .unwrap();
        let mut members =
            family_members(family, &reads, &draws, rng.next().unwrap(), ram_fields).unwrap();
        if has_flag_link || has_class_link {
            let terms: Vec<_> = if has_class_link {
                (0..family.lowering.ports())
                    .map(|port| LinkTerm {
                        port,
                        coefficient: rng.next().unwrap(),
                        selector: LinkSelector::Live,
                    })
                    .collect()
            } else {
                family
                    .lowering
                    .active()
                    .map(|(flag, port, _)| LinkTerm {
                        port,
                        coefficient: rng.next().unwrap(),
                        selector: LinkSelector::Flag(flag),
                    })
                    .collect()
            };
            let late_link = LateLink {
                link: PortLink {
                    record: take_fields(&mut rng, family.records),
                    terms,
                },
                target: F128::zero(),
                weight: has_class_link.then_some(F128::zero()),
            };
            for (member, _) in family
                .link_members(&reads, &points, &late_link.family())
                .unwrap()
            {
                members.push(member);
            }
        }
        assert_eq!(
            members.len(),
            grp.degrees.len(),
            "family {id}: member count"
        );
        let live = match &family.selector {
            Selector::Tiles(tiles) => tiles.live() as usize,
            Selector::Flags => 1.min(caps.capacity),
        };
        let witness = PortWitness {
            family,
            points: &points,
            records: &[],
            mirror: Some(&draws.mirror),
            pushed: &|_, _, _| F128::zero(),
        };
        let member_refs: Vec<_> = members.iter().collect();
        let sym = witness.family_symbolic(&member_refs, live).unwrap();
        let relations = expected_port_relations(geometry, grp.degrees.len()).unwrap();
        let mut send = Some(TestSend {
            family: family.clone(),
            points: points.clone(),
            mirror: draws.mirror.clone(),
            opened: sym.opened,
            tables: sym.tables,
        });
        let carriers: Vec<Box<dyn HostedProver>> = members
            .iter()
            .enumerate()
            .map(|(mi, member)| {
                Box::new(TestCarrier {
                    family: Arc::clone(&sym.family),
                    member: mi,
                    relation: member.check().relation(),
                    input: F128::zero(),
                    send: send.take(),
                }) as Box<dyn HostedProver>
            })
            .collect();
        let lower = |n| CompactPortFamilyImage::lower(&carriers, &grp, &relations, family, n);
        let image = lower(live).unwrap();
        #[cfg(feature = "test-utils")]
        {
            use super::compact::tests::folded_program;
            for (i, member) in image.members.iter().enumerate() {
                let code = member.schedule;
                let spec = sym.family.member_spec(i).unwrap();
                let checked = folded_program(spec.tables, spec.nodes, spec.terms, false);
                assert_eq!(code.num_ops, checked.num_ops);
                assert_eq!(code.product_count, checked.product_count);
            }
        }
        let rank = RankLayout::for_family(family, caps.capacity);
        if family.lowering.straddle_family().is_some() {
            assert!(matches!(lower(live ^ 1), Err(HostedRecordError::Shape(_))));
            assert!(sym.family.opened().len() + rank.columns <= caps.witness_cols);
            assert!(live <= caps.capacity);
            assert_eq!(
                (rank.columns, image.num_pushed_cols, caps.pushed_cols),
                (2, 1, 1)
            );
            let (a, b) = caps.check_image(family.records, &image).unwrap();
            for short in [
                PortProjectionCapacities {
                    meta: image.meta.len() - 1,
                    ..caps
                },
                PortProjectionCapacities {
                    pub_tables: image.pub_tables.len() - 1,
                    ..caps
                },
                PortProjectionCapacities {
                    fold_state: image.fold_state.len() - 1,
                    ..caps
                },
                PortProjectionCapacities {
                    bank_a: a.fields - 1,
                    ..caps
                },
                PortProjectionCapacities {
                    bank_b: b.fields - 1,
                    ..caps
                },
                PortProjectionCapacities {
                    pushed_cols: 0,
                    ..caps
                },
            ] {
                assert!(short.check_image(family.records, &image).is_err());
            }
        }
        assert!(
            image.peak_slots <= COMPACT_HOT_SLOTS,
            "family {id}: peak_slots={} > {COMPACT_HOT_SLOTS}",
            image.peak_slots
        );
        for (member_img, &rel) in image.members.iter().zip(&relations) {
            if rel == RecordRelation::PortWrite {
                assert!(
                    member_img.schedule.num_ops <= 80
                        && member_img.schedule.peak_slots <= COMPACT_HOT_SLOTS,
                    "family {id}: PortWrite ops={} slots={}",
                    member_img.schedule.num_ops,
                    member_img.schedule.peak_slots
                );
            }
        }
        let (ba, bb) = caps.check_image(family.records, &image).unwrap();
        assert!(
            image.num_witness_cols as usize <= caps.witness_cols,
            "family {id}: witness_cols={} > cap={}",
            image.num_witness_cols,
            caps.witness_cols
        );
        assert!(
            image.num_pushed_cols as usize <= caps.pushed_cols,
            "family {id}: pushed_cols={} > cap={}",
            image.num_pushed_cols,
            caps.pushed_cols
        );
        assert!(
            image.pub_tables.len() <= caps.pub_tables,
            "family {id}: pub_tables={} > cap={}",
            image.pub_tables.len(),
            caps.pub_tables
        );
        assert!(
            image.fold_state.len() <= caps.fold_state,
            "family {id}: fold_state={} > cap={}",
            image.fold_state.len(),
            caps.fold_state
        );
        assert!(
            image.meta.len() <= caps.meta,
            "family {id}: meta={} > cap={}",
            image.meta.len(),
            caps.meta
        );
        assert!(
            ba.fields <= caps.bank_a && bb.fields <= caps.bank_b,
            "family {id}: banks ({}, {}) exceed caps ({}, {})",
            ba.fields,
            bb.fields,
            caps.bank_a,
            caps.bank_b
        );
        if image.num_witness_cols as usize > grp.fields + rank.columns {
            saw_aliased_witness_cols = true;
        }
        ids.push(id);
    }
    assert!(member_degrees.next().is_none());
    let plan = fits(&shape).unwrap();
    assert!(plan.bytes() <= DEVICE_BYTES);
    (ids, saw_aliased_witness_cols)
}

// keep: (c) real T26 Keccak 512/513, 26-flavour StraddleLoad, 11-flavour StraddleStore, recursion node, and aliased-origin descriptors lower within PortProjectionCapacities
#[test]
fn real_keccak_straddle_and_node_t26_descriptors_fit_declared_capacities() {
    use binary_jolt_arith::keccak::KeccakPartition;
    use binary_jolt_arith::straddle::Family as StraddleFamily;
    use binary_jolt_arith::FamilyKind;
    use binary_jolt_verifier::admission::descriptor::rows;
    use binary_jolt_verifier::key::FamilyEntry;

    let node_cfg = rows::node().unwrap().fields().configuration;
    let entries = FamilyEntry::of(node_cfg);
    let exponents: Vec<u8> = FamilyEntry::exponent_slots(&entries)
        .map(|(entry, slot)| match FamilyKind::from_code(entry.kind) {
            Some(FamilyKind::Keccak) if slot == 0 => 13,
            Some(FamilyKind::Keccak) if slot == 1 => 18,
            Some(FamilyKind::StraddleLoad) => 22,
            Some(FamilyKind::StraddleStore) => 22,
            _ => 0,
        })
        .collect();
    let expected = vec![
        RamPortPlan::keccak_family(KeccakPartition::Short),
        RamPortPlan::keccak_family(KeccakPartition::Sponge),
        StraddleFamily::StraddleLoad.ram_port_id(),
        StraddleFamily::StraddleStore.ram_port_id(),
    ];

    // Standard T26 recursion-node layout with Keccak 512 + 513 + 26-flavour Load + 11-flavour Store.
    let layout = Layout::new_with_configuration(19, RAM_BITS, ORIGIN, node_cfg).unwrap();
    let desc = FamilyDescriptor::new(&layout, CYCLE_BITS, &entries, &exponents).unwrap();
    let (ids, _) = assert_descriptor_port_capacities(&desc, 0x3100);
    assert_eq!(ids, expected);

    // Aliased-carry lowest_address (`0x7fff_8000` -> consecutive `radix - 1` address chunks)
    // exercises `num_witness_cols > group.fields` and verifies the unmerged functional sizing law.
    let aliased_layout =
        Layout::new_with_configuration(19, RAM_BITS, 0x7fff_8000, node_cfg).unwrap();
    let aliased_desc =
        FamilyDescriptor::new(&aliased_layout, CYCLE_BITS, &entries, &exponents).unwrap();
    let (aliased_ids, saw_alias) = assert_descriptor_port_capacities(&aliased_desc, 0x3150);
    assert_eq!(aliased_ids, expected);
    assert!(
        saw_alias,
        "expected lowest_address 0x7fff_8000 to exercise witness_cols > group.fields"
    );
}

// keep: (c) real T26 Ethereum census cuts and a 10-class Bigint cut lower every occupied port family within PortProjectionCapacities
#[test]
fn real_t26_ethereum_cuts_and_ten_class_bigint_fit_declared_capacities() {
    use binary_jolt_arith::keccak::KeccakPartition;
    use binary_jolt_arith::straddle::Family as StraddleFamily;
    use binary_jolt_verifier::admission::descriptor::rows;
    use binary_jolt_verifier::admission::{Admission, DescriptorPolicy};
    use binary_jolt_verifier::bitz::bigint::BigintHeader;
    use binary_jolt_verifier::continuation::Role;
    use binary_jolt_verifier::key::ProgramKey;
    use binary_jolt_verifier::preprocessing::VerifierPreprocessing;
    use binary_jolt_verifier::whir::WhirBits;
    use binary_jolt_verifier::HashSuite;

    use crate::device::mixed::declaration::{Cut, MixedPlan};

    let row = rows::scoped_eth_block_for(CONFIG, HashSuite::Sha3_256).unwrap();
    let admission = Admission::admit(DescriptorPolicy::release(), &row.encode()).unwrap();
    let key_bytes = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../binary-jolt-verifier/src/statement/bigint/shapes/block-key.bin"
    ));
    let key =
        ProgramKey::<WhirBits>::from_bytes_descriptor(&(), row.digest(), key_bytes, &admission)
            .unwrap();
    let pp = VerifierPreprocessing::committed(key, (), &admission);

    // Block 26437503 cut 2 from `device/budget/mixed/fixtures/census.jsonl` (worst-case straddles + sponge + bigint).
    let cut2 = Cut {
        role: Role::Middle,
        interval: 67_108_864..134_217_728,
        records: BigintHeader {
            counts: [405_945, 167, 1_328, 166, 0, 0, 0, 0, 0, 0],
            integer_counts: [75_305, 0, 0, 13_216, 0, 36, 0, 2, 0, 0, 0, 0, 0],
        },
        loads: 1_158_746,
        stores: 1_067_730,
        short: 0,
        carryless: 0,
        gf: 0,
        sponge: 69_020,
        xor: 27_386,
    };
    let plan2 = MixedPlan::declare(&pp, &cut2).unwrap();
    let (ids2, _) = assert_descriptor_port_capacities(&plan2.joint.families, 0x3200);
    for id in [
        RamPortPlan::keccak_family(KeccakPartition::Sponge),
        StraddleFamily::StraddleLoad.ram_port_id(),
        StraddleFamily::StraddleStore.ram_port_id(),
    ] {
        assert!(ids2.contains(&id), "cut 2 missing family {id}: {ids2:?}");
    }
    for c in 0u8..4 {
        let id = RamPortPlan::family(PortCall::Bigint(BigintFlavour::from_index(c).unwrap()));
        assert!(
            ids2.contains(&id),
            "cut 2 missing bigint class {c}: {ids2:?}"
        );
    }

    // All 10 Bigint classes + Keccak Sponge + StraddleLoad + StraddleStore in one T26 cut.
    let ten_class_cut = Cut {
        role: Role::First,
        interval: 0..(1 << CYCLE_BITS),
        records: BigintHeader {
            counts: [4_096, 512, 2_048, 256, 1_024, 128, 512, 64, 256, 32],
            integer_counts: [1_024, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        },
        loads: 4_096,
        stores: 2_048,
        short: 0,
        carryless: 0,
        gf: 0,
        sponge: 1_024,
        xor: 256,
    };
    let plan10 = MixedPlan::declare(&pp, &ten_class_cut).unwrap();
    let (ids10, _) = assert_descriptor_port_capacities(&plan10.joint.families, 0x3300);
    assert_eq!(
        ids10.len(),
        13,
        "expected 10 bigint + sponge + 2 straddle: {ids10:?}"
    );
    for c in 0u8..10 {
        let id = RamPortPlan::family(PortCall::Bigint(BigintFlavour::from_index(c).unwrap()));
        assert!(
            ids10.contains(&id),
            "10-class cut missing bigint class {c}: {ids10:?}"
        );
    }
}
