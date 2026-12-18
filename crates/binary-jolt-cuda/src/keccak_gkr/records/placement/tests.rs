#![expect(
    clippy::unwrap_used,
    reason = "the projection oracle owns all buffers and constructs valid shapes"
)]

use super::super::tests::{alias_fixture, upload};
use super::{Declaration, KeccakPartition, KeccakPortShape, Plan, Rect};
use crate::device::schedule::ram::ports::history::KeccakPartitionExt;
use crate::keccak_gkr::{Driver, HostDriver, LANES};
use binary_jolt_arith::Layout;
use binary_jolt_isa::PortCall;
use binary_jolt_verifier::stages::link::keccak::PartitionGeometry;
use binary_jolt_verifier::stages::link::keccak_port::{link::LinkGeometry, KeccakSegment};
use binary_jolt_verifier::stages::reduce::ports::FamilyLowering;

pub(crate) struct Fixture {
    pub(crate) ports: [Option<(KeccakPortShape, LinkGeometry)>; 2],
}

pub(crate) fn routes(plan: &Plan, log_t: usize) -> Vec<PartitionGeometry> {
    Fixture::geometry(plan, log_t)
        .0
        .ports
        .into_iter()
        .flatten()
        .map(|(shape, geometry)| geometry.routing(&shape).unwrap())
        .collect()
}

impl Fixture {
    fn geometry(plan: &Plan, log_t: usize) -> (Self, u64) {
        let mut rows = 1u64 << plan.bits[0].max(plan.bits[1]);
        let ports = KeccakPartition::ALL.map(|kind| {
            let bits = plan.bits[kind.index()];
            if bits == 0 {
                return None;
            }
            let shape =
                KeccakPortShape::with_records(kind, bits as usize, log_t, &plan.layout).unwrap();
            let lowering = FamilyLowering::new(&kind.flavours().map(PortCall::Keccak)).unwrap();
            let family = shape.port_family(lowering, plan.layout.clone()).unwrap();
            let placed = shape
                .port_geometry(family, &rectangles(&shape, &mut rows))
                .unwrap();
            let geometry = shape.link_geometry(&placed).unwrap();
            Some((shape, geometry))
        });
        (Self { ports }, rows)
    }

    pub(in crate::keccak_gkr) fn new(
        plan: &mut Plan,
        driver: &mut dyn Driver,
        log_t: usize,
    ) -> Self {
        let (fixture, rows) = Self::geometry(plan, log_t);
        let table = upload(driver, &vec![0xa5; rows as usize * 32]);
        let ports = fixture
            .ports
            .iter()
            .flatten()
            .map(|(s, g)| (s, g.port().rects.as_slice()));
        plan.placement = Some(Declaration::lower(ports, plan.bits, table, rows).unwrap());
        fixture
    }
}

fn rectangles(shape: &KeccakPortShape, next: &mut u64) -> Vec<Rect> {
    let mut rects = Vec::new();
    for segment in shape.segments() {
        for exponent in shape.segment_exponents(segment) {
            let rect = if segment == KeccakSegment::Flags {
                Rect {
                    row: 0,
                    column: 14 + shape.partition().index() * 2,
                    log_rows: exponent - 1,
                    log_columns: 1,
                }
            } else {
                let h = 1u64 << (exponent - 8);
                let row = next.next_multiple_of(h);
                *next = row + h;
                Rect {
                    row,
                    column: 0,
                    log_columns: 8,
                    log_rows: exponent - 8,
                }
            };
            rects.push(rect);
        }
    }
    rects
}

// keep: (e) Reject reordered bases, a truncated table and flags sharing the same bits.
#[test]
fn placement_requires_admitted_rectangles() {
    let layout = Layout::new(8, 20, 0x8000_0000).unwrap();
    let mut next = 1024;
    let shapes = KeccakPartition::ALL
        .map(|part| KeccakPortShape::with_records(part, 9 + part.index(), 26, &layout).unwrap());
    let rects = shapes.each_ref().map(|s| rectangles(s, &mut next));
    let lower = |spans: &[Vec<Rect>; 2], rows| {
        Declaration::lower(
            shapes.iter().zip(spans.iter().map(Vec::as_slice)),
            [9, 10],
            4096,
            rows,
        )
    };
    let admitted = lower(&rects, next).unwrap();
    let mut swapped = rects[0].clone();
    let base = |port| shapes[0].first_segment(KeccakSegment::Base(port)).unwrap();
    swapped.swap(base(0), base(1));
    assert!(!admitted.matches(0, &swapped));
    assert!(lower(&rects, next - 1).is_err());
    let mut collision = rects;
    let flag = shapes[1].first_segment(KeccakSegment::Flags).unwrap();
    collision[1][flag].column = 14;
    assert!(lower(&collision, next).is_err());
}

// keep: (b) A captured capacity may use no history or an adjacent one-row prefix.
#[test]
fn placement_rejects_aliases_at_bind() {
    use super::super::{Header, History};
    let mut driver = HostDriver::default();
    let (mut plan, allocation, mut history, headers) = alias_fixture(&mut driver);
    let table = 1u64 << 56;
    history.counts = [0; 2];
    let mut empty = history.clone();
    empty.source = Default::default();
    let bind = |plan: &Plan, h: &History| plan.bind(&allocation, h.clone(), headers, None).is_ok();
    let s12 = allocation.addresses().0[1];
    for alias in [
        headers + size_of::<Header>() as u64,
        s12 + size_of::<[u64; LANES]>() as u64,
    ] {
        plan.placement.as_mut().unwrap().table = alias;
        assert!(!bind(&plan, &empty));
    }
    plan.placement.as_mut().unwrap().table = table;
    assert!(bind(&plan, &empty));
    for part in KeccakPartition::ALL {
        let p = part.index();
        let stride = (part.stride() * size_of::<u64>()) as u64;
        let mut h = empty.clone();
        h.counts[p] = 1;
        assert!(!bind(&plan, &h));
        h.source[p] = history.source[p];
        h.source[p].history = table - stride;
        assert!(bind(&plan, &h));
        h.source[p].history += 8;
        assert!(!bind(&plan, &h));
    }
}
