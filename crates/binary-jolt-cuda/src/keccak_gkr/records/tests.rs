#![expect(
    clippy::unwrap_used,
    reason = "exact fixture geometry and successful CPU oracle"
)]
use super::Receipt;
use super::{
    budget::{tests::EVENTS, RecordOffsets},
    links::{Hosted, Member},
    placement::Fixture as PlacementFixture,
    Routed,
};
use super::{
    AllocationSet, Chain, Header, History, HistoryIdentity, Identity, KeccakGkrBackend, Layout,
    Plan, Records, ShardPlan, Source, Writer,
};
use crate::device::schedule::ram::ports::{
    history::KeccakPartitionExt, indexed::source::REPLAY_COMPLETE,
};
use crate::device::{fits, Shape as Arena};
use crate::keccak_gkr::{
    early::{Context, Fixture as EarlyFixture},
    field_bytes, Driver, HostDriver, KeccakGkrError,
};
use binary_jolt_arith::records::KeccakRecord;
use std::mem::offset_of;
mod admitted;
mod verify;
use crate::keccak_gkr::resident::tests::{native, sponge};
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_isa::{PortCall, PortCycle, PortWords};
use binary_jolt_keccak::OutputClaim;
use binary_jolt_kernels::memory::ports::{RamPortEvents, RamPortWord};
use binary_jolt_prover::continuation::port_word_events;
use binary_jolt_prover::stages::link::keccak::port_link::{prove_link_shards, PortPartition};
use binary_jolt_transcript::{schedule::EndState, LaneKeccak};
use binary_jolt_verifier::stages::{
    link::keccak_port::{KeccakPortRecord, KeccakPortShape},
    memory::read::RamPortPlan,
};
use binary_jolt_verifier::{statement::FamilyDescriptor, HashSuite};
use jolt_transcript::ProverState;

#[cfg(feature = "cuda")]
mod device;
#[cfg(feature = "cuda")]
pub(crate) mod large;

const BASE: u64 = 0x8000_0000;
const FIXTURE_LOG_T: usize = 12;
// SAFETY: the host codec takes and returns only fixed-width integers.
unsafe extern "C" {
    safe fn bjk_ranked_call(cycle: u32, flavour: u32) -> u32;
}
const ID: Identity = Identity {
    statement: [0x47; 32],
    proof: 3,
    cut: 7,
    generation: 2,
    program: 11,
    suite: 5,
    descriptor: 1,
    placement: 4,
    layout_generation: 19,
    history_token: 20,
};

pub(in crate::keccak_gkr) fn duplex(cpu: &ProverState<LaneKeccak>) -> Vec<u8> {
    sponge(&EndState::capture(cpu).unwrap())
}

pub(in crate::keccak_gkr) fn upload(driver: &mut dyn Driver, data: &[u8]) -> u64 {
    if data.is_empty() {
        return 0;
    }
    let ptr = driver.alloc(data.len()).unwrap();
    driver.upload(ptr, data).unwrap();
    ptr
}
pub(in crate::keccak_gkr) fn read(driver: &mut dyn Driver, ptr: u64, len: usize) -> Vec<u8> {
    let mut data = vec![0; len];
    if len != 0 {
        driver.download(ptr, &mut data).unwrap();
    }
    data
}

#[derive(Default)]
struct Calls {
    ranked: Vec<[u32; 4]>,
    payload: Vec<u64>,
    input: Vec<[u64; 25]>,
    events: Vec<(usize, RamPortWord)>,
    records: Vec<KeccakPortRecord>,
    headers: Vec<Header>,
}

impl Calls {
    fn new(p: usize, n: usize) -> Self {
        let mut result = Self::default();
        let part = KeccakPartition::ALL[p];
        let mut ram: [u64; 96] = std::array::from_fn(|k| (k as u64 + 1) * 0x1020_3040_5060);
        let layout = Layout::new(8, 20, BASE).unwrap();
        let shape = KeccakPortShape::new(part, n.max(1), FIXTURE_LOG_T, &layout)
            .unwrap()
            .unwrap();
        for i in 0..n {
            let f = i % 2;
            let call = part.flavours()[f];
            let ports = PortCall::Keccak(call);
            let cycle = 2 * i + p;
            let bases = if p == 0 {
                [0, 2, if i < 2 { 12 } else { 3 }]
            } else {
                [32, 35, 0]
            };
            let input =
                KeccakRecord::input(call, |port, lane| Ok::<_, ()>(ram[bases[port] + lane]))
                    .unwrap();
            let (_, out) = KeccakRecord::permutation(input);
            if p == 0 && i == 0 {
                ram[12] = out[0];
            }
            let event = PortCycle {
                cycle,
                call: ports,
                ports: ports
                    .ports()
                    .enumerate()
                    .map(|(port, abi)| {
                        let pre = &ram[bases[port]..bases[port] + abi.words];
                        PortWords {
                            first_address: BASE + 8 * bases[port] as u64,
                            pre_words: pre.to_vec(),
                            xor_deltas: abi
                                .access
                                .writes()
                                .then(|| pre.iter().zip(out).map(|(&a, b)| a ^ b).collect()),
                        }
                    })
                    .collect(),
            };
            result.push(&event, &shape, &layout);
            let (writer, abi) = part.writer().unwrap();
            ram[bases[writer]..bases[writer] + abi.words].copy_from_slice(&out[..abi.words]);
        }
        result
    }

    fn push(&mut self, event: &PortCycle, shape: &KeccakPortShape, layout: &Layout) {
        let PortCall::Keccak(call) = event.call else {
            unreachable!()
        };
        let part = shape.partition();
        let record = KeccakRecord::from_cycle(event).unwrap();
        let placed = KeccakPortRecord::place(&record, shape, layout).unwrap();
        let cycle = placed.cycle as u32;
        let [a, b, c] = placed.bases.map(|b| b as u32);
        self.ranked
            .push([bjk_ranked_call(cycle, call as u32), a, b, c]);
        self.headers.push(Header {
            cycle_flags: cycle | (1 << (30 + u32::from(placed.flags[1]))),
            bases: [a, b, c],
        });
        let start = self.payload.len();
        for (i, port) in event.ports.iter().enumerate() {
            self.payload.extend_from_slice(&port.pre_words);
            let words = port_word_events(
                RamPortPlan::family(event.call),
                self.records.len(),
                i,
                placed.bases[i],
                port,
            );
            self.events.extend(words.map(|w| (event.cycle, w)));
        }
        self.payload.resize(start + part.old_words(), 0);
        self.payload
            .extend_from_slice(&placed.increment[..part.delta_words()]);
        self.input.push(
            KeccakRecord::input_from_ports(call, &event.ports)[..25]
                .try_into()
                .unwrap(),
        );
        self.records.push(placed);
    }
    fn upload(&self, d: &mut dyn Driver) -> Source {
        if self.ranked.is_empty() {
            assert_eq!(self.payload, [] as [u64; 0]);
            return Source::default();
        }
        let raw = self
            .ranked
            .iter()
            .flatten()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>();
        Source {
            ranked: upload(d, &raw),
            history: upload(d, &words(&self.payload)),
        }
    }
}

fn ranked_counts(live: impl IntoIterator<Item = u32>) -> Vec<u8> {
    std::iter::once(0)
        .chain(live)
        .flat_map(u32::to_le_bytes)
        .collect()
}

fn completion(id: Identity) -> [u64; 4] {
    [id.generation, 0, REPLAY_COMPLETE, id.history_token]
}

fn words(values: &[u64]) -> Vec<u8> {
    values.iter().copied().flat_map(u64::to_le_bytes).collect()
}

struct Fixture {
    plan: Plan,
    placement: PlacementFixture,
    offsets: RecordOffsets,
    allocation: AllocationSet,
    history: History,
    headers: u64,
    calls: [Calls; 2],
    inputs: [u64; 3],
    start: ProverState<LaneKeccak>,
    n: usize,
}

impl Fixture {
    fn new(driver: &mut dyn Driver, slots: [u8; 2], calls: [Calls; 2]) -> Self {
        Self::with_inputs(
            driver,
            slots,
            calls,
            ID,
            (Layout::new(8, 20, BASE).unwrap(), FIXTURE_LOG_T),
            None,
            |_| None,
        )
    }
    fn with_inputs(
        driver: &mut dyn Driver,
        slots: [u8; 2],
        calls: [Calls; 2],
        id: Identity,
        (layout, log_t): (Layout, usize),
        admitted: Option<(HistoryIdentity, &FamilyDescriptor, PlacementFixture)>,
        bind: impl FnOnce(&Plan) -> Option<History>,
    ) -> Self {
        let counts = calls.each_ref().map(|c| c.input.len());
        let shards = ShardPlan::new(slots, counts).unwrap();
        let n = shards.exponent().unwrap() as usize;
        let mut plan = KeccakGkrBackend::records(id, &layout, shards, 0, false)
            .unwrap()
            .unwrap();
        let placement = if let Some((replay, families, placement)) = admitted {
            let table = upload(driver, &vec![0; 32 << families.placement().log_rows()]);
            plan = plan
                .with_history(replay)
                .unwrap()
                .with_placement(families, table)
                .unwrap();
            placement
        } else {
            PlacementFixture::new(&mut plan, driver, log_t)
        };
        let live = counts.map(|x| x as u32);
        let history = bind(&plan).unwrap_or_else(|| {
            History::fixture(
                id,
                calls.each_ref().map(|c| c.upload(driver)),
                live,
                layout.lowest_address(),
                log_t as u32,
                layout.log_K_ram() as u32,
                (
                    upload(driver, &ranked_counts(live)),
                    upload(driver, &id.invocation(live, 1).bytes()),
                    upload(driver, &words(&completion(id))),
                ),
            )
        });
        let mut arena = Arena::new(log_t as u32, 1, vec![]);
        let widths = placement
            .ports
            .each_ref()
            .map(|port| port.as_ref().map_or(0, |(s, _)| s.link_outputs().len()));
        let tables = plan
            .native()
            .declare_records(&mut arena, EVENTS, widths)
            .unwrap();
        let offsets = tables.placement(&fits(&arena).unwrap()).unwrap();
        let base = (driver.alloc(offsets.packed_end() as usize + 255).unwrap() + 255) & !0xff;
        let regions = offsets.regions(base).unwrap();
        let headers = base + offsets.headers();
        let inputs = [208, n * 16, 400].map(|len| driver.alloc(len).unwrap());
        let start = native();
        driver.upload(inputs[0], &duplex(&start)).unwrap();
        driver
            .upload(regions[4], plan.native().constants())
            .unwrap();
        driver.synchronize().unwrap();
        // SAFETY: every fixture owns one allocation set until the graph is drained.
        let allocation = unsafe {
            AllocationSet::claim_records(
                id.generation,
                id.layout_generation,
                base,
                &offsets,
                inputs,
            )
        }
        .unwrap();
        Self {
            plan,
            placement,
            offsets,
            allocation,
            history,
            headers,
            calls,
            inputs,
            start,
            n,
        }
    }

    fn chain(&self) -> Chain<'_> {
        self.plan
            .bind(&self.allocation, self.history.clone(), self.headers, None)
            .unwrap()
    }
    fn writer(&self, stream: u64) -> Writer {
        Writer {
            identity: self.plan.identity,
            stream,
            duplex: self.inputs[0],
            vector: 21,
            nonce: 12,
        }
    }
    fn rounds(&self) -> usize {
        if self.plan.expected_history.is_some() {
            self.plan.bits.into_iter().max().unwrap() as usize
        } else {
            self.n + 2
        }
    }
    fn parts(&self) -> Vec<PortPartition<'_>> {
        self.placement
            .ports
            .iter()
            .flatten()
            .map(|(shape, geometry)| PortPartition {
                shape,
                geometry,
                records: &self.calls[shape.partition().index()].records,
            })
            .collect()
    }
    fn early(&self, d: &mut dyn Driver, stream: Option<u64>) -> (EarlyFixture, [u64; 2]) {
        let tape = if self.plan.expected_history.is_some() {
            verify::tape(d, self)
        } else {
            0
        };
        let driver = EarlyFixture::with_tape(d, stream, self.rounds(), tape);
        let inputs = KeccakPartition::ALL.map(|part| {
            let p = part.index();
            if self.plan.bits[p] == 0 {
                return 0;
            }
            driver.input(
                d,
                &self.calls[p].headers,
                part,
                self.history.trace_bits as usize,
                self.plan.bits[p] as usize,
                self.history.lowest,
            )
        });
        (driver, inputs)
    }
    fn hosted<'a>(
        &'a self,
        routed: &'a Routed<'a>,
        context: Context,
        inputs: [u64; 2],
    ) -> Result<Hosted<'a>, KeccakGkrError> {
        let rounds = self.rounds() as u32;
        let members = std::array::from_fn(|p| {
            self.placement.ports[p]
                .as_ref()
                .map(|(shape, geometry)| Member {
                    shape,
                    geometry,
                    offset: rounds - self.plan.bits[p],
                    input: inputs[p],
                })
        });
        self.plan
            .hosted(routed, &self.offsets, members, rounds, context)
    }
    fn check_rows(&self, d: &mut dyn Driver, records: &Records) {
        let header: Vec<_> = self
            .calls
            .iter()
            .flat_map(|c| &c.headers)
            .flat_map(|h| [h.cycle_flags, h.bases[0], h.bases[1], h.bases[2]])
            .flat_map(u32::to_le_bytes)
            .collect();
        let mid: Vec<_> = self
            .calls
            .iter()
            .flat_map(|c| &c.records)
            .flat_map(|r| words(&r.s12[..25]))
            .collect();
        assert_eq!(read(d, self.headers, header.len()), header);
        assert_eq!(read(d, records.checkpoints(), mid.len()), mid);
    }

    fn check(
        &self,
        d: &mut dyn Driver,
        routed: &Routed<'_>,
        wire: &[u8],
        [mut cpu, verification, route]: [ProverState<LaneKeccak>; 3],
        (driver, inputs): (&EarlyFixture, [u64; 2]),
    ) {
        let r = routed.records().unwrap();
        self.check_rows(d, r);
        let parts = self.parts();
        let (table, len) = self.plan.placement.as_ref().unwrap().range();
        let synthetic = self.plan.expected_history.is_none();
        let mut expected = vec![if synthetic { 0xa5 } else { 0 }; len];
        for p in &parts {
            if synthetic {
                for rect in &p.geometry.port().rects {
                    for y in rect.row..rect.row + (1 << rect.log_rows) {
                        let start = y as usize * 32 + rect.column / 8;
                        if rect.log_columns == 8 {
                            expected[start..start + 32].fill(0);
                        } else {
                            expected[start] &= !(0b11 << (rect.column % 8));
                        }
                    }
                }
            }
            for i in 0..1usize << p.shape.record_bits() {
                let row = p.records.get(i).unwrap_or(p.shape.dead());
                p.shape
                    .visit_cells(i as u64, row, |(segment, bit)| {
                        let (column, y) = p.geometry.port().rects[segment].cell(bit);
                        expected[y as usize * 32 + column / 8] |= 1 << (column % 8);
                        Ok(())
                    })
                    .unwrap();
            }
        }
        let packed = read(d, table, len);
        assert_eq!(packed.iter().zip(expected).position(|(&a, b)| a != b), None);
        let mut words: Vec<_> = self
            .calls
            .iter()
            .flat_map(|c| c.events.iter().copied())
            .collect();
        words.sort_by_key(|w| w.0);
        let events = RamPortEvents::new(1 << r.trace_bits, 1 << r.ram_bits, words).unwrap();
        let low = r.bits[0].max(r.bits[1]) as usize;
        let mut vectors = verify::native_vectors(r);
        let (expected, mut claims) =
            prove_link_shards(&parts, &events, (&mut cpu, &mut vectors)).unwrap();
        let _ = vectors.finish().unwrap();
        let _ = claims.register_ram(&mut cpu).unwrap();
        let (actual, registered) = verify::verify_route(d, routed, route, wire, Some(&parts));
        assert_eq!(duplex(&cpu), registered);
        assert_eq!(actual.output_lanes, expected.output_lanes);
        assert_eq!(actual.output_flags, expected.output_flags);
        assert!(actual.split.values().eq(expected.split.values()));
        assert_eq!(
            &wire[..16 * expected.reduction.messages.len()],
            field_bytes(&expected.reduction.messages)
        );
        assert_eq!(actual.reduction.messages, expected.reduction.messages);
        assert_eq!(actual.reduction.nonces, expected.reduction.nonces);
        let joint = verify::native(routed, Some(&parts), &expected, verification);
        let point = joint.instance();
        let mut padded = vec![[0; 25]; 1 << self.n];
        for (corner, part) in parts.iter().enumerate() {
            let rows = &self.calls[part.shape.partition().index()].input;
            padded[corner << low..][..rows.len()].copy_from_slice(rows);
        }
        let claim = OutputClaim::of_inputs(joint.native_shape(), &padded, point.to_vec()).unwrap();
        assert_eq!(read(d, self.inputs[1], 16 * self.n), field_bytes(point));
        assert_eq!(read(d, self.inputs[2], 400), field_bytes(&claim.lanes));
        if driver.tape != 0 {
            let hosted = self.hosted(routed, driver.context(0), inputs).unwrap();
            verify::early(d, &hosted, &parts, inputs, driver.tape, &mut cpu);
        }
        assert_eq!(read(d, self.inputs[0], 208), duplex(&cpu));
    }
}

pub(super) fn alias_fixture(d: &mut dyn Driver) -> (Plan, AllocationSet, History, u64) {
    let f = Fixture::new(d, [10, 10], [Calls::new(0, 2), Calls::new(1, 2)]);
    (f.plan, f.allocation, f.history, f.headers)
}

const EMPTY_CORNERS: [[usize; 2]; 2] = [[0, 2], [2, 0]];

pub(in crate::keccak_gkr) fn wire_case(counts: [Option<usize>; 2]) -> ([u8; 2], [usize; 2]) {
    use binary_jolt_verifier::stages::link::binary::descriptor::KeccakRecordShape;
    (
        counts.map(|n| {
            n.map_or(0, |c| {
                1 + (c.saturating_sub(1).bit_width() as u8)
                    .max(KeccakRecordShape::MIN_RECORDS as u8)
            })
        }),
        counts.map(Option::unwrap_or_default),
    )
}

// keep: (d) The real record, native and split kernels share a duplex and restore A exactly.
#[test]
fn ordered_record_proof() {
    use crate::keccak_gkr::split::tests::CASES;
    for (slots, counts) in CASES
        .into_iter()
        .map(wire_case)
        .chain(EMPTY_CORNERS.map(|counts| ([10, 10], counts)))
        .chain([([10, 0], [3, 0]), ([0, 10], [0, 0])])
    {
        let d = &mut HostDriver::default();
        let f = Fixture::new(d, slots, std::array::from_fn(|p| Calls::new(p, counts[p])));
        run_host(d, &f, std::array::from_fn(|_| native()));
    }
}

// keep: (d) Real release fixture headers determine the mode, suite, history and initial duplex.
#[test]
fn admitted_record_proof() {
    for case in admitted::cases() {
        let d = &mut HostDriver::default();
        let (mut f, starts) = case.build(d);
        let key = f.chain().key();
        let identity = f.plan.expected_history.unwrap();
        let [mut program, mut descriptor, mut suite] = [identity; 3];
        program.program[31] ^= 1;
        descriptor.descriptor[31] ^= 1;
        suite.suite = HashSuite::ALL
            .into_iter()
            .find(|&s| s != identity.suite)
            .unwrap();
        for changed in [program, descriptor, suite] {
            f.plan.expected_history = Some(changed);
            assert!(key.check(&f.chain()).is_err());
        }
        f.plan.expected_history = Some(identity);
        run_host(d, &f, starts);
    }
}

fn run_host(d: &mut dyn Driver, f: &Fixture, starts: [ProverState<LaneKeccak>; 3]) {
    use super::Operation;
    let mut chain = f.chain();
    let invocation = chain.invocation().unwrap();
    let (driver, inputs) = f.early(d, None);
    // SAFETY: synchronous reference operations use the fixture-owned allocations.
    unsafe {
        let records = chain.project_host().unwrap();
        f.check_rows(d, &records);
        assert!(chain.place(1).is_err());
        chain.place(0).unwrap();
        chain.native_host().unwrap();
        let pending = chain.split(f.writer(0)).unwrap();
        let b = chain.native.binding;
        let stamp = chain.split.receipt + offset_of!(Receipt, stamp) as u64;
        let original = read(d, stamp, 8);
        d.upload(stamp, &u64::MAX.to_le_bytes()).unwrap();
        let reject = |d: &mut dyn Driver, chain: &Chain<'_>, op| {
            chain.split.dispatch(&b, 0, op).unwrap();
            assert_ne!(read(d, chain.status(), 4), [0; 4]);
            d.zero(chain.status(), 4).unwrap();
        };
        reject(d, &chain, Operation::Register);
        d.upload(stamp, &original).unwrap();
        reject(d, &chain, Operation::Split);
        let routed = chain.register(pending).unwrap();
        assert!(chain.register(pending).is_err());
        reject(d, &chain, Operation::Register);
        assert_eq!(read(d, chain.status(), 4), [0; 4]);
        let wire_at = b.control + f.plan.native.outputs()[2].start;
        let wire = read(d, wire_at, f.plan.native.proof_bytes());
        let hosted = f.hosted(&routed, driver.context(0), inputs).unwrap();
        let progress = routed.progress().unwrap();
        let writer = routed.writer().unwrap();
        let source = f.history.invocation;
        let expected = f
            .plan
            .expected(invocation, source, writer.vector, writer.nonce);
        assert!(expected
            .check((0, &read(d, progress, Plan::completion_bytes())))
            .is_err());
        let token = hosted.enqueue().unwrap();
        let mut other = driver.context(0);
        other.r_bit = d.alloc(6 * 16).unwrap();
        let substitute = f.hosted(&routed, other, inputs).unwrap();
        assert_ne!(token.into_hosted().batch, substitute.batch);
        assert_eq!(read(d, chain.status(), 4), [0; 4]);
        f.check(d, &routed, &wire, starts, (&driver, inputs));
        driver.check(d, f.parts().len(), f.rounds());
        let mut bytes = read(d, progress, Plan::completion_bytes());
        let _ = expected.check((0, &bytes)).unwrap();
        for i in (0..bytes.len()).step_by(4) {
            bytes[i] ^= 1;
            assert!(expected.check((0, &bytes)).is_err());
            bytes[i] ^= 1;
        }
        let _recorded = hosted.enqueue().unwrap();
        let status = u32::from_le_bytes(read(d, chain.status(), 4).try_into().unwrap());
        assert_ne!(status, 0);
        assert_eq!(read(d, progress, bytes.len()), bytes);
        assert!(matches!(
            expected.check((status, &bytes)),
            Err(KeccakGkrError::Driver { .. })
        ));
        f.allocation
            .failed_replay(&f.plan.native, || assert!(routed.targets().is_err()));
        assert!(routed.targets().is_err() && hosted.enqueue().is_err());
        assert!(f.hosted(&routed, driver.context(0), inputs).is_err());
    }
}

// keep: (e) Missing, duplicate, stale and malformed calls cannot silently become zero lanes.
#[test]
fn reject_foreign_or_broken_history() {
    let sponge = KeccakPartition::Sponge;
    let xor = sponge.offsets(sponge.flavours()[1], 1, 0).unwrap().0;
    for defect in 0..16 {
        let mut calls = [Calls::new(0, 3), Calls::new(1, 2)];
        let k = &mut calls[0].ranked[1];
        match defect {
            0 => k[0] ^= 0x8000_0000,
            1 => k[0] &= !0xffff,
            2 => k[0] = bjk_ranked_call(4, KeccakPartition::Short.flavours()[0] as u32),
            3 => calls[1].ranked[0][2] = 1,
            4 => calls[1].payload[xor] = 1,
            5 => k[1] = (1 << 20) - 1,
            6 => k[3] = 1 << 20,
            7 => calls[0].payload[KeccakPartition::Short.old_words()] ^= 0b1,
            8 => calls[1].payload[sponge.stride() + xor] ^= 0b1,
            _ => (),
        }
        let d = &mut HostDriver::default();
        let f = Fixture::new(d, [10, 10], calls);
        if defect == 9 {
            d.upload(f.history.fault, &42u32.to_le_bytes()).unwrap();
        } else if defect >= 14 {
            let mut counts = f.history.counts;
            counts[defect - 14] -= 1;
            d.upload(f.history.fault, &ranked_counts(counts)).unwrap();
        } else if defect >= 10 {
            let mut stale = completion(ID);
            stale[defect - 10] ^= 1;
            d.upload(f.history.completion, &words(&stale)).unwrap();
        }
        let mut stale = f.history.clone();
        stale.identity.layout_generation += 1;
        assert!(f.plan.bind(&f.allocation, stale, f.headers, None).is_err());
        let mut chain = f.chain();
        // SAFETY: the fixture corrupts key and value contents only, never allocation bounds.
        let _records = unsafe { chain.project_host() }.unwrap();
        assert_ne!(read(d, chain.status(), 4), [0; 4], "defect {defect}");
    }
}

// keep: (e) Reject X until its final device draw publishes the bridge stamp.
#[test]
fn handoff_order() {
    admitted::bridge_placement();
    let layout = Layout::new(8, 20, BASE).unwrap();
    let absent = ShardPlan::new([0; 2], [0; 2]).unwrap();
    assert!(KeccakGkrBackend::records(ID, &layout, absent, 0, false)
        .unwrap()
        .is_none());
    let shards = ShardPlan::new([10, 0], [1, 0]).unwrap();
    assert!(matches!(
        KeccakGkrBackend::records(ID, &layout, shards, 0x800, true),
        Err(KeccakGkrError::BridgeUnavailable)
    ));
}

// keep: (b) Launch failures retain the CUDA cause across the hosted boundary.
#[test]
fn hosted_error_cause() {
    use crate::keccak_gkr::early::Error;
    assert!(matches!(
        KeccakGkrError::from(Error::Launch(719)),
        KeccakGkrError::Driver { status: 719, .. }
    ));
    for cause in [Error::Shape, Error::Storage, Error::Schedule] {
        assert!(matches!(
            KeccakGkrError::from(cause),
            KeccakGkrError::Early(_)
        ));
    }
}

// keep: (e) Equal joint walk geometry does not imply equal Keccak splits or history.
#[test]
fn replay_binds_record_extensions_and_sources() {
    let d = &mut HostDriver::default();
    let f = Fixture::new(d, [11, 10], [Calls::new(0, 513), Calls::new(1, 1)]);
    let key = f.chain().key();
    key.check(&f.chain()).unwrap();
    let mut other = f.history.clone();
    other.source[0] = f.calls[0].upload(d);
    let changed = f.plan.bind(&f.allocation, other, f.headers, None).unwrap();
    assert!(key.check(&changed).is_err());

    let [mut program, mut suite, mut placement, mut descriptor, mut proof] = [ID; 5];
    program.program = 80;
    suite.suite = 80;
    placement.placement = 80;
    descriptor.descriptor = 80;
    proof.proof += 1;
    for id in [ID, program, suite, placement, descriptor, proof] {
        let slots = if id == ID { [11, 11] } else { [11, 10] };
        let shards = ShardPlan::new(slots, [513, 1]).unwrap();
        let mut plan = KeccakGkrBackend::records(id, &f.plan.layout, shards, 0, false)
            .unwrap()
            .unwrap();
        plan.placement = f.plan.placement.clone();
        let mut history = f.history.clone();
        history.identity = id;
        let changed = plan.bind(&f.allocation, history, f.headers, None).unwrap();
        assert_eq!(key.check(&changed).is_ok(), id.proof != ID.proof);
    }
}

// keep: (b) A retry at identical writer coordinates invalidates pending tokens.
#[test]
fn retry_rejects_stale_handoff() {
    let d = &mut HostDriver::default();
    let f = Fixture::new(d, [10, 0], [Calls::new(0, 1), Calls::default()]);
    let start = f.writer(0);
    // SAFETY: both attempts use the same owned synchronous buffers in sequence.
    unsafe {
        let mut attempt = || {
            let mut chain = f.chain();
            d.upload(start.duplex, &duplex(&f.start)).unwrap();
            d.upload(f.history.invocation, &chain.invocation().unwrap().bytes())
                .unwrap();
            let _records = chain.project_host().unwrap();
            chain.place(0).unwrap();
            chain.native_host().unwrap();
            let pending = chain.split(start).unwrap();
            (chain, pending)
        };
        let (mut first, old) = attempt();
        let (mut second, current) = attempt();
        assert!(first.register(old).is_err());
        assert!(second.register(old).is_err());
        let route = second.register(current).unwrap();
        assert_eq!(read(d, second.status(), 4), [0; 4]);
        let mut next = f.chain();
        d.upload(f.history.invocation, &next.invocation().unwrap().bytes())
            .unwrap();
        let _records = next.project_host().unwrap();
        assert!(route.targets().is_err());
    }
}

// keep: (b) T may only borrow output slots from the current, unpoisoned lease.
#[test]
fn tick_result_is_generation_scoped() {
    use super::{Phase, Stage};
    let d = &mut HostDriver::default();
    let f = Fixture::new(d, [10, 0], [Calls::new(0, 1), Calls::default()]);
    let shards = ShardPlan::new([10, 0], [1, 0]).unwrap();
    let plan = KeccakGkrBackend::records(ID, &f.plan.layout, shards, 0x800, false)
        .unwrap()
        .unwrap();
    let mut chain = plan
        .bind(
            &f.allocation,
            f.history.clone(),
            f.headers,
            Some(d.alloc(16).unwrap()),
        )
        .unwrap();
    chain.stage = Stage::Native;
    chain.native.stream = Some(1);
    chain.native.phase = Phase::Rounds(11);
    assert!(chain.tick_result().is_some());
    let _ = f.allocation.begin_recording().unwrap();
    assert!(chain.tick_result().is_none());
    f.allocation.failed_replay(&plan.native, || {
        chain.revision = f.allocation.revision();
        assert!(chain.tick_result().is_none());
    });
    assert!(chain.tick_result().is_none());
}
