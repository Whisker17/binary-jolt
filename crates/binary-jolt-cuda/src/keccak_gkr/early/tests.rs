#![expect(
    clippy::unwrap_used,
    reason = "fixed verifier shapes and fixture allocations"
)]

use super::{Batch, Context, Endpoint, Error, Plan, LINK_MEMBER_COUNT, WORKSPACE_BYTES};
#[cfg(not(feature = "cuda"))]
use super::{Input, Z2HeaderBatch, Z2HeaderPart};
#[cfg(not(feature = "cuda"))]
use crate::device::{Device, DeviceTable, Shape};
use crate::keccak_gkr::records::{
    tests::{read, upload},
    Header,
};
use crate::keccak_gkr::{bytes_field, field_bytes, Driver, HostDriver};
use binary_jolt_arith::{family::segments::Site, keccak::KeccakPartition, Layout};
use binary_jolt_isa::PortCall;
use binary_jolt_verifier::points::{eq_index, equality_table, WordLift};
use binary_jolt_verifier::stages::hosted::HostedEndpoint;
use binary_jolt_verifier::stages::link::keccak_port::link::{
    LinkCheck, LinkColumn, LinkGeometry, LinkOutput,
};
#[cfg(not(feature = "cuda"))]
use binary_jolt_verifier::stages::link::keccak_port::KeccakPortRecord;
use binary_jolt_verifier::stages::link::keccak_port::KeccakPortShape;
use binary_jolt_verifier::stages::reduce::ports::FamilyLowering;
use binary_jolt_verifier::stages::router::cycles::ports::FlagLinkDraw;
#[cfg(not(feature = "cuda"))]
use jolt_field::One;
use jolt_field::{Zero, F128};
#[cfg(not(feature = "cuda"))]
use jolt_poly::UnivariatePoly;

// SAFETY: both installers populate the same 40-byte callback table in
// storage owned by the caller. The script retains space for both traces.
unsafe extern "C" {
    fn bjk_early_driver_host(driver: u64, fixture: u64);
    #[cfg(feature = "cuda")]
    fn bjk_early_driver_cuda(stream: u64, driver: u64, fixture: u64) -> i32;
}

const TRACE: usize = 24 * 45;
const COUNTERS: usize = 16 * (47 + 2 * TRACE);

pub(crate) struct Fixture {
    pub(in crate::keccak_gkr) tape: u64,
    driver: u64,
    script: u64,
    cycle: u64,
    bit: u64,
    points: Vec<F128>,
}

impl Fixture {
    pub(in crate::keccak_gkr) fn with_tape(
        driver: &mut dyn Driver,
        stream: Option<u64>,
        rounds: usize,
        tape: u64,
    ) -> Self {
        assert!(rounds <= 32);
        let mut trace = field_bytes(&(100..147).map(scalar).collect::<Vec<_>>());
        trace.resize(COUNTERS + 16, 0);
        trace.extend(tape.to_le_bytes());
        let points = (0..68).map(scalar).collect::<Vec<_>>();
        let f = Self {
            tape,
            driver: upload(driver, &[0; 40]),
            script: upload(driver, &trace),
            cycle: upload(driver, &field_bytes(&points[..30])),
            bit: upload(driver, &field_bytes(&points[54..60])),
            points,
        };
        match stream {
            None => {
                // SAFETY: host allocations stay live until every callback returns.
                unsafe { bjk_early_driver_host(f.driver, f.script) };
            }
            #[cfg(feature = "cuda")]
            Some(s) => {
                // SAFETY: the fixture owns both device allocations through the stream drain.
                let code = unsafe { bjk_early_driver_cuda(s, f.driver, f.script) };
                assert_eq!(code, 0);
            }
            #[cfg(not(feature = "cuda"))]
            Some(_) => unreachable!(),
        }
        f
    }

    pub(crate) fn context(&self, receipt: u64) -> Context {
        Context {
            driver: self.driver,
            r_bit: self.bit,
            r_3: self.cycle,
            receipt,
            invocation: 0,
        }
    }

    pub(in crate::keccak_gkr) fn input(
        &self,
        driver: &mut dyn Driver,
        headers: &[Header],
        part: KeccakPartition,
        log_t: usize,
        records: usize,
        lowest: u64,
    ) -> u64 {
        let (raw, _) = Self::columns(&self.points, headers, part, log_t, records, lowest);
        upload(driver, &raw)
    }

    fn columns(
        points: &[F128],
        headers: &[Header],
        part: KeccakPartition,
        log_t: usize,
        records: usize,
        lowest: u64,
    ) -> (Vec<u8>, [F128; 5]) {
        let mut input = points.to_vec();
        let lift = WordLift::new(&input[54..60]).unwrap();
        let mut sums = [F128::default(); 5];
        for (index, h) in headers.iter().enumerate() {
            let cycle = (h.cycle_flags & 0x3fff_ffff) as usize;
            let second = (h.cycle_flags >> 31) as usize;
            let e = eq_index(&input[30..30 + records], index).unwrap();
            let weight = eq_index(&input[..log_t], cycle).unwrap();
            sums[second] += e * weight;
            sums[2] += weight;
            sums[3] += e * input[63];
            let ports = PortCall::Keccak(part.flavours()[second]).ports().count();
            for (j, &base) in h.bases[..ports].iter().enumerate() {
                sums[4] += e * input[60 + j] * lift.evaluate(lowest + 8 * u64::from(base));
            }
        }
        let [a, b, count, table, address] = sums;
        input[64..].copy_from_slice(&[a, b, count, table + address]);
        let mut raw = field_bytes(&input);
        raw.extend_from_slice(&(headers.len() as u64).to_le_bytes());
        (raw, sums)
    }

    pub(in crate::keccak_gkr) fn check(
        &self,
        driver: &mut dyn Driver,
        parts: usize,
        rounds: usize,
    ) {
        let addr = self.script + COUNTERS as u64;
        let counts = read(driver, addr, 16);
        let expected = [parts as u32, 1, rounds as u32, 1];
        assert_eq!(counts, expected.map(u32::to_le_bytes).as_flattened());
        driver.zero(addr, 16).unwrap();
    }
}

fn run(driver: &mut dyn Driver, stream: Option<u64>, batch: &Batch) -> u32 {
    match stream {
        None => {
            // SAFETY: the host driver retains all checked regions through this call.
            unsafe { batch.host() };
        }
        #[cfg(feature = "cuda")]
        Some(s) => {
            // SAFETY: the device driver owns the live binding and callbacks through drain.
            unsafe { batch.enqueue(s) }.unwrap();
        }
        #[cfg(not(feature = "cuda"))]
        Some(_) => unreachable!(),
    }
    let mut result = [0; 4];
    driver.download(batch.status, &mut result).unwrap();
    u32::from_le_bytes(result)
}

fn scalar(j: usize) -> F128 {
    F128::from_raw((j as u128 + 1) * 0x1234_0000_abc0_0000_ffff)
}

fn bind(a: F128, b: F128, x: F128) -> F128 {
    a + x * (a + b)
}

fn geometry_of(shape: &KeccakPortShape, layout: &Layout) -> LinkGeometry {
    let kind = shape.partition();
    let log_t = shape.cycle_layout().bits();
    let lower = FamilyLowering::new(&kind.flavours().map(PortCall::Keccak)).unwrap();
    let family = shape.port_family(lower, layout.clone()).unwrap();
    let placed = Site::new(layout, log_t)
        .unwrap()
        .place(&shape.exponents())
        .unwrap();
    shape
        .link_geometry(&shape.port_geometry(family, placed.rects()).unwrap())
        .unwrap()
}

// Build dense CPU reference rows for verifier `LinkMember` parity across all cooperative rounds.
fn check_dense(
    shape: &KeccakPortShape,
    geometry: &LinkGeometry,
    header: &[Header],
    input: &[F128],
    fields: &[F128],
    point: &[F128],
    mut inspect: impl FnMut(usize, usize, &[(F128, F128)]),
) -> Vec<LinkCheck> {
    let n = shape.record_bits();
    let log_t = shape.cycle_layout().bits();
    assert_eq!(&fields[21..21 + n], point);
    let draw = shape
        .parse_link_draws(fields[1..=shape.link_draws().unwrap()].to_vec())
        .unwrap();
    let degrees = shape.link_degrees().unwrap();
    let link = FlagLinkDraw {
        ports: input[60..63].to_vec(),
        keep: scalar(700),
        lane: input[63],
        code: scalar(701),
        r_link: input[30..30 + n].to_vec(),
    };
    let wire = shape.link_outputs();
    let reads = shape.link_reads(&draw, &input[..log_t]).unwrap();
    let checks = shape.link_members(&draw, &link, &input[..log_t]).unwrap();
    let mut rows = Vec::new();
    let zero = F128::default();
    let one = F128::from_raw(1);
    for (i, e) in equality_table(&link.r_link)
        .unwrap()
        .into_iter()
        .enumerate()
    {
        let cycle = header
            .get(i)
            .map_or(0, |h| h.cycle_flags as usize & 0x3fff_ffff);
        let aux = shape.cycle_layout().encode(cycle).unwrap();
        let mut row: Vec<_> = reads
            .iter()
            .map(|read| read.as_ref().map_or(zero, |r| r.evaluate(&aux).unwrap()))
            .collect();
        if let Some(h) = header.get(i) {
            row[(h.cycle_flags >> 31) as usize] = one;
        }
        row.push(e);
        rows.push(row);
    }
    for (k, &x) in point.iter().enumerate() {
        for (m, member) in checks.iter().enumerate() {
            let columns: Vec<_> = member
                .columns()
                .iter()
                .map(|col| match col {
                    LinkColumn::Equality => wire.len(),
                    LinkColumn::Output(o) => wire.iter().position(|v| v == o).unwrap(),
                })
                .collect();
            let mut samples = Vec::new();
            for t in 0..=degrees[m][k] {
                let mut sum = zero;
                let mut values = vec![zero; columns.len()];
                for pair in rows.as_chunks::<2>().0 {
                    for (dest, &j) in values.iter_mut().zip(&columns) {
                        *dest = bind(pair[0][j], pair[1][j], F128::from_raw(t as u128));
                    }
                    sum += member.check().evaluate(&values).unwrap();
                }
                samples.push((F128::from_raw(t as u128), sum));
            }
            inspect(k, m, &samples);
        }
        rows = rows
            .as_chunks::<2>()
            .0
            .iter()
            .map(|[a, b]| a.iter().zip(b).map(|(&lo, &hi)| bind(lo, hi, x)).collect())
            .collect();
    }
    assert_eq!(&fields[45..45 + wire.len()], &rows[0][..wire.len()]);
    let endpoints = vec![
        HostedEndpoint {
            point: fields[21..21 + n].to_vec(),
            coefficient: one,
            scale: one,
            residual: None
        };
        5
    ];
    let claims = shape
        .finish_link(
            geometry,
            &input[..log_t],
            &draw,
            &endpoints,
            &fields[45..45 + wire.len()],
        )
        .unwrap();
    assert_eq!(claims.len(), wire.len());
    for (i, read) in reads.iter().enumerate() {
        assert_eq!(claims[i].value, fields[67 + i]);
        let constant = read.as_ref().map_or(zero, |r| r.constant());
        assert_eq!(fields[67 + i], rows[0][i] + constant);
    }
    for (c, col) in shape
        .cycle_layout()
        .chunks()
        .iter()
        .flat_map(|d| d.columns.clone())
        .enumerate()
    {
        let mut expected = [zero; 3];
        for (output, read) in wire.iter().zip(&reads) {
            let slot = match output {
                LinkOutput::Flag(_) => continue,
                LinkOutput::Cycle(_) => 0,
                LinkOutput::Mirror(_) => 1,
                LinkOutput::Padding(_) => 2,
            };
            expected[slot] += read.as_ref().unwrap().weights()[col];
        }
        assert_eq!(&fields[89 + 3 * c..92 + 3 * c], &expected);
    }
    checks
        .into_iter()
        .zip(&fields[16..21])
        .map(|(member, &claim)| {
            LinkCheck::new(member, claim, &rows[0][..wire.len()], &wire).unwrap()
        })
        .collect()
}

fn parity(
    driver: &mut dyn Driver,
    stream: Option<u64>,
    kind: KeccakPartition,
    live: usize,
    log_t: usize,
) {
    let layout = Layout::new(8, 20, 0x8000_0000).unwrap();
    let shape = if live == 1 {
        KeccakPortShape::with_records(kind, 0, log_t, &layout).unwrap()
    } else {
        KeccakPortShape::new(kind, live.max(1), log_t, &layout)
            .unwrap()
            .unwrap()
    };
    let n = shape.record_bits();
    let geometry = geometry_of(&shape, &layout);
    let plan = Plan::new(&shape, &geometry, live, 2).unwrap();
    let f = Fixture::with_tape(driver, stream, n + 2, 0);
    let input = &f.points;
    let fixture: Vec<_> = (100..147).map(scalar).collect();
    let draw = shape
        .parse_link_draws(fixture[..shape.link_draws().unwrap()].to_vec())
        .unwrap();
    let zero = F128::zero();
    let header: Vec<_> = (0..live)
        .map(|i| Header {
            cycle_flags: (1u32 << (30 + (i & 1))) | ((i * 126_721 + 59) % (1 << log_t)) as u32,
            bases: [i + 9, i + 1, i + 19].map(|j| j as u32),
        })
        .collect();
    let (mut raw, [a, b, count, table, address]) =
        Fixture::columns(input, &header, kind, log_t, n, layout.lowest_address());
    let bytes: Vec<_> = header
        .iter()
        .flat_map(|h| {
            let [a, b, c] = h.bases;
            [h.cycle_flags, a, b, c]
        })
        .flat_map(u32::to_le_bytes)
        .collect();
    let part = plan.bind(
        upload(driver, &bytes),
        upload(driver, &raw),
        upload(driver, &vec![0; size_of::<Endpoint>()]),
        plan.bank_bytes()
            .unwrap()
            .map(|n| upload(driver, &vec![0xcd; n])),
        upload(driver, &vec![0xa5; WORKSPACE_BYTES]),
    );
    let status = upload(driver, &[0; 4]);
    let context = f.context(0);
    let batch = Batch::new(&[part], n as u32 + 2, status, context).unwrap();
    for rounds in [n, n + 3] {
        assert_eq!(
            Batch::new(&[part], rounds as u32, status, context).unwrap_err(),
            Error::Schedule
        );
    }
    let alias = Context {
        driver: part.input,
        ..context
    };
    assert_eq!(
        Batch::new(&[part], n as u32 + 2, status, alias).unwrap_err(),
        Error::Storage
    );
    assert_eq!(run(driver, stream, &batch), 0);
    f.check(driver, 1, n + 2);
    let trace = f.script + ((47 + TRACE * kind.index()) * 16) as u64;
    let actual = bytes_field(&read(driver, trace, TRACE * 16));
    let fields = bytes_field(&read(driver, part.result, size_of::<Endpoint>()));
    if live == 1 {
        assert_eq!(n, 0);
        let bytes = plan.outputs() * size_of::<F128>();
        let out = upload(driver, &vec![0; bytes]);
        // SAFETY: Operation::Outputs has no weight or previous challenge for a singleton.
        // The driver retains the batch and the full output allocation through download.
        let code = unsafe {
            super::bjk_early_member(
                stream.unwrap_or_default(),
                &raw const batch,
                (LINK_MEMBER_COUNT - 1) as u32,
                0,
                std::ptr::null(),
                std::ptr::null(),
                out as *mut _,
            )
        };
        assert_eq!(code, 0);
        assert_eq!(
            bytes_field(&read(driver, out, bytes)),
            &fields[45..45 + plan.outputs()]
        );
        assert_eq!(read(driver, status, 4), [0; 4]);
    }
    assert_eq!(fields[0], address);
    assert_eq!(
        &fields[16..21],
        &[draw.rho[0] * a + draw.rho[1] * b, count, table, zero, zero]
    );
    assert_eq!(
        &fields[1..=shape.link_draws().unwrap()],
        &fixture[..shape.link_draws().unwrap()]
    );
    let _ = check_dense(
        &shape,
        &geometry,
        &header,
        input,
        &fields,
        &fixture[17..17 + n],
        |k, m, samples| {
            for (t, &(_, sum)) in samples.iter().enumerate() {
                assert_eq!(
                    actual[45 * k + 9 * m + t],
                    sum,
                    "round {k} member {m} node {t}"
                );
            }
        },
    );
    if kind == KeccakPartition::Sponge && n == 10 {
        let short = KeccakPartition::Short;
        let empty = KeccakPortShape::new(short, 1, log_t, &layout)
            .unwrap()
            .unwrap();
        let geometry = geometry_of(&empty, &layout);
        let first = Plan::new(&empty, &geometry, 0, 3).unwrap().bind(
            0,
            f.input(driver, &[], short, log_t, 9, layout.lowest_address()),
            upload(driver, &vec![0; size_of::<Endpoint>()]),
            [0; 2],
            upload(driver, &vec![0; WORKSPACE_BYTES]),
        );
        let both = Batch::new(&[first, part], 12, status, context).unwrap();
        assert_eq!(run(driver, stream, &both), 0);
        f.check(driver, 2, 12);
        let short_point = read(driver, first.result + 21 * 16, 9 * 16);
        assert_eq!(bytes_field(&short_point), fields[22..31]);
        for (input, slot) in [
            (first.input, 54),
            (first.input, log_t - 1),
            (part.input, 59),
            (part.input, 0),
        ] {
            let addr = input + (slot * 16) as u64;
            driver.upload(addr, &[0; 16]).unwrap();
            assert_eq!(run(driver, stream, &both), 0x4b02_0001);
            driver.upload(addr, &field_bytes(&[scalar(slot)])).unwrap();
            driver.zero(status, 4).unwrap();
        }
        assert_eq!(read(driver, f.script + COUNTERS as u64, 16), [0; 16]);
    }
    if live != 0 {
        let length = raw.len() - 8;
        raw[length..].copy_from_slice(&((live - 1) as u64).to_le_bytes());
        driver.upload(part.input, &raw).unwrap();
        assert_eq!(run(driver, stream, &batch), 0x4b02_0001);
        raw[length..].copy_from_slice(&(live as u64).to_le_bytes());
        driver.upload(part.input, &raw).unwrap();
        driver.upload(status, &[0; 4]).unwrap();
        driver
            .upload(part.headers, &0xc000_0000u32.to_le_bytes())
            .unwrap();
        assert_eq!(run(driver, stream, &batch), 0x4b02_0001);
    }
}

// keep: (b) Verifier header_cycle_flags, history-to-GKR header projection, preloaded prepare, and primary joint GKR member round/output parity match CPU.
#[cfg(not(feature = "cuda"))]
#[test]
fn k2_header_flags_and_preloaded_prepare_preserve_draws() {
    use super::bjk_early_project_z2_headers_host;

    let mut rec0 = KeccakPortRecord {
        s12: [0; 32],
        flags: [true, false],
        cycle: 7,
        bases: [1, 2, 3],
        increment: [0; 25],
    };
    assert_eq!(rec0.header_cycle_flags(), Some((1u32 << 30) | 7));
    rec0.flags = [false, true];
    assert_eq!(rec0.header_cycle_flags(), Some((1u32 << 31) | 7));
    rec0.flags = [false, false];
    assert_eq!(rec0.header_cycle_flags(), None);
    rec0.flags = [true, true];
    assert_eq!(rec0.header_cycle_flags(), None);
    rec0.flags = [true, false];
    rec0.cycle = 1 << 30;
    assert_eq!(rec0.header_cycle_flags(), None);

    // An invalid history flavour discriminant must fail closed in `status`.
    let kind = KeccakPartition::Short;
    let [call0, call1] = kind.flavours().map(|c| c as u32);
    let bad = [0x3fu32 << 26, 0, 0, 0];
    let mut dst_hdr = Header::default();
    let mut status_word = 0u32;
    let invalid = Z2HeaderBatch {
        parts: [
            Z2HeaderPart {
                src: bad.as_ptr() as u64,
                live: 1,
                dst_offset: 0,
                call0,
                call1,
            },
            Z2HeaderPart::default(),
        ],
        dst: (&raw mut dst_hdr) as u64,
        status: (&raw mut status_word) as u64,
        count: 1,
        trace_bits: 12,
    };
    // SAFETY: host buffers remain live for the synchronous projection call.
    unsafe { bjk_early_project_z2_headers_host(&raw const invalid) };
    assert_eq!(status_word, 0x4b02_0001);

    let log_t = 12;
    let rounds = 11;
    let layout = Layout::new(8, log_t, 0x8000_0000).unwrap();
    let shape = KeccakPortShape::new(kind, 4, log_t, &layout)
        .unwrap()
        .unwrap();
    let geometry = geometry_of(&shape, &layout);
    let n = shape.record_bits();
    let offset = rounds - n;
    let plan = Plan::new(&shape, &geometry, 4, offset as u32).unwrap();
    let points: Vec<_> = (0..68).map(scalar).collect();
    let draws: Vec<_> = (100..100 + shape.link_draws().unwrap())
        .map(scalar)
        .collect();
    let parsed = shape.parse_link_draws(draws.clone()).unwrap();

    // Project Z2 KeccakHistory headers (`cycle | (KeccakCall << 26)`) on-device into K2 `Header`.
    let mut z2 = Vec::new();
    let mut headers = Vec::new();
    for i in 0..4 {
        let rec = KeccakPortRecord {
            s12: [0; 32],
            flags: [i & 1 == 0, i & 1 == 1],
            cycle: i * 3 + 1,
            bases: [i + 4, i + 8, i + 12],
            increment: [0; 25],
        };
        let bases = rec.bases.map(|b| b as u32);
        z2.push(rec.cycle as u32 | ([call0, call1][i & 1] << 26));
        z2.extend(bases);
        headers.push(Header {
            cycle_flags: rec.header_cycle_flags().unwrap(),
            bases,
        });
    }
    let (mut raw, [a, b, count, table, address]) =
        Fixture::columns(&points, &headers, kind, log_t, n, layout.lowest_address());
    raw.resize(raw.len().next_multiple_of(16), 0);
    let zero = F128::zero();
    let initial = [
        parsed.rho[0] * a + parsed.rho[1] * b,
        count,
        table,
        zero,
        zero,
    ];
    assert!(initial[..3].iter().all(|&x| x != zero));

    let mut arena = Shape::new(log_t as u32, 1, Vec::new());
    let src_slot = arena.table::<u32>(z2.len(), 0..=0).unwrap();
    let [bank_a, bank_b] = plan.bank_bytes().unwrap().map(|n| n.div_ceil(16));
    let sizes = [
        plan.capacity(),
        size_of::<Input>().div_ceil(16),
        size_of::<Endpoint>() / 16,
        bank_a,
        bank_b,
        WORKSPACE_BYTES.div_ceil(16),
        1,
        3,
        6,
        plan.cycle_bits(),
    ];
    let slots = sizes.map(|len| arena.table::<F128>(len, 0..=0).unwrap());
    let device = Device::backed(&arena).unwrap();
    let ctx = device.begin().unwrap();
    let tables = std::array::from_fn::<_, 10, _>(|i| ctx.reserve(slots[i], sizes[i]).unwrap());
    let [dst, input, result, bank0, bank1, work, status, driver, bit, cycle] = &tables;
    ctx.write_host(input, &bytes_field(&raw)).unwrap();
    ctx.write_host(result, &Endpoint::with_draws_fields(&draws).unwrap())
        .unwrap();
    ctx.write_host(bit, &points[54..60]).unwrap();
    ctx.write_host(cycle, &points[..log_t]).unwrap();
    ctx.write_host(status, &[zero]).unwrap();
    let src = DeviceTable::from_host(&ctx, src_slot, &z2).unwrap();
    let addr = |t: &DeviceTable<F128>| t.device().addr() as u64;
    let projection = Z2HeaderBatch {
        parts: [
            Z2HeaderPart {
                src: src.device().addr() as u64,
                live: 4,
                dst_offset: 0,
                call0,
                call1,
            },
            Z2HeaderPart::default(),
        ],
        dst: addr(dst),
        status: addr(status),
        count: 1,
        trace_bits: log_t as u32,
    };
    projection
        .project_on_context(&ctx, &[dst, status, &src.ordered_fields()])
        .unwrap();
    for (&actual, h) in dst.to_host().unwrap().iter().zip(&headers) {
        let [a, b, c] = h.bases;
        assert_eq!(
            actual.to_raw().to_le_bytes().as_slice(),
            [h.cycle_flags, a, b, c]
                .map(u32::to_le_bytes)
                .as_flattened()
        );
    }
    let part = plan.bind(
        addr(dst),
        addr(input),
        addr(result),
        [addr(bank0), addr(bank1)],
        addr(work),
    );
    let batch = Batch::new(
        &[part],
        plan.records + plan.offset,
        addr(status),
        Context {
            driver: addr(driver),
            r_bit: addr(bit),
            r_3: addr(cycle),
            receipt: 0,
            invocation: 0,
        },
    )
    .unwrap();
    let table_refs: Vec<&DeviceTable<F128>> = tables.iter().collect();
    Batch::prepare_on_context(&batch, &ctx, &table_refs).unwrap();
    assert_eq!(status.to_host().unwrap(), [zero]);

    let point: Vec<F128> = (0..n).map(|i| scalar(300 + i)).collect();
    let project = |k: usize, m: usize, weight: Option<&F128>, width: usize| {
        let prev = &point[..k];
        let mut out_wire = vec![zero; width];
        // SAFETY: each checked round has degree + 1 fields. The final step writes the wire.
        let code = unsafe {
            super::bjk_early_member(
                0,
                &raw const batch,
                m as u32,
                k as u32,
                prev.last()
                    .map_or(std::ptr::null(), std::ptr::from_ref)
                    .cast(),
                weight.map_or(std::ptr::null(), std::ptr::from_ref).cast(),
                out_wire.as_mut_ptr().cast(),
            )
        };
        assert_eq!(code, 0);
        out_wire
    };
    let degrees = plan.degrees();
    let mut round_wires = Vec::with_capacity(n * LINK_MEMBER_COUNT);
    for k in 0..n {
        for (m, &deg) in degrees.iter().enumerate() {
            round_wires.push(project(k, m, Some(&F128::one()), deg + 1));
        }
    }
    let final_wire = project(n, LINK_MEMBER_COUNT - 1, None, plan.outputs());
    assert_eq!(status.to_host().unwrap(), [zero]);

    let out = result.to_host().unwrap();
    assert_eq!(out[0], address);
    assert_eq!(&out[1..=draws.len()], draws);
    assert_eq!(&out[16..21], &initial);
    assert_eq!(final_wire, &out[45..45 + plan.outputs()]);

    let _checks = check_dense(
        &shape,
        &geometry,
        &headers,
        &points,
        &out,
        &point,
        |k, m, samples| {
            let poly = UnivariatePoly::interpolate(samples);
            let mut wire = poly.coefficients().to_vec();
            wire.resize(samples.len(), zero);
            wire[1..].rotate_left(1);
            assert_eq!(round_wires[k * LINK_MEMBER_COUNT + m], wire);
        },
    );
}

// keep: (b) A singleton projects its endpoint without publishing a previous challenge.
#[cfg(not(feature = "cuda"))]
#[test]
fn singleton_outputs_without_a_round() {
    parity(
        &mut HostDriver::default(),
        None,
        KeccakPartition::Short,
        1,
        12,
    );
}

// keep: (d) The verifier defines all five sample polynomials and affine tensor constants.
#[test]
fn sparse_early_members_match_dense_verifier() {
    for (kind, live, t) in [
        (KeccakPartition::Short, 0, 26),
        (KeccakPartition::Short, 5, 22),
        (KeccakPartition::Sponge, 513, 26),
    ] {
        parity(&mut HostDriver::default(), None, kind, live, t);
    }
}

// keep: (d) Match all five early members and reject invalid counts and flags.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "native CUDA suite"]
fn early_bounded() {
    use crate::keccak_gkr::CudaDriver;
    for (kind, live) in [
        (KeccakPartition::Short, 0),
        (KeccakPartition::Short, 1),
        (KeccakPartition::Short, 511),
        (KeccakPartition::Sponge, 513),
    ] {
        let mut driver = CudaDriver::open(0).unwrap();
        let stream = driver.stream();
        parity(&mut driver, Some(stream), kind, live, 26);
    }
}
