use super::*;
use crate::grinding::{PhaseNonces, PhaseTable, VectorVerifier};
use crate::stages::hosted::HostedMember;
use crate::stages::link::keccak_port::tests::key::ZeroBodyKey;
use crate::stages::memory::read::RamPortPlan;
use crate::statement::tests::fixture_header;
use crate::transcript::{recorded_fixture, RecordedTranscript};
use binary_jolt_arith::family::segments::{Rect, Site};
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_arith::{Addon, Configuration, Layout, PortBytecode, PortFixture};
use binary_jolt_isa::{KeccakCall, PortCall};
use common::constants::RAM_START_ADDRESS;
use jolt_field::One;
use jolt_transcript::ScriptedTranscript;

fn draw_link(shape: &KeccakPortShape) -> KeccakPortLinkDraw {
    shape
        .open_link(F128::zero(), &mut transcript(), &mut vectors(shape))
        .unwrap()
}

fn vectors(shape: &KeccakPortShape) -> VectorVerifier<'static> {
    let plan = PhaseTable::for_phases([shape.record_phase()])
        .unwrap()
        .planned_phases();
    VectorVerifier::planned(PhaseNonces::default(), plan)
}

fn transcript() -> ScriptedTranscript<RecordedTranscript, F128> {
    ScriptedTranscript::new(recorded_fixture(b"rf-keccak-link"))
}

fn draws(seed: u128, count: usize) -> Vec<F128> {
    (1..=count as u128)
        .map(|i| F128::from_raw(seed.wrapping_mul(i) ^ (i << 64) ^ 0x9e37))
        .collect()
}

/// One KeccakF call's shape at the fixture's `log T` and its family geometry.
fn fixture() -> (KeccakPortShape, LinkGeometry) {
    let key = ZeroBodyKey::new();
    let configuration = Configuration::RV64I.with(Addon::Xkeccak);
    let port = PortFixture::new(configuration).unwrap();
    let layout = Layout::new_with_configuration(8, 6, 0, configuration).unwrap();
    let call = KeccakCall::KeccakF;
    let source = [(port.decoder())
        .decode_instruction(call.word(), RAM_START_ADDRESS, false)
        .unwrap()];
    let code = PortBytecode::preprocess(&source, &layout, port).unwrap();
    let family = RamPortPlan::family(PortCall::Keccak(call));
    let checked = fixture_header()
        .checked(&key.preprocessing, &key.statement)
        .unwrap()
        .with_port_plan(&code, &[(family, 10)])
        .unwrap();
    let layout = checked.layout().clone();
    let shape = KeccakPortShape::new(KeccakPartition::Sponge, 1, checked.log_T(), &layout)
        .unwrap()
        .unwrap();
    let lowering = checked.port_plan().families()[0].lowering.clone();
    let family = shape.port_family(lowering, layout.clone()).unwrap();
    let placement = (Site::new(&layout, checked.log_T()).unwrap())
        .place(&shape.exponents())
        .unwrap();
    let geometry = shape.port_geometry(family, placement.rects()).unwrap();
    (shape.clone(), shape.link_geometry(&geometry).unwrap())
}

/// The reference RAM's `log K_ram = 20` in five chunks at `log T = 22`.
fn reference_shape() -> KeccakPortShape {
    let native = Layout::new(8, 20, 0x8000_0000).unwrap();
    let layout = (native.with_read_address_counts(native.bytecode_ra().len(), 5)).unwrap();
    KeccakPortShape::new(KeccakPartition::Sponge, 4, 22, &layout)
        .unwrap()
        .unwrap()
}

fn flag_link(shape: &KeccakPortShape) -> FlagLinkDraw {
    FlagLinkDraw {
        ports: draws(3, 3),
        keep: F128::from_raw(7),
        lane: F128::from_raw(11),
        code: F128::from_raw(13),
        r_link: draws(17, shape.record_bits()),
    }
}

// keep: (d) the early block is 2 ρ, 1 prefix, β and β″ per cycle chunk, in one challenge vector
#[test]
fn keccak_port_early_parameter_block_has_13_fields() {
    let shape = reference_shape();
    assert_eq!(shape.cycle_layout().chunks().len(), 5);
    assert_eq!(shape.link_draws().unwrap(), 13);
    let values = transcript().challenge_vector(13).unwrap();
    let draw = draw_link(&shape);
    assert_eq!(draw.rho, values[0..2]);
    assert_eq!(draw.prefix, values[2]);
    for (chunk, pair) in draw.certificate.iter().enumerate() {
        assert_eq!(
            [pair.mirror.unwrap(), pair.padding],
            values[3 + 2 * chunk..5 + 2 * chunk]
        );
    }
    assert_eq!(draw.certificate.len(), 5);
}

// keep: (d) the early wire order places flags before direct and mirrored cycle reads and padding
#[test]
fn keccak_port_link_outputs_put_flags_before_cycle_reads() {
    let shape = reference_shape();
    let mut expected: Vec<LinkOutput> = (0..2).map(LinkOutput::Flag).collect();
    expected.extend((0..5).map(LinkOutput::Cycle));
    expected.extend((0..5).map(LinkOutput::Mirror));
    expected.extend((0..5).map(LinkOutput::Padding));
    assert_eq!(shape.link_outputs(), expected);
}

// keep: (e) every flag and cycle read reaches the trace opening at the shared endpoint.
#[test]
fn keccak_port_outputs_are_authenticated_at_the_link_endpoint() {
    let (shape, geometry) = fixture();
    let r_3 = draws(23, shape.cycle_layout().bits());
    let draw = draw_link(&shape);
    let point = draws(41, shape.record_bits());
    let endpoints = (0..LINK_MEMBER_COUNT)
        .map(|_| HostedEndpoint {
            point: point.clone(),
            coefficient: F128::one(),
            scale: F128::one(),
            residual: None,
        })
        .collect::<Vec<_>>();
    let outputs = draws(43, shape.link_outputs().len());
    let claims = shape
        .finish_link(&geometry, &r_3, &draw, &endpoints, &outputs)
        .unwrap();
    assert_eq!(claims.len(), outputs.len());
    assert_eq!(claims[0].value, outputs[0]);
    assert_eq!(claims[1].value, outputs[1]);
    let reads = shape.link_reads(&draw, &r_3).unwrap();
    for (claim, (value, read)) in claims.iter().zip(outputs.into_iter().zip(reads)) {
        assert_eq!(
            claim.value,
            value + read.map_or_else(F128::zero, |read| read.constant())
        );
    }
}

// keep: (e) LinkTable's input is z_link + z_addr, the address share bound before the members
#[test]
fn keccak_port_link_tables_take_the_full_target_plus_the_address_share() {
    let (shape, _) = fixture();
    let flag = flag_link(&shape);
    let r_bit = draws(19, 6);
    let r_3 = draws(23, shape.cycle_layout().bits());
    let weights = draws(29, 2);
    let link = EarlyLink {
        draw: &flag,
        z_link: F128::from_raw(5),
        weights: &weights,
        count: F128::from_raw(37),
        r_bit: &r_bit,
        r_3: &r_3,
    };
    let proof = KeccakPortRecordProof {
        address: F128::from_raw(3),
        outputs: draws(43, shape.link_outputs().len()),
    };
    let (_, checks) = shape
        .prepare_link(&link, &proof, &mut transcript(), &mut vectors(&shape))
        .unwrap();
    assert_eq!(checks[2].input_claim(), F128::from_raw(6));
}

fn instance(records: usize) -> Vec<F128> {
    vec![F128::one(); records]
}

fn rect(log_columns: u32, log_rows: u32, row: u64) -> Rect {
    Rect {
        column: 0,
        row,
        log_columns,
        log_rows,
    }
}

fn routing_error(
    states: [Rect; 3],
    records: usize,
    cycle_bits: usize,
    instance: &[F128],
) -> String {
    match Routing::port(states, records, cycle_bits, instance.to_vec()) {
        Ok(_) => "admitted".to_owned(),
        Err(error) => error.to_string(),
    }
}

// keep: (e) Routing::port rejects record and cycle exponents past their ranges
#[test]
fn keccak_port_routing_rejects_exponents_past_their_ranges() {
    let rects = [rect(8, 11, 0), rect(8, 10, 0), rect(8, 7, 0)];
    let link = instance(9);
    assert_eq!(routing_error(rects, 9, 1, &link), "admitted");
    assert!(routing_error(rects, 33, 1, &link).ends_with("Keccak call exponent 33 exceeds 32"));
    assert!(
        routing_error(rects, 9, 33, &link).ends_with("Keccak cycle exponent 33 is outside 1..=32")
    );
    assert!(routing_error(rects, 9, 32, &instance(10)).ends_with("Keccak joint routing geometry"));
}

/// SplitMix64.
struct Mix(u64);

impl Mix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn pick<T: Copy>(&mut self, edges: &[T], random: T) -> T {
        let index = self.next() as usize % (edges.len() + 1);
        edges.get(index).copied().unwrap_or(random)
    }
}

// keep: (e) Routing::port admits exactly the aligned in-sheet rectangles of the link's size, at any origin, and returns a typed error otherwise
#[test]
fn keccak_port_routing_admits_exactly_aligned_rectangles_at_any_origin() {
    let link = instance(9);
    let mut mix = Mix(0x5eed);
    for case in 0..20_000 {
        let random = [mix.next(), mix.next(), mix.next(), mix.next()];
        let log_columns = mix.pick(&[0, 7, 8, 9, 20, u32::MAX], random[0] as u32 % 24);
        let exponent = [19_u32, 18, 15][case % 3];
        let fill = exponent.saturating_sub(log_columns);
        let log_rows = mix.pick(&[fill, fill, 12, 32, u32::MAX], random[1] as u32);
        let width = 1_usize.checked_shl(log_columns).unwrap_or(0);
        let height = 1_u64.checked_shl(log_rows).unwrap_or(0);
        let top = |end: u128, size: u128| (end - size % end) as u64;
        let column = mix.pick(
            &[
                0,
                width,
                256_usize.wrapping_sub(width),
                top(1 << 64, width as u128) as usize,
                usize::MAX,
            ],
            random[2] as usize,
        );
        let row = mix.pick(
            &[
                0,
                height,
                (1_u64 << 32).wrapping_sub(height),
                top(1 << 64, height.into()),
                u64::MAX,
            ],
            random[3],
        );
        let probe = Rect {
            column,
            row,
            log_columns,
            log_rows,
        };
        // Ground truth in u128, where no edge sum overflows.
        let admitted = u64::from(log_columns) + u64::from(log_rows) == u64::from(exponent)
            && log_columns <= 8
            && (column as u128).is_multiple_of(1 << log_columns)
            && column as u128 + (1 << log_columns) <= 256
            && (row as u128).is_multiple_of(1 << log_rows)
            && row as u128 + (1 << log_rows) <= 1 << 32;
        let mut states = [rect(8, 11, 0), rect(8, 10, 0), rect(8, 7, 0)];
        states[case % 3] = probe;
        let routing = Routing::port(states, 9, 1, link.clone());
        assert_eq!(routing.is_ok(), admitted, "{probe:?}");
    }
}

// keep: (e) Routing::port rejects usize-extreme exponents with typed errors
#[cfg(target_pointer_width = "64")]
#[test]
fn keccak_port_routing_rejects_usize_extremes() {
    let rects = [rect(8, 11, 0), rect(8, 10, 0), rect(8, 7, 0)];
    let link = instance(9);
    assert!(routing_error(rects, usize::MAX, 1, &link)
        .ends_with("Keccak call exponent 18446744073709551615 exceeds 32"));
    assert!(routing_error(rects, 9, usize::MAX, &link)
        .ends_with("Keccak cycle exponent 18446744073709551615 is outside 1..=32"));
    assert!(routing_error(rects, (1usize << 32) + 1, 1, &link)
        .ends_with("Keccak call exponent 4294967297 exceeds 32"));
}

fn rejection<T>(result: Result<T, impl ToString>) -> String {
    match result {
        Ok(_) => "admitted".to_owned(),
        Err(error) => error.to_string(),
    }
}

// keep: (e) the early link rejects output, weight, endpoint and point counts one past the wire on either side
#[test]
fn keccak_port_early_link_rejects_counts_past_the_wire() {
    let (shape, geometry) = fixture();
    let wire = shape.link_outputs().len();
    let r_bit = draws(19, 6);
    let r_3 = draws(23, shape.cycle_layout().bits());
    let weights = draws(29, 3);
    let flag = flag_link(&shape);
    let link = EarlyLink {
        draw: &flag,
        z_link: F128::one(),
        weights: &weights[..2],
        count: F128::one(),
        r_bit: &r_bit,
        r_3: &r_3,
    };
    let prepare = |outputs: usize, weights: &[F128]| {
        let proof = KeccakPortRecordProof {
            address: F128::one(),
            outputs: draws(43, outputs),
        };
        let link = EarlyLink { weights, ..link };
        rejection(shape.prepare_link(&link, &proof, &mut transcript(), &mut vectors(&shape)))
    };
    let dimensions = "Keccak early link dimensions";
    assert_eq!(prepare(wire, &weights[..2]), "admitted");
    for (outputs, count) in [(0, 2), (wire - 1, 2), (wire + 1, 2), (wire, 1), (wire, 3)] {
        assert!(prepare(outputs, &weights[..count]).ends_with(dimensions));
    }

    let draw = draw_link(&shape);
    let rounds = shape.record_bits();
    let endpoint = |len: usize| HostedEndpoint {
        point: draws(41, len),
        coefficient: F128::one(),
        scale: F128::one(),
        residual: None,
    };
    let outputs = draws(43, wire);
    let finish = |endpoints: Vec<HostedEndpoint>| {
        rejection(shape.finish_link(&geometry, &r_3, &draw, &endpoints, &outputs))
    };
    let five = |len| (0..5).map(|_| endpoint(len)).collect::<Vec<_>>();
    assert_eq!(finish(five(rounds)), "admitted");
    for count in [0, 4, 6] {
        let endpoints = (0..count).map(|_| endpoint(rounds)).collect();
        assert!(finish(endpoints).ends_with("Keccak early endpoint inventory"));
    }
    let dimensions = "Keccak early endpoint dimensions";
    assert!(finish(five(rounds - 1)).ends_with(dimensions));
    assert!(finish(five(rounds + 1)).ends_with(dimensions));
    let mut inconsistent = five(rounds);
    inconsistent[0].point[0] += F128::one();
    assert!(finish(inconsistent).ends_with("Keccak early endpoints end at one point"));

    let members = |len: usize| {
        let flag = FlagLinkDraw {
            r_link: draws(17, len),
            ..flag_link(&shape)
        };
        rejection(shape.link_members(&draw, &flag, &r_3))
    };
    let r_link = "r_link spans the record bits";
    assert_eq!(members(rounds), "admitted");
    assert!(members(rounds - 1).ends_with(r_link));
    assert!(members(rounds + 1).ends_with(r_link));
}

// keep: (e) the chain's geometry admits exactly the flag, checkpoint and pointer rectangles whose exponents sum to the shape's, with a typed error and no panic at any u32 pair
#[test]
fn keccak_port_link_geometry_admits_only_rectangles_of_their_exponents() {
    let (shape, geometry) = fixture();
    let exponents = shape.exponents();
    let segments = [
        KeccakSegment::Flags,
        KeccakSegment::S12,
        KeccakSegment::Cycle,
        KeccakSegment::Base(0),
    ]
    .map(|segment| shape.first_segment(segment).unwrap());
    let draw = draw_link(&shape);
    let point = draws(41, shape.record_bits());
    let endpoint = |point: &[F128]| HostedEndpoint {
        point: point.to_vec(),
        coefficient: F128::one(),
        scale: F128::one(),
        residual: None,
    };
    let endpoints = [point.as_slice(); LINK_MEMBER_COUNT].map(endpoint);
    let outputs = draws(43, shape.link_outputs().len());
    let r_3 = draws(23, shape.cycle_layout().bits());
    let mut mix = Mix(0x9e0);
    for case in 0..4_000 {
        let segment = segments[case % segments.len()];
        let exponent = exponents[segment];
        let edges = [0, 1, exponent - 1, exponent, u32::MAX - 1, u32::MAX];
        let random = [mix.next() as u32, mix.next() as u32];
        let (log_columns, log_rows) = match case {
            0 => (1, u32::MAX),
            _ => (mix.pick(&edges, random[0]), mix.pick(&edges, random[1])),
        };
        let mut probe = geometry.port().clone();
        let rect = &mut probe.rects[segment];
        (rect.log_columns, rect.log_rows) = (log_columns, log_rows);
        let admitted = u64::from(log_columns) + u64::from(log_rows) == u64::from(exponent);
        match shape.link_geometry(&probe) {
            Ok(checked) => {
                assert!(admitted, "{segment}: {log_columns} + {log_rows}");
                let _early =
                    (shape.finish_link(&checked, &r_3, &draw, &endpoints, &outputs)).unwrap();
            }
            Err(error) => assert_eq!(
                (admitted, error),
                (false, KeccakPortError::RectSize { segment }),
                "{log_columns} + {log_rows}"
            ),
        }
    }
}
