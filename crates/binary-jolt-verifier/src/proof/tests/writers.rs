use super::*;
use crate::ids::{OpeningId, RelationId, VirtualPolynomial};
use crate::stages::link::keccak_port::tests::key::ZeroBodyKey;
use crate::stages::memory::read::RamPortPlan;
use binary_jolt_arith::{Addon, PortBytecode, PortFixture};
use binary_jolt_isa::PortCall;
use common::constants::RAM_START_ADDRESS;
use jolt_protocol_traits::ids::composed::ComposedOpeningId;

// keep: (c) nine distinct writing classes keep all address fields and the last opening ID
#[test]
fn nine_writer_plan_decodes_without_a_family_cap() {
    let key = ZeroBodyKey::new();
    let configuration = Configuration::RV64I
        .with(Addon::Xkeccak)
        .with(Addon::Xbigint);
    let fixture = PortFixture::new(configuration).unwrap();
    let layout = Layout::new_with_configuration(8, 6, 0, configuration).unwrap();
    let words = [
        0xc400_000b,
        0xc400_100b,
        0xc400_200b,
        0xc400_300b,
        0xc400_400b,
        0xc400_500b,
        0xc400_600b,
        0xc400_700b,
        0xc600_000b,
    ];
    let source: Vec<_> = (0_u64..)
        .zip(words)
        .map(|(i, word)| {
            fixture
                .decoder()
                .decode_instruction(word, RAM_START_ADDRESS + 4 * i, false)
                .unwrap()
        })
        .collect();
    let code = PortBytecode::preprocess(&source, &layout, fixture).unwrap();
    let exponents: Vec<_> = code
        .rows()
        .iter()
        .filter(|row| row.call.is_some())
        .map(|row| {
            let call = PortCall::from_advice_code(u32::try_from(row.imm).unwrap()).unwrap();
            (RamPortPlan::family(call), 2)
        })
        .collect();
    let checked = fixture_header()
        .checked(&key.preprocessing, &key.statement)
        .unwrap()
        .with_port_plan(&code, &exponents)
        .unwrap();
    let plan = checked.port_plan();
    assert_eq!(plan.families().len(), 9);
    assert_eq!((plan.accessors().count(), plan.writers().count()), (9, 9));

    assert_port_cells(&checked, &key.preprocessing, &key.statement, 9);
    for relation in [RelationId::RamReadChecking, RelationId::RamValEvaluation] {
        let id = OpeningId::virtual_polynomial(VirtualPolynomial::RamPortWa(8), relation);
        assert_eq!(OpeningId::try_from(ComposedOpeningId::from(id)), Ok(id));
    }
}

pub(super) fn assert_port_cells(
    checked: &CheckedInputs<'_, FixtureScheme>,
    preprocessing: &VerifierPreprocessing<FixtureScheme>,
    statement: &Statement,
    writers: usize,
) {
    let ports = PortWire::of_checked(checked);
    let fields = ports.ram;
    assert_eq!(
        (fields.ra(), fields.read_writers, fields.value_writers),
        (writers, writers, writers)
    );
    let elements = |first: usize, len: usize| {
        (first..first + len)
            .map(|v| F128::from_raw(v as u128))
            .collect::<Vec<_>>()
    };
    let read = ReadPortValues {
        ra: elements(1, writers),
        wa: elements(1 + writers, writers),
    };
    let value = ValuePortValues {
        wa: elements(1 + 2 * writers, writers),
    };
    let reduced = elements(1 + 3 * writers, ports.elements().unwrap());
    let encode = |read: &ReadPortValues, value: &ValuePortValues, reduced: &[F128]| {
        let mut out = header_bytes(checked);
        for fields in [&read.ra, &read.wa, &value.wa, reduced] {
            out.extend(fields.iter().flat_map(|v| v.to_raw().to_le_bytes()));
        }
        out
    };
    let bytes = encode(&read, &value, &reduced);
    let header = inspect(&bytes, preprocessing, statement).unwrap();
    assert_eq!(header.body_offset() % 8, 0);
    let consume = |mut stream: Stream<'_>| -> Result<_, BinaryJoltVerifierError> {
        let read = ReadPortValues {
            ra: stream.vector(fields.ra())?,
            wa: stream.vector(fields.read_writers)?,
        };
        let value = ValuePortValues {
            wa: stream.vector(fields.value_writers)?,
        };
        let reduced = stream.vector(ports.elements()?)?;
        stream.finish()?;
        Ok((read, value, reduced))
    };
    let (mut actual_read, mut actual_value, actual_reduced) = consume(header.stream()).unwrap();
    assert_eq!(actual_read, read);
    assert_eq!(actual_value, value);
    assert_eq!(actual_reduced, reduced);
    assert!(actual_read.fits(fields) && actual_value.fits(fields));
    assert_eq!(encode(&actual_read, &actual_value, &actual_reduced), bytes);
    assert_eq!(actual_read.wa.pop(), read.wa.last().copied());
    assert_eq!(actual_value.wa.pop(), value.wa.last().copied());
    assert!(!actual_read.fits(fields) && !actual_value.fits(fields));
    for cut in header.body_offset()..bytes.len() {
        let short = Stream::new(&bytes[header.body_offset()..cut], header.body_offset());
        assert!(
            matches!(
                consume(short),
                Err(BinaryJoltVerifierError::Wire {
                    error: ProofDecodeError::Truncated,
                    ..
                })
            ),
            "cut {cut}"
        );
    }
    for extra in [1, 16] {
        let mut long = bytes.clone();
        long.resize(bytes.len() + extra, 0);
        let header = inspect(&long, preprocessing, statement).unwrap();
        assert!(matches!(
            consume(header.stream()),
            Err(BinaryJoltVerifierError::Wire {
                at,
                error: ProofDecodeError::TrailingBytes
            }) if at == bytes.len()
        ));
    }
}
