use super::*;
use binary_jolt_arith::TraceExponentError;

// keep: (e) the admitted layout fixes the number of transmitted columns at every site
#[test]
fn stream_uses_layout_width_and_bounds_the_trace_exponent() {
    let shape = ProgramShape::Committed(StaticGeometry::new(24, 2).unwrap());
    let (trace, body) = read_trace_exponent(&[1, 24], None).unwrap();
    assert_eq!(trace, TraceExponent::literal::<1>());
    let mut cursor = Cursor { bytes: body };
    let log_K_ram = cursor.ram_exponent().unwrap();
    let layout = Layout::new(shape.log_K_bytecode(), usize::from(log_K_ram), 0).unwrap();
    assert_eq!(layout, Layout::new(24, 24, 0).unwrap());
    let schedule = geometry_for_layout(1, &layout, shape.log_image_words()).unwrap();
    assert!(schedule.memory_image.is_some());
    assert_eq!(layout.columns(), 256);
    let bytes: Vec<_> = (0..768_u128).flat_map(u128::to_le_bytes).collect();
    let mut stream = Stream::new(&bytes, 0);
    let image = stream.vector(StaticColumns::ELEMENTS).unwrap();
    let bytecode = stream.vector(StaticColumns::ELEMENTS).unwrap();
    let reduce = stream.vector(layout.columns()).unwrap();
    stream.finish().unwrap();
    for (i, columns) in [image, bytecode, reduce].into_iter().enumerate() {
        assert_eq!(columns.len(), 256);
        assert!(columns
            .into_iter()
            .enumerate()
            .all(|(j, x)| x == F128::from_raw((256 * i + j) as u128)));
    }
    let mut short = Stream::new(&bytes[..bytes.len() - 16], 0);
    assert_eq!(short.vector(StaticColumns::ELEMENTS).unwrap().len(), 256);
    assert_eq!(short.vector(StaticColumns::ELEMENTS).unwrap().len(), 256);
    assert!(matches!(
        short.vector(layout.columns()),
        Err(BinaryJoltVerifierError::Wire {
            at: 8192,
            error: ProofDecodeError::Truncated
        })
    ));
    let past_cap = LOG_T_MAX + 1;
    assert_eq!(
        read_trace_exponent(&[past_cap], None),
        Err(ProofDecodeError::TraceExponentTooLarge(
            TraceExponentError { log_t: 32 }
        ))
    );
    assert!(matches!(
        geometry_for_layout(usize::from(past_cap), &layout, Some(2)),
        Err(ProofDecodeError::Dimensions)
    ));
}

// keep: (d) pin CL and GF hosted round widths and exit field counts
#[test]
fn binary_hosted_wire_counts() {
    use binary_jolt_arith::Addon;
    // Five direct, mirrored and write pointer digits, a padding read and IncHi.
    // The degree-six record check shares 17 rounds with degree-two bytecode.
    const GF_OUTPUTS: usize = 3 * 5 + 2;
    const CL_OUTPUTS: usize = 2 * 5 + 1;
    const PRODUCT_GROWTH: usize = 17 * (6 - 2);
    for (configuration, exponents, expected_outputs, host, expected_growth) in [
        (
            Configuration::RV64I.with(Addon::Zbc),
            vec![18],
            CL_OUTPUTS,
            RoundBatch::Bytecode,
            PRODUCT_GROWTH,
        ),
        (
            Configuration::RV64I.with(Addon::Xgf128),
            vec![18],
            GF_OUTPUTS,
            RoundBatch::Bytecode,
            PRODUCT_GROWTH,
        ),
        (
            Configuration::RV64I.with(Addon::Zbc).with(Addon::Xgf128),
            vec![18, 18],
            CL_OUTPUTS + GF_OUTPUTS,
            RoundBatch::Bytecode,
            PRODUCT_GROWTH,
        ),
    ] {
        let base = Layout::new_with_configuration(20, 20, 0, configuration).unwrap();
        let descriptor =
            FamilyDescriptor::new(&base, 22, &FamilyEntry::of(configuration), &exponents).unwrap();
        let hosting = Hosting::of_descriptor(&descriptor).unwrap();
        let wire = BinaryWire::of_descriptor(&descriptor).unwrap().unwrap();
        assert_eq!(wire.elements(), expected_outputs);
        let product = std::iter::repeat_n(&[3; 17][..], exponents.len());
        assert!(hosting.members(RoundBatch::Outer).eq(product));
        assert!(hosting.members(host).next().is_some());
        let schedule = geometry_for_layout(22, descriptor.layout(), None).unwrap();
        let native = schedule
            .hosts()
            .find(|&(batch, _)| batch == host)
            .unwrap()
            .1;
        let host_elements = hosting.widths(host, native).unwrap().iter().sum::<usize>();
        let native_elements = Hosting::native()
            .widths(host, native)
            .unwrap()
            .iter()
            .sum::<usize>();
        assert_eq!(host_elements - native_elements, expected_growth);
    }
}

// keep: (d) each sumcheck round consumes its scheduled coefficient count
#[test]
fn batch_rounds_carry_per_round_widths() {
    let widths = [2, 4, 1, 3];
    let expected: Vec<Vec<u128>> = widths
        .iter()
        .enumerate()
        .map(|(j, &width)| (0..width).map(|k| (10 * j + k + 1) as u128).collect())
        .collect();
    let bytes: Vec<_> = expected
        .iter()
        .flatten()
        .copied()
        .flat_map(u128::to_le_bytes)
        .collect();
    assert_eq!(bytes.len(), 16 * widths.iter().sum::<usize>());
    let read = |widths: &[usize]| -> Result<Vec<Vec<u128>>, BinaryJoltVerifierError> {
        let mut stream = Stream::new(&bytes, 0);
        let mut rounds = Vec::new();
        for &width in widths {
            let (fields, nonce) = stream.round(width, None)?;
            assert_eq!(nonce, None);
            rounds.push(fields.lanes().collect());
        }
        stream.finish()?;
        Ok(rounds)
    };
    assert_eq!(read(&widths).unwrap(), expected);
    assert!(matches!(
        read(&[4; 4]),
        Err(BinaryJoltVerifierError::Wire {
            error: ProofDecodeError::Truncated,
            ..
        })
    ));
    assert_ne!(read(&[2, 4, 3, 1]).unwrap(), expected);
    assert!(matches!(
        read(&widths[..3]),
        Err(BinaryJoltVerifierError::Wire {
            error: ProofDecodeError::TrailingBytes,
            ..
        })
    ));
}
