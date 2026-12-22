use super::*;
use crate::points::eq_index;
use crate::stages::link::binary::descriptor::KeccakPointerLayout;

struct Compiled {
    reads: PortReads,
    fields: Vec<EndpointField>,
}

fn compile_with(
    family: &PortFamily,
    points: &PortPoints,
    lane: &[F128],
    mirror: &[Vec<MirrorCoefficients>],
) -> Compiled {
    let reads = PortReads::compile(family, points, lane, Some(mirror)).unwrap();
    let fields = family.endpoint(&reads, points, lane).unwrap();
    Compiled { reads, fields }
}

fn compile(family: &PortFamily, points: &PortPoints, lane: &[F128], seed: u128) -> Compiled {
    compile_with(family, points, lane, &mirrors(family, seed))
}

fn random_compile(family: &PortFamily, seed: u128) -> Compiled {
    let points = random_points(family, seed);
    let lane = random_fields(seed + 1)
        .take(family.lane_bits())
        .collect::<Vec<_>>();
    compile(family, &points, &lane, seed)
}

// keep: (e) equal port layouts still require independent and complete mirror draws
#[test]
fn shared_heads_preserve_per_port_certificates() {
    let family = xbigint_family();
    let points = random_points(&family, 17);
    let lane: Vec<_> = random_fields(18).take(family.lane_bits()).collect();
    let mut draws = mirrors(&family, 19);
    let reads = PortReads::compile(&family, &points, &lane, Some(&draws)).unwrap();
    let first = reads.certificate(0).unwrap().constant();
    let second = reads.certificate(1).unwrap().constant();
    assert_ne!(first, second);
    draws.swap(0, 1);
    let swapped = PortReads::compile(&family, &points, &lane, Some(&draws)).unwrap();
    assert_eq!(swapped.certificate(0).unwrap().constant(), second);
    assert_eq!(swapped.certificate(1).unwrap().constant(), first);
    draws[1].clear();
    assert!(PortReads::compile(&family, &points, &lane, Some(&draws)).is_err());
}

// keep: (a) standalone word endpoint honors the supplied bit point and checks its width
#[test]
fn endpoint_uses_supplied_bit_point() {
    let family = xbigint_family();
    let mut points = random_points(&family, 41);
    let lane: Vec<_> = random_fields(42).take(family.lane_bits()).collect();
    let Compiled { reads, fields } = compile(&family, &points, &lane, 43);
    points.r_bit = vec![F128::from_raw(0); 6];
    let actual = family.endpoint(&reads, &points, &lane).unwrap();
    let word = family.word_functionals()[0];
    let actual = find(&actual, Functional::Word(word));
    assert_ne!(actual, find(&fields, Functional::Word(word)));
    let bits = crate::points::equality_table(&points.r_bit).unwrap();
    assert!(matches!(
        &actual.reads[0].weights,
        SegmentWeights::Words { bits: actual, .. } if actual.as_slice() == bits
    ));
    let _ = points.r_bit.pop();
    assert!(matches!(
        family.endpoint(&reads, &points, &lane),
        Err(PortError::Geometry("a bit point of six coordinates"))
    ));
}

type Grammar = Vec<(Vec<Functional>, Vec<(usize, usize)>)>;

fn grammar(fields: &[EndpointField]) -> Grammar {
    fields
        .iter()
        .map(|field| {
            let keys = field.functionals.iter().map(|(key, _)| *key).collect();
            let shape = field
                .reads
                .iter()
                .map(|read| (read.segment, read.weights.values().count()));
            (keys, shape.collect())
        })
        .collect()
}

fn find(fields: &[EndpointField], key: Functional) -> &EndpointField {
    let found = fields
        .iter()
        .find(|field| field.functionals.iter().any(|(other, _)| *other == key));
    found.unwrap()
}

/// The reference base split into the Xbigint affine blocks of 8,
/// 4, 2 and 1 indicators per digit, after the layout's leading columns.
fn xbigint_family() -> PortFamily {
    let base = reference_base();
    let mut sizes = vec![base.chunks()[0].columns.start];
    sizes.extend([8, 4, 2, 1].repeat(5));
    mulmod_family(base, &sizes)
}

// keep: (c) the reference MULMOD base count bounds the sent base fields, each a distinct
// nonconstant linear read in endpoint order
#[test]
fn reference_mulmod_endpoint_sends_at_most_132_fields() {
    let narrow = PointerLayout::affine(20, 10).unwrap();
    for family in [xbigint_family(), mulmod_family(narrow, &[])] {
        let Compiled { fields, .. } = random_compile(&family, 0x1d3f);
        for field in &fields {
            assert!(field
                .reads
                .iter()
                .all(|read| read.weights.values().any(|w| w != F128::from_raw(0))));
        }
        let per_port = |port| {
            let first = |field: &&EndpointField| field.functionals[0].0;
            let on = fields
                .iter()
                .filter(|field| first(field).pointer() == Some(Pointer::Base(port)));
            on.filter(|field| !matches!(first(field), Functional::Padding { .. }))
                .count()
        };
        let counts: Vec<_> = (0..3).map(per_port).collect();
        // Per port: head entries, one D, the bound carries, D̄ per digit, then the
        // address reads: a lone G on the first nonzero addend digit, one G = P field
        // per later digit, b0 per digit and δb where a carry enters.
        let expected = match family.bases[0].chunks().len() {
            5 => 13 + 1 + 5 + 5 + (1 + 1 + 5 + 1),
            _ => 28 + 1 + 10 + 10 + (1 + 3 + 10 + 3),
        };
        assert_eq!(counts, [expected; 3]);
        assert!(family.bases[0].chunks().len() != 5 || counts.iter().sum::<usize>() <= 132);
    }
    let family = xbigint_family();
    let Compiled { fields, .. } = random_compile(&family, 0x1d3f);
    let carry = |kind| Functional::Carry {
        port: 0,
        chunk: 4,
        kind,
        addend: 15,
    };
    let top = find(&fields, carry(CarryKind::Generate));
    let one = F128::from_raw(1);
    assert_eq!(
        top.functionals,
        [
            (carry(CarryKind::Generate), F128::from_raw(0)),
            (carry(CarryKind::Propagate), one)
        ]
    );
    let bound = Functional::Carry {
        port: 0,
        chunk: 0,
        kind: CarryKind::Generate,
        addend: 3,
    };
    let segments: Vec<_> = find(&fields, bound)
        .reads
        .iter()
        .map(|read| read.segment)
        .collect();
    assert_eq!(segments, [5, 6]);
    // Four radix-32 digits over the same 20 bits: the radix-16 count with four chunks,
    // and the top digit's G and P share one field.
    let wide = mulmod_family(
        PointerLayout::affine_digits([5; 4].into_iter()).unwrap(),
        &[],
    );
    let Compiled { fields: wide, .. } = random_compile(&wide, 0x1d40);
    let on_base = wide.iter().filter(|field| {
        let first = field.functionals[0].0;
        first.pointer() == Some(Pointer::Base(0)) && !matches!(first, Functional::Padding { .. })
    });
    assert_eq!(on_base.count(), 10 + 1 + 4 + 4 + (1 + 1 + 4 + 1));
    let carry = |kind| Functional::Carry {
        port: 0,
        chunk: 3,
        kind,
        addend: 31,
    };
    let top = find(&wide, carry(CarryKind::Generate));
    assert_eq!(
        top.functionals,
        [
            (carry(CarryKind::Generate), F128::from_raw(0)),
            (carry(CarryKind::Propagate), one)
        ]
    );
    for (partition, writer, width) in [
        (KeccakPartition::Short, 2, 4),
        (KeccakPartition::Sponge, 0, 25),
    ] {
        let family = keccak_family(&partition.flavours());
        let Compiled { fields, .. } = random_compile(&family, 0x3b29);
        let words = fields.iter().filter_map(|field| {
            let Functional::Word(form) = field.functionals[0].0 else {
                return None;
            };
            Some((form.source, form.first, form.words))
        });
        assert_eq!(
            words.collect::<Vec<_>>(),
            [(WordSource::Increment(writer), 0, width)]
        );
        let flags = fields.iter().filter_map(|field| {
            let Functional::Flag(flag) = field.functionals[0].0 else {
                return None;
            };
            Some(flag)
        });
        assert_eq!(flags.collect::<Vec<_>>(), [0, 1]);
    }
    let keys = |fields: &[EndpointField]| -> Vec<Functional> {
        fields
            .iter()
            .flat_map(|field| field.functionals.iter().map(|(key, _)| *key))
            .collect()
    };
    let address_ports = |fields: &[EndpointField]| {
        let mut ports: Vec<_> = keys(fields)
            .into_iter()
            .filter_map(|key| {
                let Functional::Address { port, .. } = key else {
                    return None;
                };
                Some(port)
            })
            .collect();
        ports.dedup();
        ports
    };
    let Compiled { fields, .. } = random_compile(&keccak_family(&[KeccakCall::KeccakF]), 0x3b2a);
    assert_eq!(address_ports(&fields), [0]);
    let single = mulmod_family(PointerLayout::affine_digits([4].into_iter()).unwrap(), &[]);
    let Compiled { reads, fields } = random_compile(&single, 0x5e17);
    let heads: Vec<_> = keys(&fields)
        .into_iter()
        .filter_map(|key| {
            let Functional::Head { port: 0, entry } = key else {
                return None;
            };
            let kept = reads.entry(0, entry).unwrap();
            Some((kept.incoming, kept.outgoing))
        })
        .collect();
    assert_eq!(heads, [(0, 0)]);
    let bound = Functional::Carry {
        port: 0,
        chunk: 0,
        kind: CarryKind::Generate,
        addend: 3,
    };
    assert_eq!(find(&fields, bound).functionals[0].0, bound);
    // Twelve chunks end in four one-bit digits, where a carry flips the bit
    // whatever the digit. Only the direct head remains.
    let twelve = mulmod_family(PointerLayout::affine(20, 12).unwrap(), &[]);
    let points = random_points(&twelve, 0x2c4d);
    let lane = random_fields(0x2c4e)
        .take(twelve.lane_bits())
        .collect::<Vec<_>>();
    let Compiled { reads, fields } = compile(&twelve, &points, &lane, 0x2c4f);
    let (keys, address) = (keys(&fields), reads.address(0).unwrap());
    for chunk in 8..12 {
        let bits = twelve.bases[0].chunks()[chunk].bits.clone();
        assert_eq!(bits.len(), 1);
        assert!(address.digits()[chunk].word_delta.is_some());
        assert!(!keys.contains(&Functional::Address {
            port: 0,
            chunk,
            delta: true
        }));
        let entry = reads
            .head(0)
            .unwrap()
            .direct_reads()
            .nth(chunk)
            .unwrap()
            .unwrap();
        let (direct, mirror) = (
            Functional::Head { port: 0, entry },
            Functional::Mirror { port: 0, chunk },
        );
        assert!(!keys.contains(&mirror));
        assert!(reads.read(&twelve, mirror).is_err());
        let (_, constant) = find(&fields, direct)
            .functionals
            .iter()
            .find(|(key, _)| *key == direct)
            .unwrap();
        assert_eq!(*constant, eq_index(&points.a_ram[bits], 0).unwrap());
    }
}

// keep: (d) the wire grammar is fixed by public geometry, not by challenge values or zeros
#[test]
fn endpoint_functionals_depend_only_on_public_geometry() {
    let family = mulmod_family(reference_base(), &[9]);
    let random = random_compile(&family, 0x2e41);
    let zero = PortPoints {
        straddle: None,
        a_ram: vec![F128::from_raw(0); family.ram.log_K_ram()],
        r_bit: vec![F128::from_raw(0); 6],
        r_4: vec![F128::from_raw(0); family.cycle.bits()],
        r_5: vec![F128::from_raw(0); family.cycle.bits()],
        r_3: None,
    };
    let zeros = compile(
        &family,
        &zero,
        &vec![F128::from_raw(0); family.lane_bits()],
        7,
    );
    assert_eq!(grammar(&random.fields), grammar(&zeros.fields));
    let groups = family.grouped(&zeros.reads.plan).unwrap();
    let points = random_points(&family, 0x9c07);
    let lane = random_fields(0x9c08)
        .take(family.lane_bits())
        .collect::<Vec<_>>();
    let mirror = mirrors(&family, 0x9c07);
    let reads = PortReads::compile(&family, &points, &lane, Some(&mirror)).unwrap();
    let other = family.endpoint_with_groups(&reads, Some(&groups)).unwrap();
    assert_eq!(grammar(&random.fields), grammar(&other));
    assert_eq!(other, family.endpoint(&reads, &points, &lane).unwrap());
}

// keep: (d) one column read at r_4 and r_5 is two sent fields even when the points coincide
#[test]
fn same_column_at_two_points_sends_two_functionals() {
    let family = mulmod_family(reference_base(), &[]);
    let mut points = random_points(&family, 0x4b11);
    points.r_5 = points.r_4.clone();
    let lane = random_fields(3)
        .take(family.lane_bits())
        .collect::<Vec<_>>();
    let Compiled { fields, .. } = compile(&family, &points, &lane, 5);
    for chunk in 0..family.cycle.chunks().len() {
        let position = |point| {
            let key = Functional::Cycle { point, chunk };
            fields
                .iter()
                .position(|field| field.functionals == [(key, field.functionals[0].1)])
        };
        let (read, value) = (
            position(CyclePoint::Read).unwrap(),
            position(CyclePoint::Value).unwrap(),
        );
        assert!(read < value);
        assert_eq!(fields[read].reads, fields[value].reads);
    }
}

// keep: (d) D of a lane-free chunk is its 0→0 head entry, sent once with eq(r_i, 0) as its constant; a lane-bearing chunk sends its own D
#[test]
fn direct_read_aliases_the_unshifted_zero_entry_once() {
    let narrow = PointerLayout::affine(20, 10).unwrap();
    for family in [
        mulmod_family(reference_base(), &[]),
        mulmod_family(narrow, &[]),
    ] {
        let points = random_points(&family, 0x6a2d);
        let lane = random_fields(0x6a2e)
            .take(family.lane_bits())
            .collect::<Vec<_>>();
        let Compiled { reads, fields } = compile(&family, &points, &lane, 0x6a2d);
        let keys: Vec<_> = fields
            .iter()
            .flat_map(|field| field.functionals.iter().map(|(key, _)| *key))
            .collect();
        for port in 0..3 {
            let head = reads.head(port).unwrap();
            for (chunk, alias) in head.direct_reads().enumerate() {
                let direct = Functional::Direct { port, chunk };
                match alias {
                    Some(entry) => {
                        let head = Functional::Head { port, entry };
                        assert_eq!(keys.iter().filter(|&&key| key == head).count(), 1);
                        assert!(!keys.contains(&direct));
                        let bits = family.bases[port].chunks()[chunk].bits.clone();
                        let constant = eq_index(&points.a_ram[bits], 0).unwrap();
                        assert_eq!(find(&fields, head).functionals, [(head, constant)]);
                    }
                    None => assert!(keys.contains(&direct)),
                }
            }
            assert_eq!(head.direct_reads().filter(Option::is_none).count(), 1);
        }
    }
}

// keep: (d) a functional spanning segments is one read per participating segment, in segment order, and G_π reads its padding segments as one field
#[test]
fn multi_segment_functional_is_one_read_per_segment_in_order() {
    let family = mulmod_family(reference_base(), &[9]);
    let Compiled { reads, fields } = random_compile(&family, 0x7c35);
    let aux: Vec<F128> = random_fields(0x11)
        .take(family.bases[0].aux_columns())
        .collect();
    let value = |field: &EndpointField, blocks: &[PointerSegment], aux: &[F128]| {
        let linear = field.reads.iter().map(|read| {
            let block = blocks
                .iter()
                .find(|block| block.segment == read.segment)
                .unwrap();
            let weights = read.weights.values().zip(&aux[block.columns.clone()]);
            weights.map(|(weight, value)| weight * *value).sum::<F128>()
        });
        linear.sum::<F128>() + field.functionals[0].1
    };
    let mirror = Functional::Mirror { port: 0, chunk: 0 };
    let sent = find(&fields, mirror);
    let segments: Vec<_> = sent.reads.iter().map(|read| read.segment).collect();
    assert_eq!(segments, [2, 3]);
    let read = reads.read(&family, mirror).unwrap().unwrap();
    assert_eq!(
        value(sent, &family.segments.bases[0].blocks, &aux),
        read.evaluate(&aux).unwrap()
    );
    let one_segment = find(&fields, Functional::Mirror { port: 0, chunk: 1 });
    assert_eq!(one_segment.reads.len(), 1);
    // A full-digit base split after its fourth chunk, at base zero, with β″ = 1 on the last chunk only.
    let full = PointerLayout::balanced(20, 5).unwrap();
    let split = full.chunks()[4].columns.start;
    let family = mulmod_family(full, &[split]);
    let points = random_points(&family, 0x7c36);
    let lane = random_fields(0x7c37)
        .take(family.lane_bits())
        .collect::<Vec<_>>();
    let mut mirror = mirrors(&family, 0x7c38);
    for coefficients in &mut mirror {
        for (chunk, coefficient) in coefficients.iter_mut().enumerate() {
            coefficient.padding = F128::from_raw(u128::from(chunk == 4));
        }
    }
    let Compiled { fields, .. } = compile_with(&family, &points, &lane, &mirror);
    let zero = family.bases[0].encode(0).unwrap();
    let padding = find(&fields, Functional::Padding { port: 0 });
    assert_eq!(
        value(padding, &family.segments.bases[0].blocks, &zero),
        F128::from_raw(0)
    );
    let segments: Vec<_> = padding.reads.iter().map(|read| read.segment).collect();
    assert_eq!(segments, family.padding_segments(0));
    assert_eq!(segments.len(), 2);
}

// keep: (d) packed blocks crossing digits give the same reads in any storage order
#[test]
fn packed_affine_blocks_match_reordered_segments() {
    for start in [0, 3] {
        let mut family = mulmod_family(reference_base(), &[]);
        for (port, base) in family.segments.bases.iter_mut().enumerate() {
            base.chunks = (0..5)
                .map(|i| start + i * 15..start + (i + 1) * 15)
                .collect();
            base.blocks = blocks(2 + 5 * port, &[1, 16, 32, 25], 75);
            for block in &mut base.blocks {
                block.columns.start += start;
                block.columns.end += start;
            }
        }
        family.check().unwrap();
        let packed = random_compile(&family, 0x37d9).fields;
        for base in &mut family.segments.bases {
            base.blocks.reverse();
        }
        family.check().unwrap();
        assert_eq!(packed, random_compile(&family, 0x37d9).fields);
    }
}

// keep: (d) each port sends one G_π field reading every padding segment of its base in order, and none without one
#[test]
fn port_padding_is_one_field_per_base_over_its_span_segments() {
    let family = mulmod_family(reference_base(), &[9]);
    let Compiled { reads, fields } = random_compile(&family, 0x8d41);
    let padding: Vec<_> = (family.fields(&reads).unwrap().into_iter())
        .filter(|keys| {
            keys.iter()
                .any(|key| matches!(key, Functional::Padding { .. }))
        })
        .collect();
    let ports = (0..3).map(|port| vec![Functional::Padding { port }]);
    assert_eq!(padding, ports.collect::<Vec<_>>());
    for (port, expected) in [[2, 3], [4, 5], [6, 7]].into_iter().enumerate() {
        assert_eq!(family.padding_segments(port), expected);
        let segments = find(&fields, Functional::Padding { port })
            .reads
            .iter()
            .map(|read| read.segment);
        assert_eq!(segments.collect::<Vec<_>>(), expected);
    }
}

// keep: (c) the G_π field is linear: its read equals the sum of its per-segment padding pieces
#[test]
fn port_padding_field_equals_the_sum_of_span_pieces() {
    let family = mulmod_family(reference_base(), &[9]);
    let Compiled { reads, fields } = random_compile(&family, 0x8d43);
    let (layout, base) = (&family.bases[0], &family.segments.bases[0]);
    let aux: Vec<F128> = random_fields(0x8d44).take(layout.aux_columns()).collect();
    let field = find(&fields, Functional::Padding { port: 0 });
    let sent = field.reads.iter().map(|read| {
        let block = base
            .blocks
            .iter()
            .find(|block| block.segment == read.segment)
            .unwrap();
        read.weights
            .values()
            .zip(&aux[block.columns.clone()])
            .map(|(weight, value)| weight * *value)
            .sum::<F128>()
    });
    let sent = sent.sum::<F128>() + field.functionals[0].1;
    let certificate = reads.certificate(0).unwrap();
    let pieces = family.padding_segments(0).into_iter().map(|segment| {
        let block = base
            .blocks
            .iter()
            .find(|block| block.segment == segment)
            .unwrap();
        let holds = |column| {
            base.committed_column(layout, column)
                .is_some_and(|column| block.columns.contains(&column))
        };
        certificate
            .padding_piece(layout, holds)
            .unwrap()
            .evaluate(&aux)
            .unwrap()
    });
    let sum = pieces.sum::<F128>();
    assert_ne!(sum, F128::from_raw(0));
    assert_eq!(sent, sum);
}

// keep: (d) cycle reads land at the descriptor's chunk origins: the 22-bit Keccak pointer reads its two middle digits from the halves of one 32-column segment, and a packed affine pointer reads every digit from one segment
#[test]
fn cycle_digits_read_their_descriptor_columns() {
    let keccak = KeccakPointerLayout::new(22).unwrap();
    let packed = PointerLayout::affine_digits([5, 5, 4, 4, 4].into_iter()).unwrap();
    let descriptor = PointerSegments {
        chunks: keccak
            .chunks()
            .iter()
            .map(|chunk| chunk.columns.clone())
            .collect(),
        blocks: (keccak.blocks().iter().cloned().enumerate())
            .map(|(index, columns)| PointerSegment {
                segment: 5 + index,
                columns,
            })
            .collect(),
    };
    let sparse = PointerSegments {
        chunks: vec![64..95, 0..31, 112..127, 48..63, 32..47],
        blocks: vec![PointerSegment {
            segment: 5,
            columns: 0..packed.aux_columns(),
        }],
    };
    let cases = [
        (PointerLayout::new(22).unwrap(), descriptor),
        (packed, sparse),
    ];
    for (case, (cycle, coordinates)) in cases.into_iter().enumerate() {
        let fixture = keccak_family(&KeccakPartition::Sponge.flavours());
        let words = fixture.segments.words.len();
        let mut segments = PortSegments {
            cycle: coordinates.clone(),
            ..fixture.segments.clone()
        };
        for (port, base) in segments.bases.iter_mut().enumerate() {
            base.blocks[0].segment = words + 4 + port;
        }
        let (lowering, bases, ram) = (
            fixture.lowering.clone(),
            fixture.bases.clone(),
            fixture.ram.clone(),
        );
        let family =
            PortFamily::new(lowering, 9, Selector::Flags, cycle, bases, ram, segments).unwrap();
        let Compiled { reads, fields } = random_compile(&family, 0x5e11);
        for point in [CyclePoint::Read, CyclePoint::Value] {
            for (chunk, origin) in coordinates.chunks.iter().enumerate() {
                let block = coordinates
                    .blocks
                    .iter()
                    .find(|block| block.columns.contains(&origin.start))
                    .unwrap();
                let key = Functional::Cycle { point, chunk };
                let sent = &find(&fields, key).reads;
                assert_eq!(
                    sent.iter().map(|read| read.segment).collect::<Vec<_>>(),
                    [block.segment]
                );
                let read = reads.read(&family, key).unwrap().unwrap();
                let layout = &family.cycle.chunks()[chunk].columns;
                let expected =
                    block
                        .columns
                        .clone()
                        .map(|column| match column.checked_sub(origin.start) {
                            Some(digit) if digit < origin.len() => {
                                read.weights()[layout.start + digit]
                            }
                            _ => F128::from_raw(0),
                        });
                assert_eq!(
                    sent[0].weights.values().collect::<Vec<_>>(),
                    expected.collect::<Vec<_>>()
                );
            }
        }
        if case == 0 {
            let middle = &keccak.blocks()[1];
            let origins: Vec<_> = (2..4)
                .map(|chunk| keccak.chunks()[chunk].columns.start - middle.start)
                .collect();
            assert_eq!((middle.len(), origins), (32, vec![0, 16]));
            assert_eq!(keccak.chunks()[2].bits, family.cycle.chunks()[2].bits);
        }
    }
}
