#![expect(clippy::unwrap_used, reason = "fixtures assert successful preparation")]

#[path = "records_tests/decoder.rs"]
mod decoder;
#[path = "records_tests/packet.rs"]
mod packet;

use packet::{logical_row, shared_ranks, unpack_bits};

use super::{
    CompactClassInput, CompactError, PayloadLayout, Prepared, CLASS_WORDS, DUMMY_WORDS,
    EQUATION_WORDS,
};
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_integer::Modulus;
use binary_jolt_prover::bitz::{piop::Witness, witness::packed_bits};
use binary_jolt_verifier::bitz::piop::{IntegerLayout, LayoutError, RecordCounts};

#[test]
fn ingress_bytes_follow_independent_catalog_widths() {
    let catalog = include_str!("../../../../binary-jolt-arith/src/integer/tests/m_catalog.json");
    let widths: Vec<_> = MOpcode::ALL
        .iter()
        .map(|opcode| {
            let name = format!("[\"{opcode:?}\",");
            catalog
                .lines()
                .find(|line| line.contains(&name))
                .unwrap()
                .split(',')
                .nth(2)
                .unwrap()
                .trim()
                .parse::<usize>()
                .unwrap()
        })
        .collect();
    assert_eq!(widths.len(), MOpcode::ALL.len());
    Modulus::new((1 << 118) - 5)
        .unwrap()
        .with_proof_prime(|fq| {
            for population in [1usize, 3, 5] {
                let logical: Vec<Vec<u8>> = widths
                    .iter()
                    .enumerate()
                    .map(|(opcode, &bits)| {
                        (0..population)
                            .flat_map(|row| {
                                let mut bytes: Vec<_> = (0..bits.div_ceil(8))
                                    .map(|byte| (opcode * 17 + row * 13 + byte) as u8)
                                    .collect();
                                if bits % 8 != 0 {
                                    *bytes.last_mut().unwrap() &= (1 << (bits % 8)) - 1;
                                }
                                bytes
                            })
                            .collect()
                    })
                    .collect();
                let cycles: Vec<_> = (0..population as u32).map(|n| 2 * n + 1).collect();
                let inputs: Vec<_> = MOpcode::ALL
                    .iter()
                    .enumerate()
                    .map(|(opcode, &kind)| CompactClassInput {
                        opcode: kind,
                        logical: &logical[opcode],
                        cycles: &cycles,
                    })
                    .collect();
                let layout = IntegerLayout::new(&[population as u64; 13]).unwrap();
                let prepared = Prepared::new(&fq, 32, &layout, &inputs).unwrap();
                let mut previous_end = 0;
                for (index, (opcode, _)) in layout.m_blocks().enumerate() {
                    let descriptor =
                        &prepared.classes[index * CLASS_WORDS..(index + 1) * CLASS_WORDS];
                    let offset = descriptor[0] as usize;
                    let pointers = descriptor[1] as usize;
                    assert_eq!(offset % 16, 0);
                    assert_eq!(pointers % 4, 0);
                    assert!(offset >= previous_end);
                    let bytes = &logical[opcode as usize];
                    assert_eq!(&prepared.payload[offset..offset + bytes.len()], bytes);
                    assert_eq!(descriptor[4], widths[opcode as usize] as u64);
                    assert_eq!(descriptor[5], widths[opcode as usize].div_ceil(8) as u64);
                    let mut seen = 0;
                    for (i, block) in layout
                        .blocks()
                        .iter()
                        .enumerate()
                        .filter(|(_, b)| b.opcode() == Some(opcode))
                    {
                        let span = &prepared.classes[i * CLASS_WORDS..][..CLASS_WORDS];
                        assert_eq!(
                            span[0] as usize,
                            offset + seen * widths[opcode as usize].div_ceil(8)
                        );
                        assert_eq!(span[1] as usize, pointers + seen * 4);
                        assert_eq!(span[2], block.records);
                        assert_eq!(span[3], 1 << block.log_capacity);
                        seen += block.records as usize;
                    }
                    assert_eq!(seen, population);
                    let expected: Vec<_> = cycles.iter().flat_map(|n| n.to_le_bytes()).collect();
                    assert_eq!(
                        &prepared.payload[pointers..pointers + expected.len()],
                        expected
                    );
                    previous_end = pointers + expected.len();
                }
                assert_eq!(prepared.payload.len() % 16, 0);
                let payload_bytes =
                    population * widths.iter().map(|n| n.div_ceil(8) + 4).sum::<usize>();
                assert!(prepared.payload.len() >= payload_bytes);
                assert!(prepared.payload.len() - payload_bytes <= 13 * 18 + 15);
            }
        });
}

#[test]
fn ingress_rejects_count_pointer_and_padding_faults() {
    let opcode = MOpcode::DIVU;
    let logical = [0; 33];
    let cycles = [8];
    let layout =
        IntegerLayout::new(&std::array::from_fn(|i| u64::from(i == opcode as usize))).unwrap();
    let input = CompactClassInput {
        opcode,
        logical: &logical,
        cycles: &cycles,
    };
    Modulus::new((1 << 118) - 5)
        .unwrap()
        .with_proof_prime(|fq| {
            assert!(matches!(
                Prepared::new(&fq, 8, &layout, &[input]),
                Err(CompactError::Pointer { .. })
            ));
            assert!(matches!(
                Prepared::new(&fq, u64::MAX, &layout, &[input]),
                Err(CompactError::TraceDomain)
            ));
            assert!(matches!(
                Prepared::new(&fq, 8, &layout, &[]),
                Err(CompactError::Shape)
            ));
            let mut high = logical;
            high[32] = 2;
            assert!(matches!(
                Prepared::new(
                    &fq,
                    16,
                    &layout,
                    &[CompactClassInput {
                        logical: &high,
                        ..input
                    }]
                ),
                Err(CompactError::Shape)
            ));
            assert!(matches!(
                Prepared::new(
                    &fq,
                    16,
                    &layout,
                    &[CompactClassInput {
                        logical: &logical[..32],
                        ..input
                    }]
                ),
                Err(CompactError::Shape)
            ));
            assert!(Prepared::new(&fq, 16, &layout, &[input]).is_ok());
        });
}

// keep: (c) each bank's largest bind writes disjoint ranges, including dummy triples.
#[test]
fn fold_banks_write_disjoint_ranges() {
    Modulus::new((1 << 118) - 5)
        .unwrap()
        .with_proof_prime(|fq| {
            for records in [1_usize, 2, 3, 5, 257] {
                let logical = vec![0; records * 33];
                let cycles = vec![0; records];
                let layout = IntegerLayout::new(&std::array::from_fn(|i| {
                    if i == MOpcode::DIV as usize {
                        records as u64
                    } else {
                        0
                    }
                }))
                .unwrap();
                let prepared = Prepared::new(
                    &fq,
                    1,
                    &layout,
                    &[CompactClassInput {
                        opcode: MOpcode::DIV,
                        logical: &logical,
                        cycles: &cycles,
                    }],
                )
                .unwrap();
                for (bank, words) in prepared.bank_words.into_iter().enumerate() {
                    let first_write = 2 - bank;
                    if layout.log_slots() < first_write {
                        assert_eq!(words, 0);
                        continue;
                    }
                    let (equations, tail) = prepared.equations.as_chunks::<EQUATION_WORDS>();
                    assert_eq!(tail, [0u64; 0]);
                    let mut equations = equations.iter();
                    let mut writes = Vec::new();
                    for span in layout.blocks() {
                        for _ in span.kind.equations() {
                            let base = equations.next().unwrap()[1 + bank] as usize;
                            let dummy =
                                base + 3 * (span.records as usize).div_ceil(1 << first_write);
                            writes.extend([base..dummy, dummy..dummy + 3]);
                        }
                    }
                    assert!(equations.next().is_none());
                    writes.sort_unstable_by_key(|range| range.start);
                    assert!(writes.windows(2).all(|pair| pair[0].end <= pair[1].start));
                    assert!(writes.iter().all(|range| range.end <= words));
                }
            }
        });
}

fn check_packet(
    layout: &IntegerLayout,
    witness: &Witness,
    inputs: &[CompactClassInput<'_>],
    packet: &Prepared<Vec<u8>>,
) {
    let mut expected = Vec::new();
    for (opcode, _) in layout.m_blocks() {
        let input = inputs.iter().find(|input| input.opcode == opcode).unwrap();
        expected.extend_from_slice(input.logical);
        expected.resize(expected.len().next_multiple_of(4), 0);
        expected.extend(input.cycles.iter().flat_map(|cycle| cycle.to_le_bytes()));
        expected.resize(expected.len().next_multiple_of(16), 0);
    }
    assert_eq!(packet.payload, expected);
    assert_eq!(
        unpack_bits(
            &packet.payload,
            &packet.classes,
            &packet.rectangles,
            layout.log_bits()
        ),
        packed_bits(layout, witness).unwrap()
    );

    let ranks = shared_ranks(&witness.counts());
    let mut inverse = witness
        .records
        .each_ref()
        .map(|records| vec![None; records.len()]);
    let shared = layout.shared_width().is_some();
    for (index, slice) in packet.layout.classes.iter().enumerate() {
        let opcode = slice.block.opcode().unwrap();
        let input = inputs.iter().find(|input| input.opcode == opcode).unwrap();
        let start = index * CLASS_WORDS;
        let descriptor = &packet.classes[start..start + CLASS_WORDS];
        let dummy = logical_row(opcode, &opcode.encode(0, 0));
        assert!(descriptor[6].is_multiple_of(8));
        let offset = descriptor[6] as usize / 8;
        let bytes: Vec<_> = packet.classes[offset..offset + DUMMY_WORDS]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        assert_eq!(&bytes[..dummy.len()], dummy);
        assert!(bytes[dummy.len()..].iter().all(|&b| b == 0));
        assert_eq!(descriptor[2], slice.block.records);
        assert_eq!(descriptor[3], descriptor[2].next_power_of_two());
        assert_eq!(descriptor[4], u64::from(opcode.class().logical_bits()));
        assert_eq!(descriptor[5], dummy.len() as u64);
        assert!(descriptor[1].is_multiple_of(4));
        if slice.first == 0 {
            assert!(descriptor[0].is_multiple_of(16));
        }
        for j in 0..descriptor[2] as usize {
            let local = slice.first as usize + j;
            let ptr = descriptor[1] as usize + 4 * j;
            assert_eq!(
                &packet.payload[ptr..ptr + 4],
                input.cycles[local].to_le_bytes()
            );
            if shared {
                let global = descriptor[9] as usize + j;
                assert_eq!(ranks[global], (opcode, local));
                assert!(inverse[opcode as usize][local].replace(global).is_none());
            }
        }
    }
    if shared {
        for (global, &(opcode, local)) in ranks.iter().enumerate() {
            assert_eq!(inverse[opcode as usize][local], Some(global));
        }
    }
}

// keep: (c) compact offsets must preserve cycle order, dummy rows and the dyadic P1 permutation.
#[test]
fn compact_packets_match_both_cpu_layouts() {
    let empty = RecordCounts::default();
    assert!(matches!(
        IntegerLayout::new(&empty),
        Err(LayoutError::Empty)
    ));
    assert_eq!(shared_ranks(&empty), Vec::<(MOpcode, usize)>::new());
    let absent = PayloadLayout::from_counts(std::iter::empty()).unwrap();
    assert_eq!(absent.pack(1, &[]).unwrap(), Vec::<u8>::new());

    let singletons = MOpcode::ALL.map(|op| std::array::from_fn(|i| u64::from(i == op as usize)));
    let mixed = [1, 2, 3, 5, 7, 9, 11, 13, 15, 17, 31, 33, 257];
    Modulus::new((1 << 118) - 5)
        .unwrap()
        .with_proof_prime(|fq| {
            for counts in singletons.into_iter().chain([mixed]) {
                let mut witness = Witness::default();
                let mut inputs = Vec::new();
                for (opcode, count) in MOpcode::ALL.into_iter().zip(counts).rev() {
                    if count == 0 {
                        continue;
                    }
                    let records = &mut witness.records[opcode as usize];
                    records.extend((0..count).map(|rank| {
                        let word = 0xfedc_ba98_7654_3210_u64.wrapping_add(rank);
                        opcode.encode(word, rank * 19)
                    }));
                    let logical: Vec<_> = records
                        .iter()
                        .flat_map(|row| logical_row(opcode, row))
                        .collect();
                    let cycles: Vec<_> = (0..count)
                        .map(|rank| rank as u32 * 16 + opcode as u32)
                        .collect();
                    inputs.push((opcode, logical, cycles));
                }
                let inputs: Vec<_> = inputs
                    .iter()
                    .map(|(opcode, logical, cycles)| CompactClassInput {
                        opcode: *opcode,
                        logical,
                        cycles,
                    })
                    .collect();
                let log_rows = counts.iter().sum::<u64>().next_power_of_two().ilog2() as u8;
                let width = inputs
                    .iter()
                    .map(|input| input.opcode.class().logical_bits())
                    .max()
                    .unwrap();
                let shared = IntegerLayout::from_shared(
                    &counts,
                    log_rows,
                    width.next_power_of_two().ilog2() as u8,
                )
                .unwrap();
                for layout in [IntegerLayout::new(&counts).unwrap(), shared] {
                    let packet = Prepared::new(&fq, 1 << 13, &layout, &inputs).unwrap();
                    check_packet(&layout, &witness, &inputs, &packet);
                }
            }
        });
}
