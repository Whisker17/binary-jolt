use super::{BinaryRecordShape, PointerLayout};
use crate::key::FamilyEntry;
use crate::statement::FamilyDescriptor;
use binary_jolt_arith::{Addon, Configuration, Layout};
use jolt_field::{One, Zero, F128};

/// The record's canonical groups, one dense column vector per group.
fn encode(shape: &BinaryRecordShape, cycle: u64, words: &[u64]) -> Vec<Vec<F128>> {
    let widths = shape.group_widths();
    let mut groups: Vec<_> = widths
        .iter()
        .map(|&width| vec![F128::zero(); width])
        .collect();
    shape
        .encode_record_into(cycle, words, |group, column| {
            groups[group][column] = F128::one();
            Ok(())
        })
        .unwrap();
    groups
}

// keep: (e) the codec refuses Keccak record domains below its floor
#[test]
fn empty_keccak_has_no_segments_and_the_codec_enforces_the_nine_bit_floor() {
    let configuration = Configuration::RV64I.with(Addon::Xkeccak);
    let layout = Layout::new_with_configuration(20, 20, 0, configuration).unwrap();
    let families = FamilyEntry::of(configuration);
    assert!(!families[0].admits(9));
    assert!(families[0].admits(10));
    let empty = FamilyDescriptor::new(&layout, 22, &families, &[0, 0]).unwrap();
    assert_eq!(empty.keccak_ports(), []);
    assert_eq!(empty.placement().rects(), []);
    assert_eq!(empty.layout(), &layout);
    assert_eq!(empty.words(), [1, 2, 32, 0, 0, 22, 0, 0]);
}

// keep: (d) encoded record bits occupy the specified columns
#[test]
fn binary_words_and_zero_digit_have_the_specified_columns() {
    let pointer = PointerLayout::balanced(6, 2).unwrap();
    let cl = BinaryRecordShape::new(4, 0, pointer.clone()).unwrap();
    let gf = BinaryRecordShape::new(1, 0, pointer).unwrap();
    assert_eq!(cl.group_widths(), vec![64, 16]);
    assert_eq!(gf.group_widths(), vec![64, 16]);
    assert_eq!(cl.segments(), vec![6, 4]);
    assert_eq!(gf.segments(), vec![6, 4]);
    let cl = encode(&cl, 0, &[1]);
    let gf = encode(&gf, 0, &[64]);
    for (bits, expected) in [
        (&cl[0], vec![0]),
        (&gf[0], vec![6]),
        (&gf[1], vec![0, 8]),
        (&cl[1], vec![0, 8]),
    ] {
        let ones = bits
            .iter()
            .enumerate()
            .filter_map(|(i, &bit)| {
                assert!(bit == F128::zero() || bit == F128::one());
                (bit == F128::one()).then_some(i)
            })
            .collect::<Vec<_>>();
        assert_eq!(ones, expected);
    }
}

// keep: (c) planned affine reads agree with dense contractions in both modes
#[test]
fn planned_binary_maps_bind_nonboolean_affine_reads_in_both_modes() {
    use crate::points;
    use crate::stages::link::binary::gf::reads as pointer_reads;
    use crate::stages::link::pointer::MirrorCoefficients;
    use binary_jolt_arith::family::planner::{compile, Mode, PointerKind, Shape};
    use binary_jolt_arith::family::segments::Placement;
    for kind in [1, 4] {
        for mode in [Mode::Natural, Mode::Compact] {
            let model = Shape {
                trace_bits: 6,
                bytecode_bits: 6,
                ram_bits: 6,
                families: vec![(
                    if kind == 1 {
                        PointerKind::F128
                    } else {
                        PointerKind::Carryless
                    },
                    1,
                )],
                fixed: Vec::new(),
            };
            let plan = compile(&model, 2, 2, &[(2, mode)]).unwrap();
            let shape = BinaryRecordShape::from_choice(kind, 1, 6, &plan.choices[0]).unwrap();
            let placement = Placement::for_plan(&model, &plan).unwrap();
            let owner = &shape;
            let sources = shape
                .physical_group_widths()
                .into_iter()
                .enumerate()
                .flat_map(|(tile, width)| {
                    (0..width).filter_map(move |column| owner.physical_source(tile, column))
                })
                .collect::<Vec<_>>();
            let mut unique = sources.clone();
            unique.sort_unstable();
            unique.dedup();
            assert_eq!(unique.len(), sources.len());
            let mut expected = (0..BinaryRecordShape::AUX_GROUP)
                .flat_map(|group| {
                    (0..shape.group_widths()[group]).map(move |column| (group, column))
                })
                .collect::<Vec<_>>();
            expected.extend((0..14).map(|column| (BinaryRecordShape::AUX_GROUP, column)));
            expected.sort_unstable();
            assert_eq!(unique, expected);
            let draw = vec![
                MirrorCoefficients {
                    mirror: Some(F128::from_raw(7)),
                    padding: F128::from_raw(13),
                };
                2
            ];
            let bit = (0..6).map(|i| F128::from_raw(19 + i)).collect::<Vec<_>>();
            let cycle = (0..6).map(|i| F128::from_raw(37 + i)).collect::<Vec<_>>();
            let endpoint = vec![F128::from_raw(53); shape.rounds()];
            let value_cycle = (0..6).map(|i| F128::from_raw(71 + i)).collect::<Vec<_>>();
            let (reads, _) = pointer_reads(&shape, (&bit, &cycle, &value_cycle), draw).unwrap();
            let logical = (0..2)
                .map(|call| encode(&shape, 7 * call, &[64]))
                .collect::<Vec<_>>();
            let physical = logical
                .iter()
                .map(|groups| shape.physical_groups(groups).unwrap())
                .collect::<Vec<_>>();
            let outputs = reads
                .iter()
                .map(|read| {
                    (0..2)
                        .map(|call| {
                            points::eq_index(&endpoint, call).unwrap()
                                * read.evaluate(&logical[call][read.group]).unwrap()
                        })
                        .sum()
                })
                .collect::<Vec<F128>>();
            let claims = shape
                .read_claims(placement.rects(), &endpoint, reads.clone(), &outputs, false)
                .unwrap();
            for claim in claims {
                claim.check(placement.log_rows()).unwrap();
                let mut actual = F128::zero();
                for (tile, &rect) in placement.rects().iter().enumerate() {
                    for (call, record) in physical.iter().enumerate() {
                        for (column, &value) in record[tile].iter().enumerate() {
                            let (column, row) =
                                rect.cell((column + call * record[tile].len()) as u64);
                            actual += claim.lifted_at_cell(column, row) * value;
                        }
                    }
                }
                assert_eq!(actual, claim.value, "kind={kind} mode={mode:?}");
            }
        }
    }
}

// keep: (c) compact read plans are value-independent and preserve cross-block targets
#[test]
fn large_compact_binary_reads_preserve_both_table_halves_and_cross_block_targets() {
    use crate::stages::link::binary::gf::reads as pointer_reads;
    use crate::stages::link::pointer::MirrorCoefficients;
    use crate::stages::reduce::cycles::family::{FamilyMember, Window};
    use binary_jolt_arith::family::planner::{compile, Mode, PointerKind, Shape};
    use binary_jolt_arith::family::segments::Placement;

    for (kind, pointer_kind) in [(1, PointerKind::F128), (4, PointerKind::Carryless)] {
        let model = Shape {
            trace_bits: 24,
            bytecode_bits: 6,
            ram_bits: 6,
            families: vec![(pointer_kind, 0)],
            fixed: Vec::new(),
        };
        let plan = compile(&model, 2, 2, &[(2, Mode::Compact)]).unwrap();
        let shape = BinaryRecordShape::from_choice(kind, 0, 24, &plan.choices[0]).unwrap();
        let placement = Placement::for_plan(&model, &plan).unwrap();
        assert_eq!(shape.physical_group_widths()[0], 8192);
        let (words, aux) = (64, 8190);
        let mut semantic_columns = (0..words).map(|bit| (0, bit)).collect::<Vec<_>>();
        semantic_columns.extend((0..aux).map(|bit| (1, bit)));
        assert_eq!(semantic_columns.len(), plan.choices[0].useful as usize);
        let mut logical = shape
            .group_widths()
            .into_iter()
            .map(|width| vec![F128::zero(); width])
            .collect::<Vec<_>>();
        for (index, &(group, column)) in semantic_columns.iter().enumerate() {
            logical[group][column] = F128::from_raw(((index ^ (index >> 3)) & 1) as u128);
        }
        let draw = vec![
            MirrorCoefficients {
                mirror: Some(F128::from_raw(19)),
                padding: F128::from_raw(29),
            };
            2
        ];
        let bit = (0..6).map(|i| F128::from_raw(31 + i)).collect::<Vec<_>>();
        let cycle = (0..24).map(|i| F128::from_raw(43 + i)).collect::<Vec<_>>();
        let endpoint = vec![F128::from_raw(79); shape.rounds()];
        let value_cycle = (0..24).map(|i| F128::from_raw(89 + i)).collect::<Vec<_>>();
        let (reads, _) = pointer_reads(&shape, (&bit, &cycle, &value_cycle), draw).unwrap();
        let outputs = reads
            .iter()
            .map(|read| read.evaluate(&logical[read.group]).unwrap())
            .collect::<Vec<_>>();
        let claims = shape
            .read_claims(placement.rects(), &endpoint, reads.clone(), &outputs, false)
            .unwrap();
        let (zero, _) = pointer_reads(
            &shape,
            (&bit, &cycle, &value_cycle),
            MirrorCoefficients::zero(shape.pointer()),
        )
        .unwrap();
        let zero_claims = shape
            .read_claims(placement.rects(), &endpoint, zero, &outputs, false)
            .unwrap();
        let dimensions = (24, placement.log_committed_sheets());
        assert!(FamilyMember::same_terminal_plan(&claims, &zero_claims, dimensions).unwrap());
        assert_eq!(reads.len(), claims.len());
        for (read, claim) in reads.iter().zip(&claims) {
            claim.check(placement.log_rows()).unwrap();
            for piece in &claim.reads {
                for window in &piece.windows {
                    if let Window::Table(table) = window {
                        assert!(table.len() <= 4096);
                    }
                }
            }
            let mut actual = F128::zero();
            let mut first = 0;
            for (tile, &rect) in placement.rects().iter().enumerate() {
                let width = 1usize << (rect.log_columns + rect.log_rows);
                for local in 0..width {
                    let (group, column) = semantic_columns[first + local];
                    assert_eq!(shape.physical_source(tile, local), Some((group, column)));
                    let expected = if group == read.group {
                        read.weights[column]
                    } else {
                        F128::zero()
                    };
                    let (physical_column, row) = rect.cell(local as u64);
                    let coefficient = claim.lifted_at_cell(physical_column, row);
                    assert_eq!(
                        coefficient, expected,
                        "kind={kind}, semantic=({group},{column})"
                    );
                    actual += coefficient * logical[group][column];
                }
                first += width;
            }
            assert_eq!(first, semantic_columns.len());
            assert_eq!(actual, claim.value);
            assert_eq!(
                claim.value,
                read.evaluate(&logical[read.group]).unwrap() + read.constant
            );
        }
        if !shape.is_gf() {
            use crate::stages::link::binary::gf::packed_claim;
            use binary_jolt_arith::family::capacity::{RecordEntries, RecordEntry, RecordType};
            let class = RecordType::CarrylessMultiply(2);
            let records =
                RecordEntries::new([RecordEntry::new(class, 1, Some(1)).unwrap()]).unwrap();
            let h =
                packed_claim(&shape, placement.rects(), &endpoint, F128::zero(), &records).unwrap();
            h.check(placement.log_rows()).unwrap();
            for column in 0..8192 {
                let (x, y) = placement.rects()[0].cell(column);
                let expected = if column < 63 {
                    F128::from_raw(1 << column)
                } else {
                    F128::zero()
                };
                assert_eq!(h.lifted_at_cell(x, y), expected);
            }
        }
        let first_pointer = &claims[0];
        let halves = first_pointer
            .reads
            .iter()
            .filter(|read| read.rect == placement.rects()[0])
            .filter_map(|read| match &read.windows[1] {
                Window::Eq(selector) => Some(selector.clone()),
                Window::Table(_)
                | Window::SharedTable(_)
                | Window::AffineEq { .. }
                | Window::SharedEq(_)
                | Window::Vertex(_)
                | Window::PlacedEq(_) => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(halves, vec![vec![F128::zero()], vec![F128::one()]]);
        let second_pointer = 1;
        for index in [second_pointer]
            .into_iter()
            .chain((kind == 1).then_some(second_pointer + 5))
        {
            let reads = &claims[index].reads;
            assert!(reads.iter().any(|read| read.rect != placement.rects()[0]));
            assert!(reads.iter().any(|read| read.rect == placement.rects()[0]));
        }
    }
}

// keep: (d) the retained search preserves the exhaustive winner and its original rectangles
#[test]
fn retained_choice_matches_exhaustive_placement() {
    use super::{choose, RetainedShape};
    use binary_jolt_arith::family::segments::Placement;

    let configuration = Configuration::RV64I
        .with(Addon::Xgf128)
        .with(Addon::Xkeccak);
    let families = FamilyEntry::of(configuration);
    for (log_t, gf, keccak) in [(12, 8, 0), (20, 0, 14), (26, 22, 17), (31, 28, 22)] {
        let base = Layout::new_with_configuration(14, log_t, 0, configuration).unwrap();
        let exponents = [gf, 0, keccak];
        let present = RetainedShape::present(&families, &exponents);
        let mut best = None::<(_, Layout, PointerLayout, RetainedShape, Placement)>;
        for bc in 14_usize.div_ceil(5)..=12 {
            for ram in log_t.div_ceil(5)..=12 {
                let layout = base.with_read_address_counts(bc, ram).unwrap();
                if layout.log_sheets() != 0 {
                    continue;
                }
                for d in log_t.div_ceil(5)..=12 {
                    let pointer = PointerLayout::balanced(log_t, d).unwrap();
                    let shape = RetainedShape::new(log_t, &present, &pointer, &layout).unwrap();
                    let Ok(placement) = Placement::new(&layout, log_t, shape.segments()) else {
                        continue;
                    };
                    let tail = [bc + ram, bc.max(ram), layout.used_columns(), ram, d];
                    let key = (placement.committed_sheets(), tail);
                    if best.as_ref().is_none_or(|(prior, ..)| key < *prior) {
                        best = Some((key, layout.clone(), pointer, shape, placement));
                    }
                }
            }
        }
        let (_, layout, pointer, shape, placement) = best.unwrap();
        let actual = choose(&base, log_t, &families, &exponents, None).unwrap();
        assert_eq!(
            (actual.binary, actual.keccak),
            shape.place(&placement).unwrap()
        );
        assert_eq!(
            (actual.layout, actual.pointer, actual.placement),
            (layout, pointer, placement)
        );
    }
}

// keep: (d) the same families use the current RAM geometry for each placement
#[test]
fn retained_candidates_follow_ram_geometry() {
    use super::{choose, RetainedShape};
    use binary_jolt_arith::family::segments::Placement;

    let configuration = Configuration::RV64I
        .with(Addon::Xkeccak)
        .with(Addon::Zicclsm)
        .with(Addon::Xgf128);
    let families = FamilyEntry::of(configuration);
    let exponents = [5, 10, 0, 5, 0];
    let present = RetainedShape::present(&families, &exponents);
    for (bytecode, ram) in [(8, 15), (13, 15), (8, 22), (8, 15)] {
        let base = Layout::new_with_configuration(bytecode, ram, 0, configuration).unwrap();
        let actual = choose(&base, 12, &families, &exponents, None).unwrap();
        assert_eq!(actual.layout.log_K_ram(), ram);
        assert_eq!(actual.layout.log_K_bytecode(), bytecode);
        let shape = RetainedShape::new(12, &present, &actual.pointer, &actual.layout).unwrap();
        let placement = Placement::new(&actual.layout, 12, shape.segments()).unwrap();
        assert_eq!(actual.placement, placement);
        assert_eq!(
            (actual.binary, actual.keccak),
            shape.place(&placement).unwrap()
        );
    }
}

// keep: (d) balanced pointer columns retain ascending first-fit offsets for each digit
#[test]
fn balanced_pointer_columns_match_aligned_first_fit() {
    use super::FLAG_COLUMNS;
    for bits in 1_usize..=31 {
        for chunks in bits.div_ceil(5)..=bits.min(12) {
            let pointer = PointerLayout::balanced(bits, chunks).unwrap();
            let mut occupied = FLAG_COLUMNS.collect::<Vec<_>>();
            for chunk in pointer.chunks() {
                let width = 1 << chunk.bits.len();
                let free = |start| (start..start + width).all(|column| !occupied.contains(&column));
                let start = (0..).step_by(width).find(|&start| free(start)).unwrap();
                assert_eq!(chunk.columns, start..start + width);
                occupied.extend(chunk.columns.clone());
            }
        }
    }
}

// keep: (c) missing GF leaves the carryless record in its own slot after both Keccak partitions
#[test]
fn retained_entries_place_only_present_record_pieces() {
    use super::RetainedShape;
    use binary_jolt_arith::family::capacity::{RecordEntries, RecordEntry, RecordType};
    use binary_jolt_arith::family::segments::Placement;
    use binary_jolt_arith::keccak::KeccakPartition;

    let entries = RecordEntries::new(
        [
            (RecordType::Keccak(KeccakPartition::Short), 1),
            (RecordType::Keccak(KeccakPartition::Sponge), 13),
            (RecordType::CarrylessMultiply(0), 20),
            (RecordType::StraddleStore(0), 511),
            (RecordType::CarrylessMultiply(2), 8),
        ]
        .map(|(ty, capacity)| {
            RecordEntry::new(ty, capacity, ty.has_count().then_some(capacity)).unwrap()
        }),
    )
    .unwrap();
    let layout = Layout::new(8, 12, 0).unwrap();
    let pointer = PointerLayout::new(12).unwrap();
    let shape = RetainedShape::new(12, &entries, &pointer, &layout).unwrap();
    let placement = Placement::new(&layout, 12, shape.segments()).unwrap();
    let (binary, keccak) = shape.place(&placement).unwrap();
    assert_eq!(binary.len(), 1);
    assert_eq!((binary[0].kind, binary[0].n), (4, 5));
    assert_eq!(keccak.len(), 2);
    assert_eq!(keccak[0].shape.record_bits(), 0);
    assert_eq!(keccak[1].shape.capacity(), 13);
    let carryless = BinaryRecordShape::new(4, 5, pointer).unwrap();
    assert_eq!(binary[0].rects.len(), carryless.group_widths().len() * 3);
    let retained = binary[0].rects.len() + keccak.iter().map(|p| p.rects.len()).sum::<usize>();
    assert!(shape.segments().len() > retained);
    assert_eq!((shape.segments().len() - retained) % 9, 0);
}
