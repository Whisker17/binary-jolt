use super::*;
use crate::points::{eq_index, equality_table};
use crate::stages::reduce::cycles::family::FamilyMember;
use binary_jolt_arith::integer::placement::RecordPlacement;
use binary_jolt_arith::{Addon, Configuration, Layout};
use jolt_field::{One, Zero};

fn point(seed: u128, width: usize) -> Vec<F128> {
    (0..width)
        .map(|bit| F128::from_raw((seed + bit as u128 + 1) * 0x1234_5678_9abc_def1))
        .collect()
}

// keep: (c) Certificate plans are value-independent and openings match the original root
#[test]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "tests use small admitted geometries"
)]
fn certificate_reads_are_original_root_functionals() {
    let layout =
        Layout::new_with_configuration(4, 5, 0, Configuration::RV64I.with(Addon::M)).unwrap();
    for log_t in [6, 12] {
        let counts = std::array::from_fn(|index| if index == 0 { 3 } else { 0 });
        let placement = RecordPlacement::new(&layout, log_t, &counts, &[]).unwrap();
        let pointer = placement.pointer().unwrap();
        let log_records = placement.log_records().unwrap() as usize;
        let cycle = point(20, log_t as usize);
        let reads = PointerCertificate::planned_read_count(&placement);
        let certificate = PointerCertificate::new(
            &placement,
            &cycle,
            point(30, log_records),
            &point(31, reads - 1),
        )
        .unwrap();
        assert_eq!(reads, certificate.read_count());
        let rho = point(40, log_records);
        let records = equality_table(&rho).unwrap();
        let count = 1usize << log_records;
        let mut rows = vec![[0u64; 4]; 1usize << placement.geometry().log_rows()];
        let mut aux = vec![vec![F128::zero(); certificate.relation.layout.aux_columns()]; count];
        let (_, rects) = placement.record_rects().unwrap();
        let start = certificate.relation.layout.flag_columns().end;
        // Arbitrary binary indicator arrays include malformed pointers; the
        // linear claims must authenticate them before the nonlinear check.
        // Dead ranks without cells read zero; padded dead ranks read their cells.
        let ranks = placement.advice().unwrap().ranks() as usize;
        for (record, aux) in aux.iter_mut().enumerate().take(ranks) {
            for (u, (&width, chunk)) in pointer
                .widths()
                .iter()
                .zip(certificate.relation.layout.chunks())
                .enumerate()
            {
                for value in 1..1u32 << width {
                    if (record + value as usize + u).is_multiple_of(3) {
                        let index = chunk.columns.start + value as usize - 1;
                        let (column, row) =
                            rects.cell(record as u64, (index - start) as u64).unwrap();
                        rows[row as usize][column / 64] |= 1 << (column % 64);
                        aux[index] = F128::one();
                    }
                }
            }
        }
        let values = certificate
            .relation
            .reads()
            .map(|read| {
                aux.iter()
                    .zip(&records)
                    .map(|(aux, &weight)| weight * read.evaluate(aux).unwrap())
                    .sum::<F128>()
            })
            .collect::<Vec<_>>();
        let claims = certificate.claims(&rho, &values).unwrap();
        let zero = PointerCertificate::new(
            &placement,
            &vec![F128::zero(); log_t as usize],
            point(60, log_records),
            &vec![F128::zero(); MirrorCoefficients::draws(&certificate.relation.layout)],
        )
        .unwrap();
        let zero_claims = zero.claims(&rho, &values).unwrap();
        let dimensions = (log_t as usize, placement.geometry().log_committed_sheets());
        assert!(FamilyMember::same_terminal_plan(&claims, &zero_claims, dimensions).unwrap());
        assert_eq!(
            claims.len(),
            pointer.widths().len() + certificate.relation.layout.certified().count() + 1
        );
        for claim in &claims {
            claim.check(placement.geometry().log_rows()).unwrap();
            let opened = rows
                .iter()
                .enumerate()
                .map(|(row, words)| {
                    (0..256)
                        .filter(|&column| (words[column / 64] >> (column % 64)) & 1 != 0)
                        .map(|column| claim.lifted_at_cell(column, row as u64))
                        .sum::<F128>()
                })
                .sum::<F128>();
            assert_eq!(opened, claim.value);
        }
        // A direct digit's affine-zero term remains part of its public value.
        let zeros = vec![F128::zero(); certificate.relation.layout.aux_columns()];
        let expected = eq_index(&cycle[..pointer.widths()[0] as usize], 0).unwrap();
        assert_eq!(
            certificate
                .relation
                .reads()
                .next()
                .unwrap()
                .evaluate(&zeros)
                .unwrap(),
            expected
        );
    }
}

// keep: (e) Mirror relation rejects noncanonical indicators
#[test]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "tests index admitted pointer chunks"
)]
fn mirror_relation_rejects_multiple_indicators_and_dead_padding() {
    let layout =
        Layout::new_with_configuration(4, 5, 0, Configuration::RV64I.with(Addon::M)).unwrap();
    let counts = std::array::from_fn(|index| if index == 0 { 3 } else { 0 });
    let placement = RecordPlacement::new(&layout, 6, &counts, &[]).unwrap();
    let certificate = PointerCertificate::new(
        &placement,
        &point(20, 6),
        point(30, 2),
        &point(31, PointerCertificate::planned_read_count(&placement) - 1),
    )
    .unwrap();
    let endpoint = |record| {
        (0..2)
            .map(|bit| {
                if record >> bit & 1 == 1 {
                    F128::one()
                } else {
                    F128::zero()
                }
            })
            .collect::<Vec<_>>()
    };
    let values = |set: &[usize]| {
        let mut aux = vec![F128::zero(); certificate.relation.layout.aux_columns()];
        for &digit in set {
            aux[certificate.relation.layout.chunks()[0].columns.start + digit - 1] = F128::one();
        }
        certificate
            .relation
            .reads()
            .map(|read| read.evaluate(&aux).unwrap())
            .collect::<Vec<_>>()
    };
    assert!(certificate
        .terminal(&endpoint(0), &values(&[1]))
        .unwrap()
        .is_zero());
    assert!(!certificate
        .terminal(&endpoint(0), &values(&[1, 2]))
        .unwrap()
        .is_zero());
    assert!(certificate
        .terminal(&endpoint(3), &values(&[]))
        .unwrap()
        .is_zero());
    assert!(!certificate
        .terminal(&endpoint(3), &values(&[1]))
        .unwrap()
        .is_zero());
}

// keep: (b) 2^17 - 1 live ranks pad to one span at the same committed rows instead of seventeen
#[test]
#[expect(clippy::unwrap_used, reason = "tests use an admitted public layout")]
fn a_nearly_full_rank_range_reads_one_span() {
    use binary_jolt_arith::integer::MOpcode;
    let base =
        Layout::new_with_configuration(6, 6, 0, Configuration::RV64I.with(Addon::M)).unwrap();
    let counts = MOpcode::ALL.map(|op| u64::from(op == MOpcode::MUL) * 131_071);
    let (layout, placement) = RecordPlacement::with_native_layout(&base, 19, &counts, &[]).unwrap();
    let certificate = PointerCertificate::new(
        &placement,
        &point(20, 19),
        point(30, 17),
        &point(31, PointerCertificate::planned_read_count(&placement) - 1),
    )
    .unwrap();
    let values = vec![F128::zero(); certificate.read_count()];
    let claims = certificate.claims(&point(40, 17), &values).unwrap();
    let reads: usize = claims.iter().map(|claim| claim.reads.len()).sum();
    assert_eq!(
        (layout.used_columns(), placement.geometry().log_rows()),
        (109, 19)
    );
    // Seven reads over the seven cell spans of one rank span; the exact split takes 765.
    assert_eq!(reads, 45);
}

// keep: (c) split BitZ ranks and distinct record endpoints contract against the original cells
#[test]
#[expect(
    clippy::unwrap_used,
    reason = "samples construct bounded M record geometry"
)]
fn randomized_split_certificate_terminals() {
    use crate::admission::descriptor::rows;
    use crate::admission::{Admission, DescriptorPolicy, Dimensions};
    use crate::stages::reduce::cycles::family::tests::check_producer_terminal;
    use binary_jolt_arith::family::segments::Placement;
    use binary_jolt_arith::integer::placement::RecordPlacementImage;
    use binary_jolt_arith::integer::MOpcode;

    let configuration = Configuration::RV64I.with(Addon::M);
    let descriptor = rows::fixture(configuration, 1).unwrap();
    let admission = Admission::admit(DescriptorPolicy::release(), &descriptor.encode()).unwrap();
    let row = admission.resolve_row(&descriptor.digest()).unwrap();
    let layout = Layout::new_with_configuration(4, 5, 0, configuration).unwrap();
    let spans = |count: u64| {
        (0..=count.ilog2())
            .rev()
            .filter(move |&bit| count >> bit & 1 == 1)
    };
    for (sample, ranks) in [7u64, 11, 13, 14].into_iter().enumerate() {
        let log_t = 6 + sample % 2;
        row.validate_dimensions(Dimensions {
            trace_bits: log_t as u8,
            ram_bits: 5,
            bytecode_bits: 4,
        })
        .unwrap();
        let counts = MOpcode::ALL.map(|op| u64::from(op == MOpcode::MUL) * ranks);
        let pointer = Pointer::balanced(log_t as u32, 2).unwrap();
        let advice = MOpcode::MUL.class().hint_bits().next_power_of_two().ilog2();
        let exponents: Vec<_> = spans(ranks)
            .map(|rank| rank + advice)
            .chain(
                spans(pointer.committed_bits() as u64)
                    .flat_map(|cell| spans(ranks).map(move |rank| cell + rank)),
            )
            .collect();
        let geometry = Placement::new(&layout, log_t, &exponents).unwrap();
        let log_sheets = geometry.log_committed_sheets();
        let placement = RecordPlacement::from_image(
            log_t as u32,
            &counts,
            &RecordPlacementImage {
                log_committed_sheets: log_sheets,
                rects: geometry.rects(),
                pointer_chunks: Some(2),
                in_word: false,
                padded: false,
            },
        )
        .unwrap();
        let (_, rects) = placement.record_rects().unwrap();
        assert_eq!(rects.rank_spans().count(), 3);
        assert!(rects.spans().len() > 3);
        let log_records = placement.log_records().unwrap() as usize;
        let seed = 0x42c5 + sample as u128 * 127;
        let certificate = PointerCertificate::new(
            &placement,
            &point(seed, log_t),
            point(seed + 1, log_records),
            &point(31, PointerCertificate::planned_read_count(&placement) - 1),
        )
        .unwrap();
        let mut claims = Vec::new();
        let mut fused = Vec::new();
        let mut cells = Vec::new();
        for rho in [point(seed + 2, log_records), point(seed * 13, log_records)] {
            for read in certificate.relation.reads() {
                let weights = certificate.relation.indicator_weights(read).unwrap();
                let mut opened = Vec::new();
                for rank in 0..ranks {
                    let eq = eq_index(&rho, rank as usize).unwrap();
                    for (cell, &weight) in weights.iter().enumerate() {
                        let (column, row) = rects.cell(rank, cell as u64).unwrap();
                        opened.push((column, row, eq * weight));
                    }
                }
                cells.push(opened);
            }
            fused.extend(
                certificate
                    .claims_with(&rho, &vec![F128::zero(); certificate.read_count()], true)
                    .unwrap(),
            );
            claims.extend(
                certificate
                    .claims(&rho, &vec![F128::zero(); certificate.read_count()])
                    .unwrap(),
            );
        }
        check_producer_terminal(
            fused,
            cells.clone(),
            (log_t, log_sheets, log_sheets),
            seed as u64,
        );
        check_producer_terminal(claims, cells, (log_t, log_sheets, log_sheets), seed as u64);
    }
}
