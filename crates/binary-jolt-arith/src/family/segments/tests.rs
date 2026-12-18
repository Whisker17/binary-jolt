#[expect(clippy::unwrap_used, reason = "tests unwrap admitted reference plans")]
mod planner_tests {
    use super::super::{Placement, PlannerPlacementError, Rect};
    use crate::family::planner::{compile, Mode, PointerKind, Shape};

    fn shape(kind: PointerKind, n: u8, fixed: Vec<u8>) -> Shape {
        Shape {
            trace_bits: 22,
            bytecode_bits: 20,
            ram_bits: 20,
            families: vec![(kind, n)],
            fixed,
        }
    }

    // keep: (c) placement against independently generated Python vectors
    #[test]
    fn python_allocation_vectors_cover_native_gaps_and_growth() {
        // Frozen from a separate Python allocator, computed independently of the
        // capacity-signature compiler and the Rust allocator.
        let shape = shape(PointerKind::KeccakA, 9, vec![]);
        let plan = compile(&shape, 3, 3, &[(4, Mode::Natural)]).unwrap();
        let placement = Placement::for_plan(&shape, &plan).unwrap();
        assert_eq!(placement.committed_sheets(), 4);
        let expected = [
            (12_582_912, 8),
            (12_583_168, 8),
            (12_583_424, 7),
            (12_583_552, 7),
        ]
        .map(|(row, log_rows)| Rect {
            column: 128,
            row,
            log_columns: 7,
            log_rows,
        });
        assert_eq!(placement.rects(), expected);
    }

    // keep: (a) family-free placement balances the selected native digits
    #[test]
    fn family_free_placement_balances_partial_digits() {
        let shape = Shape {
            trace_bits: 22,
            bytecode_bits: 18,
            ram_bits: 19,
            families: vec![],
            fixed: vec![],
        };
        let plan = compile(&shape, 5, 5, &[]).unwrap();
        assert_eq!(plan.native.bytecode_widths, vec![4, 4, 4, 3, 3]);
        assert_eq!(plan.native.ram_widths, vec![4, 4, 4, 4, 3]);
        let placement = Placement::for_plan(&shape, &plan).unwrap();
        assert_eq!(placement.committed_sheets(), 1);
        assert_eq!(placement.rects(), []);
    }

    // keep: (e) placement rejects malformed plan geometry
    #[test]
    fn rejects_noncanonical_plan_geometry_and_sheet_counts() {
        let shape = shape(PointerKind::Carryless, 18, vec![]);
        let plan = compile(&shape, 5, 5, &[(5, Mode::Natural)]).unwrap();
        let mut tampered = plan.clone();
        tampered.native.used += 1;
        assert_eq!(
            Placement::for_plan(&shape, &tampered),
            Err(PlannerPlacementError::NativeMismatch)
        );
        let mut tampered = plan.clone();
        tampered.choices.first_mut().unwrap().useful += 1;
        assert_eq!(
            Placement::for_plan(&shape, &tampered),
            Err(PlannerPlacementError::ChoicesMismatch)
        );
        let mut tampered = plan.clone();
        tampered.sheets *= 2;
        assert_eq!(
            Placement::for_plan(&shape, &tampered),
            Err(PlannerPlacementError::SheetCount {
                declared: tampered.sheets,
                actual: plan.sheets,
            })
        );
    }
}

#[expect(
    clippy::unwrap_used,
    reason = "fixtures and generated test inputs are valid"
)]
mod allocation_tests {
    use super::super::{
        segment_area, Placement, Rect, SegmentError, SegmentOrder, Site, MAX_LOG_ROWS,
    };
    use crate::{Configuration, Layout};
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;
    use std::cmp::Reverse;

    fn reference(
        site: &Site,
        exponents: &[u32],
        words: &[Option<u32>],
    ) -> Result<Placement, SegmentError> {
        let mut log_rows = site.log_t + site.log_sheets;
        let mut free = site.spare.clone();
        let mut order: Vec<_> = exponents.iter().copied().enumerate().collect();
        order.sort_unstable_by_key(|&(j, size)| {
            (words.get(j).is_none_or(Option::is_none), Reverse(size), j)
        });
        let mut placed = Vec::new();
        for (j, size) in order {
            let chosen = free
                .iter()
                .enumerate()
                .filter(|(_, r)| r.size() >= size)
                .min_by_key(|(_, r)| (Reverse(r.log_columns), r.size(), r.row, r.column));
            let mut rect = if let Some((i, _)) = chosen {
                free.swap_remove(i)
            } else {
                loop {
                    let rect = Rect {
                        column: 0,
                        row: 1 << log_rows,
                        log_columns: 8,
                        log_rows: log_rows as u32,
                    };
                    log_rows += 1;
                    if log_rows > MAX_LOG_ROWS {
                        return Err(SegmentError::RowExponentTooLarge { log_rows });
                    }
                    if rect.size() >= size {
                        break rect;
                    }
                    free.push(rect);
                }
            };
            let width = size.min(rect.log_columns);
            while rect.log_rows > size - width {
                rect.log_rows -= 1;
                free.push(Rect {
                    row: rect.row + (1 << rect.log_rows),
                    ..rect
                });
            }
            while rect.log_columns > width {
                rect.log_columns -= 1;
                free.push(Rect {
                    column: rect.column + (1 << rect.log_columns),
                    ..rect
                });
            }
            placed.push((j, rect));
        }
        placed.sort_unstable_by_key(|&(j, _)| j);
        Ok(Placement {
            log_committed_sheets: log_rows - site.log_t,
            log_rows,
            rects: placed.into_iter().map(|(_, rect)| rect).collect(),
        })
    }

    fn compare(site: &Site, exponents: &[u32], words: &[Option<u32>]) {
        assert_eq!(
            site.place(exponents),
            reference(site, exponents, &[]),
            "{site:?} {exponents:?}"
        );
        let leading: Vec<_> = words
            .iter()
            .enumerate()
            .filter_map(|(j, &word)| word.map(|word| (j, word)))
            .collect();
        let order =
            SegmentOrder::with_leading(exponents.len(), exponents.iter().copied(), &leading);
        assert_eq!(
            site.place_in_order(&order),
            reference(site, exponents, words),
            "{site:?} {exponents:?} {words:?}"
        );
    }

    // keep: (d) the frozen best-fit allocator determines every segment's wire position
    #[test]
    fn allocation_matches_best_fit() {
        let mut rng = ChaCha8Rng::seed_from_u64(0x5256_5332);
        let layouts = [
            Layout::new(1, 3, 0).unwrap(),
            Layout::new(20, 20, 0).unwrap(),
            Layout::from_admitted_widths(
                22,
                25,
                0,
                Configuration::ALL_ON,
                &[6, 6, 5, 5],
                &[6, 5, 5, 5, 4],
            )
            .unwrap(),
        ];
        for layout in &layouts {
            for log_t in [0, 3, 10, 26, 31] {
                let site = Site::new(layout, log_t).unwrap();
                for exponents in [
                    &[][..],
                    &[0],
                    &[39],
                    &[40],
                    &[u32::MAX],
                    &[0; 257],
                    &[8; 257],
                    &[13; 257],
                    &[39; 3],
                ] {
                    compare(&site, exponents, &vec![None; exponents.len()]);
                }
                for _ in 0..512 {
                    let max = rng.gen_range(1..=(log_t as u32 + 10));
                    let exponents: Vec<_> = (0..rng.gen_range(0..=160))
                        .map(|_| rng.gen_range(0..=max))
                        .collect();
                    let words: Vec<_> = exponents
                        .iter()
                        .map(|_| rng.gen_bool(0.2).then_some(6))
                        .collect();
                    compare(&site, &exponents, &words);
                }
            }
        }
    }

    // keep: (c) suffix-area constraints exactly characterize plain dyadic packing
    #[test]
    fn packing_limits_match_committed_row_ceiling() {
        let mut rng = ChaCha8Rng::seed_from_u64(0x59);
        for layout in [
            Layout::new(6, 7, 0).unwrap(),
            Layout::new(19, 24, 0).unwrap(),
        ] {
            let trace = 5;
            let site = Site::new(&layout, trace).unwrap();
            for log_rows in trace + layout.log_sheets()..=trace + layout.log_sheets() + 3 {
                let limits = site.packing_limits(log_rows).unwrap();
                for _ in 0..512 {
                    let mut exponents = (0..rng.gen_range(0..40))
                        .map(|_| rng.gen_range(0..log_rows as u32 + 10))
                        .collect::<Vec<_>>();
                    exponents.sort_unstable();
                    let feasible = limits.iter().all(|&(size, space)| {
                        let (_, large) =
                            exponents.split_at(exponents.partition_point(|&n| n < size));
                        segment_area(large) <= space
                    });
                    assert_eq!(
                        feasible,
                        site.place(&exponents)
                            .is_ok_and(|placed| placed.log_rows() <= log_rows),
                        "{log_rows} {exponents:?}"
                    );
                }
            }
        }
    }

    // keep: (d) scoped headers exercise the frozen allocator at native and joint sizes
    #[test]
    fn scoped_fixture_allocations_match_best_fit() {
        // Every size after a literal prefix is an indicator block: a chunk of `w` bits
        // over `2^m` records takes the sizes `m + w - 1, ..., m`.
        type Part = (&'static [u32], u32, &'static [u32]);
        const LOAD: &[u32] = &[
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 4, 4, 4,
            4, 4, 3, 3, 4, 4, 4, 4, 3, 3, 3,
        ];
        const STORE: &[u32] = LOAD.split_at(15).1;
        const THREE: &[u32] = &[
            3, 3, 3, 3, 3, 3, 3, 3, 2, 4, 3, 3, 3, 3, 3, 3, 3, 4, 3, 3, 3, 3, 3, 3, 3, 4, 3, 3, 3,
            3, 3, 3, 3,
        ];
        const TWO: &[u32] = THREE.split_at(25).0;
        #[rustfmt::skip]
        let allocations: [(&[u8], &[u8], &[Part]); 15] = [
            (&[4, 4, 4, 4, 3], &[5, 4, 4, 4, 4, 4], &[
                (&[22, 22, 22, 22, 17, 16, 15, 14, 12, 17, 16, 14, 12, 17, 16, 14, 12, 17, 16, 14, 12, 13, 19, 21], 14, LOAD),
                (&[20, 19], 13, STORE),
            ]),
            (&[3, 3, 3, 3, 3, 2, 2], &[4, 3, 3, 3, 3, 3, 3, 3], &[
                (&[22, 22, 22, 22, 17, 16, 15, 14, 12, 17, 17, 17, 13, 19, 21], 14, LOAD),
                (&[20, 19], 13, STORE),
                (&[29, 20], 20, THREE),
                (&[28, 18], 9, TWO),
                (&[17, 21, 12], 12, THREE),
                (&[20, 18], 9, TWO),
                (&[17, 24, 26, 24, 23, 22, 21, 20], 0, &[]),
            ]),
            (&[4, 3, 3, 3, 3, 3], &[4, 4, 4, 4, 3, 3, 3], &[
                (&[28, 28, 28, 28, 23, 22, 21, 20, 18, 23, 21, 17, 23, 21, 17, 23, 21, 17, 19, 25, 28], 21, LOAD),
                (&[28, 27], 21, STORE),
            ]),
            (&[3, 3, 3, 3, 3, 2, 2], &[4, 3, 3, 3, 3, 3, 3, 3], &[
                (&[28, 28, 28, 28, 23, 22, 21, 20, 18, 23, 23, 23, 19, 25, 28], 21, LOAD),
                (&[28, 27], 21, STORE),
                (&[28, 19], 19, THREE),
                (&[27, 17], 8, TWO),
                (&[16, 20, 11], 11, THREE),
                (&[19, 17], 8, TWO),
                (&[16, 24, 26, 24, 23, 22, 21, 20], 0, &[]),
            ]),
            (&[4, 3, 3, 3, 3, 3], &[5, 4, 4, 4, 4, 4], &[
                (&[27, 27, 27, 27, 22, 21, 20, 19, 17, 22, 21, 19, 17, 22, 21, 19, 17, 22, 21, 19, 17, 18, 24, 17], 10, LOAD),
                (&[18, 17], 11, STORE),
            ]),
            (&[3, 3, 3, 3, 3, 2, 2], &[4, 3, 3, 3, 3, 3, 3, 3], &[
                (&[27, 27, 27, 27, 22, 21, 20, 19, 17, 22, 22, 22, 18, 24, 17], 10, LOAD),
                (&[18, 17], 11, STORE),
                (&[21, 23, 21, 20, 19, 18, 17], 0, &[]),
            ]),
            (&[4, 3, 3, 3, 3, 3], &[5, 4, 4, 4, 4, 4], &[
                (&[25, 25, 25, 25, 20, 19, 18, 17, 15, 20, 19, 17, 15, 20, 19, 17, 15, 20, 19, 17, 15, 16, 22, 22], 15, LOAD),
                (&[23, 22], 16, STORE),
            ]),
            (&[3, 3, 3, 3, 3, 2, 2], &[4, 3, 3, 3, 3, 3, 3, 3], &[
                (&[25, 25, 25, 25, 20, 19, 18, 17, 15, 20, 20, 20, 16, 22, 22], 15, LOAD),
                (&[23, 22], 16, STORE),
                (&[26, 17], 17, THREE),
                (&[25, 15], 6, TWO),
                (&[14, 18, 9], 9, THREE),
                (&[17, 15], 6, TWO),
                (&[14, 26, 17], 17, THREE),
                (&[25, 13], 4, TWO),
                (&[12, 25, 27, 25, 24, 23, 22, 21], 0, &[]),
            ]),
            (&[3, 3, 3, 3, 3, 2, 2], &[4, 3, 3, 3, 3, 3, 3, 3], &[
                (&[25, 25, 25, 25, 20, 19, 18, 17, 15, 20, 20, 20, 16, 22, 22], 15, LOAD),
                (&[23, 22], 16, STORE),
                (&[27, 18], 18, THREE),
                (&[26, 15], 6, TWO),
                (&[14, 18, 9], 9, THREE),
                (&[17, 15], 6, TWO),
                (&[14, 26, 28, 26, 25, 24, 23, 22], 0, &[]),
            ]),
            (&[4, 3, 3, 3, 3, 3], &[5, 4, 4, 4, 4, 4], &[
                (&[26, 26, 26, 26, 21, 20, 19, 18, 16, 21, 20, 18, 16, 21, 20, 18, 16, 21, 20, 18, 16, 17, 23, 22], 15, LOAD),
                (&[23, 22], 16, STORE),
            ]),
            (&[3, 3, 3, 3, 3, 2, 2], &[4, 3, 3, 3, 3, 3, 3, 3], &[
                (&[26, 26, 26, 26, 21, 20, 19, 18, 16, 21, 21, 21, 17, 23, 22], 15, LOAD),
                (&[23, 22], 16, STORE),
                (&[25, 16], 16, THREE),
                (&[24, 14], 5, TWO),
                (&[13, 17, 8], 8, THREE),
                (&[16, 14], 5, TWO),
                (&[13, 26, 28, 26, 25, 24, 23, 22], 0, &[]),
            ]),
            (&[4, 3, 3, 3, 3, 3], &[5, 4, 4, 4, 4, 4], &[
                (&[27, 27, 27, 27, 22, 21, 20, 19, 17, 22, 21, 19, 17, 22, 21, 19, 17, 22, 21, 19, 17, 18, 24, 22], 15, LOAD),
                (&[23, 22], 16, STORE),
            ]),
            (&[3, 3, 3, 3, 3, 2, 2], &[4, 3, 3, 3, 3, 3, 3, 3], &[
                (&[27, 27, 27, 27, 22, 21, 20, 19, 17, 22, 22, 22, 18, 24, 22], 15, LOAD),
                (&[23, 22], 16, STORE),
                (&[25, 16], 16, THREE),
                (&[24, 14], 5, TWO),
                (&[13, 17, 8], 8, THREE),
                (&[16, 14], 5, TWO),
                (&[13, 25, 27, 25, 24, 23, 22, 21], 0, &[]),
            ]),
            (&[4, 3, 3, 3, 3, 3], &[5, 4, 4, 4, 4, 4], &[
                (&[25, 25, 25, 25, 20, 19, 18, 17, 15, 20, 19, 17, 15, 20, 19, 17, 15, 20, 19, 17, 15, 16, 22, 11], 4, LOAD),
                (&[10, 9], 3, STORE),
            ]),
            (&[3, 3, 3, 3, 3, 2, 2], &[4, 3, 3, 3, 3, 3, 3, 3], &[
                (&[25, 25, 25, 25, 20, 19, 18, 17, 15, 20, 20, 20, 16, 22, 11], 4, LOAD),
                (&[10, 9], 3, STORE),
                (&[12, 12, 11, 10, 9, 7], 0, &[]),
            ]),
        ];
        for (bytecode, ram, parts) in allocations {
            let exponents: Vec<u32> = parts
                .iter()
                .flat_map(|&(sizes, base, widths)| {
                    let blocks = widths.iter().flat_map(move |&w| (base..base + w).rev());
                    sizes.iter().copied().chain(blocks)
                })
                .collect();
            let layout = Layout::from_admitted_widths(
                bytecode.iter().map(|&w| usize::from(w)).sum(),
                ram.iter().map(|&w| usize::from(w)).sum(),
                0,
                Configuration::ALL_ON,
                bytecode,
                ram,
            )
            .unwrap();
            compare(
                &Site::new(&layout, 26).unwrap(),
                &exponents,
                &vec![None; exponents.len()],
            );
        }
    }
}
