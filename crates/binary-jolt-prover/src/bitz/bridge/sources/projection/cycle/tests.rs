#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "tests assert construction and index fixed independent fixtures"
)]

use super::*;
use crate::bitz::bridge::sources::{ColumnValues, ReadColumns, SourceColumn};
use crate::optimized::routers::attached::{CycleCompletion, RegisterCycleTerms};
use binary_jolt_arith::FamilyKind;
use binary_jolt_kernels::router::cycle::{CycleColumnStorage, SparseCycleColumn};
use binary_jolt_verifier::bitz::bridge::gf::SOURCES;
use binary_jolt_verifier::bitz::bridge::weights::TableBits;
use binary_jolt_verifier::bitz::plan::R_LOG_LIMIT;
use binary_jolt_verifier::points::eq_index;
use jolt_poly::PointRef;
use std::collections::BTreeMap;
use std::mem::size_of_val;
use std::sync::atomic::{AtomicUsize, Ordering};

fn element(value: u128) -> F128 {
    F128::from_raw(value.wrapping_mul(0x93b7_7491_8123) ^ 0x3b)
}

fn vertex(index: usize, variables: usize) -> Vec<F128> {
    (0..variables)
        .map(|bit| F128::from_raw(((index >> bit) & 1) as u128))
        .collect()
}

fn weight_at(read: &PushedRead, record: usize) -> F128 {
    read.spans
        .iter()
        .find(|span| span.range().contains(&record))
        .map_or_else(F128::zero, |span| span.weights[record - span.start])
}

fn weights() -> Vec<Omega> {
    let rank = |start, point| {
        let word = std::array::from_fn(|index| element(index as u128 + 11));
        let tensor = OmegaTensor::word_window(start, point, &word).unwrap();
        Omega::tensors(vec![tensor.scaled(element(7))]).unwrap()
    };
    let tensor = |point, bits: TableBits| {
        let width = bits.width();
        Omega::tensors(vec![OmegaTensor::new(
            0,
            point,
            bits,
            (0..2 * width)
                .map(|index| element(index as u128 + 33))
                .collect(),
        )
        .unwrap()])
        .unwrap()
    };
    vec![
        rank(0, vec![element(1), element(2)]),
        rank(4, vec![element(1), element(2)]),
        rank(0, vec![element(3), element(4)]),
        tensor(vec![element(2), element(5)], TableBits::Word),
        tensor(vec![element(2), element(5)], TableBits::Scalar),
    ]
}

#[test]
fn class_weights_and_shared_endpoints_match_defining_values() {
    let mut omegas = weights();
    omegas.push(omegas[0].clone());
    let r_bit = std::array::from_fn::<_, WORD_BITS, _>(|index| element(index as u128 + 71));
    let refs = omegas.iter().collect::<Vec<_>>();
    let plan = Weights::new(&refs, 3, &r_bit).unwrap();
    let pointers = Pointers::sparse(vec![6, 2, 6, 7, 0], 8).unwrap();
    let sources = [0, 1, 1, 0, 2, 0];
    let alphas = [
        element(97),
        element(98),
        element(99),
        element(100),
        element(101),
        element(97),
    ];
    let scales = sources
        .iter()
        .zip(&alphas)
        .map(|(&source, &alpha)| Some(CycleScale { source, alpha }))
        .collect::<Vec<_>>();
    let (pushed, entries) = plan.push(&pointers, &[], &scales, 3).unwrap();
    let mut expected = vec![vec![F128::zero(); 8]; 3];
    for (record, &cycle) in pointers.cycles.iter().enumerate() {
        for (gather, omega) in omegas.iter().enumerate() {
            let weight = omega.evaluate(&vertex(record, 3), &r_bit).unwrap();
            assert_eq!(weight_at(&pushed[gather], record), weight);
            expected[sources[gather]][cycle] += alphas[gather] * weight;
        }
    }
    for (entries, expected) in entries.iter().zip(&expected) {
        let support = expected
            .iter()
            .enumerate()
            .filter(|(_, weight)| !weight.is_zero())
            .map(|(cycle, &weight)| (cycle, weight))
            .collect::<Vec<_>>();
        assert_eq!(entries.flatten(), support);
    }
    let point = [element(141), element(142), element(143)];
    let equality = TensorEqTable::new(&PointRef::low_to_high(&point));
    let endpoints = EndpointPlan::new(&pointers, pushed.len())
        .evaluate(&pushed, &equality)
        .unwrap();
    for (actual, omega) in endpoints.reads.iter().zip(&omegas) {
        let expected = [6, 2, 6, 7, 0]
            .into_iter()
            .enumerate()
            .map(|(record, cycle)| {
                omega.evaluate(&vertex(record, 3), &r_bit).unwrap()
                    * eq_index(&point, cycle).unwrap()
            })
            .sum::<F128>();
        assert_eq!(*actual, expected);
    }
    assert_eq!(
        endpoints.coverage,
        [6, 2, 6, 7, 0]
            .into_iter()
            .map(|cycle| eq_index(&point, cycle).unwrap())
            .sum::<F128>()
    );
}

#[test]
fn certificate_fill_keeps_dummy_weights_and_rejects_invalid_windows() {
    let omegas = weights();
    let r_bit = [element(91); WORD_BITS];
    for omega in &omegas {
        let plan = Weights::new(&[omega], 3, &r_bit).unwrap();
        let mut output = vec![F128::zero(); 8];
        plan.fill(0, &mut output[..3]).unwrap();
        plan.fill(3, &mut output[3..]).unwrap();
        for (record, value) in output.into_iter().enumerate() {
            assert_eq!(value, omega.evaluate(&vertex(record, 3), &r_bit).unwrap());
        }
        assert!(plan.fill(8, &mut [F128::zero()]).is_err());
    }
    let invalid = Omega::tensors(vec![
        OmegaTensor::scalar_window(8, vec![element(1)]).unwrap()
    ])
    .unwrap();
    assert!(Weights::new(&[&invalid], 3, &r_bit).is_err());
}

// keep: (c) factored rank and tensor windows match direct evaluation at clipped boundaries
#[test]
fn factored_weights_match_clipped_windows() {
    const LOG_RECORDS: usize = 19;
    let base = 1 << (LOG_RECORDS - 1);
    let point = (0..LOG_RECORDS - 1)
        .map(|index| element(index as u128 + 37))
        .collect::<Vec<_>>();
    let rank = OmegaTensor::scalar_window(base, point.clone())
        .unwrap()
        .scaled(element(29));
    let tensor = OmegaTensor::new(
        base,
        point[2..].to_vec(),
        TableBits::Scalar,
        (0..4).map(|row| element(row + 70)).collect(),
    )
    .unwrap()
    .scaled(element(17));
    let omega = Omega::tensors(vec![rank, tensor]).unwrap();
    let r_bit = [element(59); WORD_BITS];
    let plan = Weights::new(&[&omega], LOG_RECORDS, &r_bit).unwrap();
    for start in [base - 3, base + 509, (base << 1) - 17] {
        let mut output = [element(41); 17];
        plan.fill(start, &mut output).unwrap();
        for (offset, actual) in output.into_iter().enumerate() {
            let record = vertex(start + offset, LOG_RECORDS);
            assert_eq!(actual, omega.evaluate(&record, &r_bit).unwrap());
        }
    }
}

// keep: (c) disjoint jobs cover partial chunks, gaps and overlapping tensor contributions exactly once
#[test]
fn weight_jobs_cross_sparse_boundaries() {
    let sparse_fields = 40 * 16;
    check_weight_jobs(4 * 4096 - 17);
    check_weight_jobs(INLINE_FIELDS - sparse_fields);
    check_weight_jobs(INLINE_FIELDS - sparse_fields + 1);
}

fn check_weight_jobs(records: usize) {
    let point = vec![element(7); records.next_power_of_two().ilog2() as usize];
    let whole = OmegaTensor::scalar_window(0, point.clone()).unwrap();
    let sparse = Omega::tensors(
        (0..40)
            .map(|i| OmegaTensor::scalar_window(4096 + i * 128, point[..4].to_vec()).unwrap())
            .collect(),
    )
    .unwrap();
    let dense = Omega::tensors(vec![whole.clone(), whole.scaled(element(3))]).unwrap();
    let bit = [F128::zero(); WORD_BITS];
    let plan = Weights::new(&[&dense, &sparse], point.len(), &bit).unwrap();
    let pointers = Pointers::sparse((0..records).collect(), 1 << point.len()).unwrap();
    let (reads, _) = plan.push(&pointers, &[], &[None, None], 0).unwrap();
    for i in 0..records {
        let expected = eq_index(&point, i).unwrap() * (F128::one() + element(3));
        assert_eq!(weight_at(&reads[0], i), expected);
        let expected = match i.checked_sub(4096) {
            Some(x) if x / 128 < 40 && x % 128 < 16 => eq_index(&point[..4], x % 128).unwrap(),
            _ => F128::zero(),
        };
        assert_eq!(weight_at(&reads[1], i), expected);
    }
}

#[test]
fn parallel_projection_writes_disjoint_live_ranges() {
    let log_records = 12;
    let point = (0..log_records)
        .map(|index| element(index as u128 + 3))
        .collect::<Vec<_>>();
    let scalar = |start, point, coefficient| {
        let tensor = OmegaTensor::scalar_window(start, point).unwrap();
        Omega::tensors(vec![tensor.scaled(element(coefficient))]).unwrap()
    };
    let omega = scalar(0, point.clone(), 7);
    let omitted = scalar(0, point.clone(), 13);
    let sparse = scalar(2051, Vec::new(), 27);
    let r_bit = [F128::zero(); WORD_BITS];
    let plan = Weights::new(&[&omega, &omitted, &omega, &sparse], log_records, &r_bit).unwrap();
    let cycles = (0..2053)
        .map(|record| (37 * record % 4096) / 2)
        .collect::<Vec<_>>();
    let pointers = Pointers::sparse(cycles.clone(), 4096).unwrap();
    let scales = [
        Some(CycleScale {
            source: 0,
            alpha: element(9),
        }),
        None,
        Some(CycleScale {
            source: 0,
            alpha: element(9),
        }),
        Some(CycleScale {
            source: 1,
            alpha: element(29),
        }),
    ];
    let (pushed, entries) = plan.push(&pointers, &[], &scales, 2).unwrap();
    for record in 0..pointers.live() {
        let point = vertex(record, log_records);
        let expected = omega.evaluate(&point, &r_bit).unwrap();
        assert_eq!(weight_at(&pushed[0], record), expected);
        assert_eq!(
            weight_at(&pushed[1], record),
            omitted.evaluate(&point, &r_bit).unwrap()
        );
        assert_eq!(weight_at(&pushed[2], record), expected);
        assert_eq!(
            weight_at(&pushed[3], record),
            sparse.evaluate(&point, &r_bit).unwrap()
        );
    }
    assert!(entries[0].is_empty());
    assert_eq!(pushed[3].spans.len(), 1);
    assert_eq!(pushed[3].spans[0].range(), 2051..2052);
    assert_eq!(
        entries[1].flatten(),
        [(cycles[2051], element(29) * element(27))]
    );
    let order = CycleOrder::new(&cycles).unwrap();
    let calls: Vec<_> = cycles.iter().map(|_| AtomicUsize::new(0)).collect();
    let cancelled = order
        .view(std::slice::from_ref(&(0..cycles.len())))
        .unwrap()
        .gather(1, |record, sums| {
            let _ = calls[record].fetch_add(1, Ordering::Relaxed);
            sums[0] += element(9) * (weight_at(&pushed[0], record) + weight_at(&pushed[2], record));
        });
    assert!(cancelled[0].is_empty());
    assert!(calls.iter().all(|calls| calls.load(Ordering::Relaxed) == 1));
}

// keep: (c) one evaluation per record and per-cycle sums equal a direct sum across chunk windows
#[test]
fn cycle_entries_evaluate_each_record_once_across_chunks() {
    let records = 3 * CycleOrder::CHUNK + 6;
    let cycles: Vec<_> = (0..records)
        .map(|record| 7 * record % records / 2)
        .collect();
    let order = CycleOrder::new(&cycles).unwrap();
    let value = |record: usize| match cycles[record] % 4 {
        0 => element(cycles[record] as u128),
        1 => F128::zero(),
        _ => element(record as u128),
    };
    let calls: Vec<_> = cycles.iter().map(|_| AtomicUsize::new(0)).collect();
    let entries = order
        .view(std::slice::from_ref(&(0..cycles.len())))
        .unwrap()
        .gather(1, |record, sums| {
            let _ = calls[record].fetch_add(1, Ordering::Relaxed);
            sums[0] += value(record);
        });
    assert!(calls.iter().all(|calls| calls.load(Ordering::Relaxed) == 1));
    let mut expected = BTreeMap::<usize, F128>::new();
    for (record, &cycle) in cycles.iter().enumerate() {
        *expected.entry(cycle).or_insert_with(F128::zero) += value(record);
    }
    expected.retain(|_, sum| !sum.is_zero());
    assert_eq!(
        entries[0].flatten(),
        expected.into_iter().collect::<Vec<_>>()
    );
}

// keep: (c) a dense restricted view sums cycles split across parts, one search per gather job
#[test]
fn restricted_view_walks_its_parts_without_per_key_searches() {
    const CHUNK: usize = CycleOrder::CHUNK;
    let records = 3 * CHUNK + 6;
    // Cycles rise with the record, so order chunks are record ranges. One
    // cycle spans `CHUNK - 1..=2 * CHUNK`, and records `3 * CHUNK - 1` and
    // `3 * CHUNK` share a cycle.
    let cycles: Vec<_> = (0..records)
        .map(|record| {
            if (CHUNK - 1..=2 * CHUNK).contains(&record) {
                CHUNK / 2
            } else {
                record.div_ceil(2)
            }
        })
        .collect();
    let order = CycleOrder::new(&cycles).unwrap();
    let support = [0..CHUNK, 2 * CHUNK..records];
    let view = order.view(&support).unwrap();
    let lengths: Vec<_> = view.parts.iter().map(|part| part.len()).collect();
    assert_eq!(lengths, [CHUNK, 0, CHUNK, 6]);
    let calls: Vec<_> = cycles.iter().map(|_| AtomicUsize::new(0)).collect();
    let entries = view.gather(1, |record, sums| {
        let _ = calls[record].fetch_add(1, Ordering::Relaxed);
        sums[0] += element(record as u128);
    });
    let mut expected = BTreeMap::<usize, F128>::new();
    for record in support.iter().cloned().flatten() {
        assert_eq!(calls[record].load(Ordering::Relaxed), 1);
        *expected.entry(cycles[record]).or_insert_with(F128::zero) += element(record as u128);
    }
    assert_eq!(
        entries[0].flatten(),
        expected.into_iter().collect::<Vec<_>>()
    );
    let covered = 2 * CHUNK + 6;
    assert!(view.searches.load(Ordering::Relaxed) <= covered.div_ceil(CycleView::WINDOW));
}

// keep: (c) producer tile ordering preserves cycle ties and the shared record rank
#[test]
fn cycle_buckets_match_the_sorted_record_keys() {
    const CHUNK: usize = CycleOrder::CHUNK;
    let tiles = [
        DyadicTile {
            class_id: MOpcode::MUL,
            local_start: 0,
            global_start: 0,
            log_size: CHUNK.ilog2(),
        },
        DyadicTile {
            class_id: MOpcode::DIV,
            local_start: 0,
            global_start: CHUNK as u64,
            log_size: CHUNK.ilog2(),
        },
    ];
    let cycles = (0..CHUNK).chain(0..CHUNK).collect::<Vec<_>>();
    let buckets = CycleOrder::from_tiles(&cycles, &tiles).unwrap();
    let sorted = CycleOrder::new(&cycles).unwrap();
    assert_eq!(
        buckets.keys.iter().flatten().copied().collect::<Vec<_>>(),
        sorted.keys[0],
    );
}

// keep: (b) a source restricted to one record no longer sizes or visits the whole trace
#[test]
fn singleton_sources_order_only_their_support() {
    let log_records = 16;
    let records = 3 * CycleOrder::CHUNK + 6;
    let point = (0..log_records)
        .map(|index| element(index as u128 + 3))
        .collect::<Vec<_>>();
    let window = |start, point: Vec<F128>, coefficient| {
        let tensor = OmegaTensor::scalar_window(start, point).unwrap();
        Omega::tensors(vec![tensor.scaled(element(coefficient))]).unwrap()
    };
    let omegas = [
        window(0, point, 7),
        window(records - 1, Vec::new(), 11),
        window(records - 1, Vec::new(), 13),
        window(records - 1, Vec::new(), 17),
    ];
    let r_bit = [F128::zero(); WORD_BITS];
    let plan = Weights::new(&omegas.iter().collect::<Vec<_>>(), log_records, &r_bit).unwrap();
    let cycles = (0..records)
        .map(|record| 7 * record % records)
        .collect::<Vec<_>>();
    let pointers = Pointers::sparse(cycles.clone(), 1 << log_records).unwrap();
    let scales = (0..omegas.len())
        .map(|source| {
            Some(CycleScale {
                source,
                alpha: element(source as u128 + 41),
            })
        })
        .collect::<Vec<_>>();
    let (pushed, entries) = plan.push(&pointers, &[], &scales, omegas.len()).unwrap();
    for (source, entries) in entries.iter().enumerate() {
        let mut expected = BTreeMap::<usize, F128>::new();
        for (record, &cycle) in cycles.iter().enumerate() {
            *expected.entry(cycle).or_insert_with(F128::zero) +=
                scales[source].as_ref().unwrap().alpha * weight_at(&pushed[source], record);
        }
        expected.retain(|_, sum| !sum.is_zero());
        assert_eq!(entries.flatten(), expected.into_iter().collect::<Vec<_>>());
    }
    for (read, entries) in pushed.iter().zip(entries).skip(1) {
        let support = read.spans.iter().map(WeightSpan::range).collect::<Vec<_>>();
        assert_eq!(support, std::slice::from_ref(&(records - 1..records)));
        let column = SparseCycleColumn::from_support(log_records, entries).unwrap();
        assert!(column.retained_bytes() <= 4 * (size_of::<u32>() + size_of::<F128>()));
    }
    assert_eq!(plan.visits.load(Ordering::Relaxed), records + 3);
    assert_eq!(plan.touched.load(Ordering::Relaxed), 1);
}

const FOLD_LOG_RECORDS: usize = R_LOG_LIMIT as usize;
const FOLD_RECORDS: usize = 1 << FOLD_LOG_RECORDS;

fn scalar_table(seed: usize, rows: usize) -> OmegaTensor {
    let table = (0..rows)
        .map(|row| element((seed * FOLD_RECORDS + row) as u128 + 1))
        .collect();
    OmegaTensor::new(0, Vec::new(), TableBits::Scalar, table).unwrap()
}

fn full_word_window() -> OmegaTensor {
    let point = (0..FOLD_LOG_RECORDS)
        .map(|index| element(index as u128 + 3))
        .collect();
    let word = std::array::from_fn(|index| element(index as u128 + 11));
    let window = OmegaTensor::word_window(0, point, &word).unwrap();
    window.scaled(element(7))
}

fn full_domain_ranks(plan: &Weights<'_>) -> Vec<F128> {
    plan.uses
        .iter()
        .flat_map(|usage| &usage.windows)
        .filter(|window| window.records == (0..FOLD_RECORDS))
        .filter_map(|window| match window.coefficients {
            Coefficients::Rank(value) => Some(value),
            Coefficients::Tensor { .. } => None,
        })
        .collect()
}

/// `omega` holds `scalars` scalar tables at record zero, then word windows.
fn assert_fill(plan: &Weights<'_>, omega: &Omega, scalars: usize, r_bit: &[F128]) {
    assert_eq!(FOLD_RECORDS, 4 * TILE_RECORDS);
    let (scalars, words) = omega.table_tensors().split_at(scalars);
    let selector = eq_index(r_bit, 0).unwrap();
    let mut output = vec![F128::zero(); FOLD_RECORDS];
    plan.fill(0, &mut output).unwrap();
    for (record, actual) in output.into_iter().enumerate() {
        let scalar = scalars
            .iter()
            .filter_map(|tensor| tensor.table().get(record).copied())
            .sum::<F128>();
        let point = vertex(record, FOLD_LOG_RECORDS);
        let word = words
            .iter()
            .map(|tensor| tensor.evaluate(&point, r_bit).unwrap())
            .sum::<F128>();
        assert_eq!(actual, selector * scalar + word);
    }
}

#[test]
fn oversized_fold_batch_uses_bounded_canonical_tiles() {
    // 32 distinct full-domain scalar tables fill the cache, so the 33rd and the
    // one-row word window after it are both declined.
    let mut tensors = (0..33)
        .map(|seed| scalar_table(seed, FOLD_RECORDS))
        .collect::<Vec<_>>();
    let window = full_word_window();
    tensors.push(window.clone());
    let omega = Omega::tensors(tensors).unwrap();
    let r_bit = std::array::from_fn::<_, WORD_BITS, _>(|index| element(index as u128 + 71));
    let plan = Weights::new(&[&omega], FOLD_LOG_RECORDS, &r_bit).unwrap();
    assert_eq!(plan.cached_fold_bytes(), FOLD_CACHE_BYTES);
    assert!(plan
        .uses
        .iter()
        .flat_map(|usage| &usage.windows)
        .any(|window| matches!(
            window.coefficients,
            Coefficients::Tensor { folded: None, .. }
        )));
    // A `Rank` window holds no tensor, so no tile can fold it again.
    assert_eq!(
        full_domain_ranks(&plan),
        [window.fold_bits(&r_bit).unwrap()[0]]
    );
    // 32 cached tables and the declined window; the 33rd table folds per tile.
    assert_eq!(plan.folds, 33);
    assert_fill(&plan, &omega, 33, &r_bit);
}

#[test]
fn one_row_tensor_folds_once_with_16_cache_bytes_left() {
    // 31 full tables and one of each size 1..=2048 leave 16 bytes free.
    let rows =
        std::iter::repeat_n(FOLD_RECORDS, 31).chain((0..FOLD_LOG_RECORDS).map(|log| 1 << log));
    let mut tensors = rows
        .enumerate()
        .map(|(seed, rows)| scalar_table(seed, rows))
        .collect::<Vec<_>>();
    // The second scale reuses the word row cached in those 16 bytes.
    let window = full_word_window();
    let windows = [window.clone(), window.scaled(element(9))];
    tensors.extend(windows.clone());
    let omega = Omega::tensors(tensors).unwrap();
    let r_bit = std::array::from_fn::<_, WORD_BITS, _>(|index| element(index as u128 + 71));
    let plan = Weights::new(&[&omega], FOLD_LOG_RECORDS, &r_bit).unwrap();
    // `Rank` windows hold no table: this omits the one-row scalar and word rows.
    assert_eq!(
        plan.cached_fold_bytes(),
        FOLD_CACHE_BYTES - 2 * size_of::<F128>()
    );
    let combined: F128 = windows
        .into_iter()
        .map(|window| window.fold_bits(&r_bit).unwrap()[0])
        .sum();
    assert_eq!(full_domain_ranks(&plan), [combined]);
    // 43 scalar tables and one word row, each folded once.
    assert_eq!(plan.folds, 44);
    assert_fill(&plan, &omega, 43, &r_bit);
}

#[test]
fn endpoint_batch_keeps_empty_classes_and_rejects_wrong_domains() {
    let pointers = Pointers::sparse(Vec::new(), 8).unwrap();
    let plan = EndpointPlan::new(&pointers, 0);
    let batch = EndpointBatch::new(plan);
    let equality = TensorEqTable::new(&PointRef::low_to_high(&[element(1); 3]));
    let output = batch.evaluate(&[], &equality).unwrap();
    assert_eq!(output.reads, [] as [F128; 0]);
    assert_eq!(output.coverage, F128::zero());
    assert!(std::ptr::eq(output, batch.completed().unwrap().unwrap()));
    let pointers = Pointers::sparse(vec![7], 8).unwrap();
    let plan = EndpointPlan::new(&pointers, 0);
    let equality = TensorEqTable::new(&PointRef::low_to_high(&[element(1); 2]));
    assert!(plan.evaluate(&[], &equality).is_err());
}

// keep: (c) membership shares one rank contraction while each unscaled output survives a zero batch scale
#[test]
fn shared_membership_matches_dense_full_and_partial_prefixes() {
    use binary_jolt_arith::family::capacity::{RecordEntries, RecordEntry, RecordType};
    use binary_jolt_verifier::bitz::bridge::classes::binary_membership;

    let tau = [element(11), element(12), element(13), element(14)];
    let bits = [element(23); WORD_BITS];
    let point = [element(17), element(18), element(19)];
    let equality = TensorEqTable::new(&PointRef::low_to_high(&point));
    for live in [1, 8, 13, 15, 16] {
        let entry = RecordEntry::new(RecordType::GfMultiply(0), 16, Some(live as u32)).unwrap();
        let records = RecordEntries::new([entry]).unwrap();
        let claims = binary_membership(&records, FamilyKind::GfMultiply, &tau).unwrap();
        let pointers = Pointers::sparse((0..live).map(|i| i * 5 % 8).collect(), 8).unwrap();
        for (lambda, alpha) in [
            (element(2), element(5)),
            (element(2), F128::zero()),
            (F128::zero(), element(7)),
        ] {
            let gathers = claims
                .iter()
                .zip([lambda, element(9)])
                .map(|(claim, factor)| {
                    let mut omega = Omega::default();
                    omega.add_scaled(factor, &claim.omega);
                    SourceGather {
                        source: claim.source,
                        omega,
                        value: factor * claim.value,
                    }
                })
                .collect::<Vec<_>>();
            let plan = Weights::for_gathers(
                SharedPoints::Membership,
                &gathers,
                &SourceIndex::new(gathers.iter().map(|g| g.source)).unwrap(),
                live,
                tau.len(),
                &bits,
            )
            .unwrap();
            let scales = [0, 1].map(|source| Some(CycleScale { source, alpha }));
            let (reads, supports) = plan.push(&pointers, &[], &scales, 2).unwrap();
            let actual = EndpointPlan::new(&pointers, 2)
                .evaluate(&reads, &equality)
                .unwrap();
            for (i, read) in reads.iter().enumerate() {
                assert!(read.spans.is_empty());
                assert!(read.factored.as_ref().unwrap().device.get().is_none());
                let dense = (0..live)
                    .map(|record| {
                        gathers[i]
                            .omega
                            .evaluate(&vertex(record, tau.len()), &bits)
                            .unwrap()
                    })
                    .collect::<Vec<_>>();
                let pushed = pointers.push(&dense);
                let expected = pushed
                    .iter()
                    .enumerate()
                    .map(|(cycle, &w)| w * equality.evaluate_index(cycle))
                    .sum::<F128>();
                assert_eq!(actual.reads[i], expected);
                let scaled = pushed
                    .into_iter()
                    .enumerate()
                    .filter_map(|(cycle, w)| {
                        let value = alpha * w;
                        (!value.is_zero()).then_some((cycle, value))
                    })
                    .collect::<Vec<_>>();
                assert_eq!(supports[i].flatten(), scaled);
                assert_eq!(read.spans().next().unwrap(), (0, dense.as_slice()));
            }
        }
    }
}

// keep: (c) shared product and membership ranks recover each pushed weight without record-sized copies
#[test]
fn gf_tiles_share_points_and_order_across_all_sources() {
    use binary_jolt_arith::family::capacity::{RecordEntries, RecordEntry, RecordType};
    use binary_jolt_transcript::LaneKeccak;
    use binary_jolt_verifier::bitz::bridge::gf;
    use jolt_transcript::prover_transcript;

    let rho = [element(1), element(2), element(3), element(4)];
    let tau = [element(5), element(6), element(7), element(8)];
    let bits = [element(9); WORD_BITS];
    let eq = TensorEqTable::new(&PointRef::low_to_high(&[element(10); 3]));
    for counts in [[0, 0, 0], [2, 0, 3], [3, 4, 2]] {
        let records = RecordEntries::new([0, 1, 2].map(|i| {
            RecordEntry::new(RecordType::GfMultiply(i), 4, Some(counts[usize::from(i)])).unwrap()
        }))
        .unwrap();
        let live = counts.iter().sum::<u32>() as usize;
        let mut transcript = prover_transcript::<LaneKeccak>(&[4; 32], &7u64);
        let gathers = gf::register(
            FamilyKind::GfMultiply,
            &records,
            &rho,
            [F128::zero(); 3],
            &tau,
            &mut transcript,
        )
        .unwrap();
        assert!(gathers.iter().map(|g| g.source).eq(SOURCES));
        let pointers = Pointers::sparse((0..live).map(|i| i * 3 % 8).collect(), 8).unwrap();
        let scales = (0..gathers.len())
            .map(|source| {
                Some(CycleScale {
                    source,
                    alpha: F128::one(),
                })
            })
            .collect::<Vec<_>>();
        let plan = Weights::for_gathers(
            SharedPoints::MembershipAndProduct,
            &gathers,
            &SourceIndex::new(gathers.iter().map(|g| g.source)).unwrap(),
            live,
            rho.len(),
            &bits,
        )
        .unwrap();
        let (reads, support) = plan.push(&pointers, &[], &scales, gathers.len()).unwrap();
        let actual = EndpointPlan::new(&pointers, gathers.len())
            .evaluate(&reads, &eq)
            .unwrap();
        assert_eq!(plan.ranks.len(), 2);
        for (i, read) in reads.iter().enumerate() {
            assert!(read.spans.is_empty());
            assert!(Arc::ptr_eq(&pointers.cycles, &read.cycles));
            let mut dense = [F128::zero(); 8];
            let expected = (0..live)
                .map(|rank| {
                    let weight = gathers[i]
                        .omega
                        .evaluate(&vertex(rank, rho.len()), &bits)
                        .unwrap();
                    dense[pointers.cycle(rank)] += weight;
                    weight * eq.evaluate_index(pointers.cycle(rank))
                })
                .sum::<F128>();
            for (cycle, weight) in dense.into_iter().enumerate() {
                assert_eq!(support[i].at(cycle), weight);
            }
            assert_eq!(actual.reads[i], expected);
            assert_eq!(
                support[i]
                    .flatten()
                    .into_iter()
                    .map(|(cycle, weight)| weight * eq.evaluate_index(cycle))
                    .sum::<F128>(),
                expected
            );
        }
    }
}

// keep: (b) all nine Horner columns retain a single sorted cycle index per rank
#[test]
fn horner_cycle_columns_share_retained_indices() {
    let mut terms = binary_terms(true, 4, 0);
    shared_indices(&mut terms.weights, 1);
}

// keep: (b) the five Zbc gathers retain one u32 per cycle, including after binding
#[test]
fn zbc_cycle_columns_share_retained_indices() {
    let mut terms = binary_terms(false, 4, 0);
    shared_indices(&mut terms.weights, 1);
}

// keep: (b) Mixed joins reuse one lift per source and retain each family's shared index stream.
#[test]
fn interleaved_binary_joins_share_indices_across_binds() {
    use binary_jolt_verifier::bitz::bridge::gf::ZBC_SOURCES;
    let mut terms = binary_terms(true, 8, 0);
    let zbc = binary_terms(false, 8, 4);
    let (slots, _) = terms.join(zbc).unwrap();
    assert_eq!(slots, [0, 1, 3, 4, 5]);
    assert_eq!(terms.columns.len(), SOURCES.len());
    let (mut weights, group) = terms.take_attachment();
    assert_eq!(group.endpoints.len(), SOURCES.len());
    assert_eq!(group.terms.len(), SOURCES.len() + ZBC_SOURCES.len());
    for (i, (term, source)) in group
        .terms
        .iter()
        .zip(SOURCES.into_iter().chain(ZBC_SOURCES))
        .enumerate()
    {
        assert_eq!(term.weight, i);
        assert_eq!(term.coefficient, F128::one());
        assert_eq!(terms.columns[term.source.unwrap()].source, source);
    }
    shared_indices(&mut weights, 2);
}

const BINARY_LOG: usize = 13;
const BINARY_N: usize = 1 << BINARY_LOG;

fn binary_terms(horner: bool, stride: usize, offset: usize) -> RegisterCycleTerms {
    use binary_jolt_arith::family::capacity::{RecordEntries, RecordEntry, RecordType};
    use binary_jolt_transcript::LaneKeccak;
    use binary_jolt_verifier::bitz::bridge::gf;
    use jolt_transcript::prover_transcript;

    let (family, class) = if horner {
        (FamilyKind::GfMultiply, RecordType::GfMultiply(2))
    } else {
        (
            FamilyKind::CarrylessMultiply,
            RecordType::CarrylessMultiply(2),
        )
    };
    let entry = RecordEntry::new(class, BINARY_N as u32, Some(BINARY_N as u32)).unwrap();
    let records = RecordEntries::new([entry]).unwrap();
    let mut transcript = prover_transcript::<LaneKeccak>(&[4; 32], &7u64);
    let gathers = gf::register(
        family,
        &records,
        &[element(1); BINARY_LOG],
        [F128::zero(); 3],
        &[element(2); BINARY_LOG],
        &mut transcript,
    )
    .unwrap();
    let pointers = Pointers::sparse(
        (0..BINARY_N).rev().map(|i| stride * i + offset).collect(),
        stride * BINARY_N,
    )
    .unwrap();
    let scales = (0..gathers.len())
        .map(|source| {
            Some(CycleScale {
                source,
                alpha: element(21 + source as u128),
            })
        })
        .collect::<Vec<_>>();
    let plan = Weights::for_gathers(
        SharedPoints::MembershipAndProduct,
        &gathers,
        &SourceIndex::new(gathers.iter().map(|g| g.source)).unwrap(),
        BINARY_N,
        BINARY_LOG,
        &[element(3); WORD_BITS],
    )
    .unwrap();
    let (_, supports) = plan.push(&pointers, &[], &scales, gathers.len()).unwrap();
    assert_eq!(plan.visits.load(Ordering::Relaxed), 2 * BINARY_N);
    let weights = supports
        .into_iter()
        .map(|s| SparseCycleColumn::from_support((stride * BINARY_N).ilog2() as usize, s).unwrap())
        .collect::<Vec<_>>();
    let columns = gf::sources(family)
        .iter()
        .map(|&source| SourceColumn {
            source,
            values: ColumnValues::sparse(stride * BINARY_N, Vec::new()),
        })
        .collect::<Vec<_>>();
    assert_eq!(weights.len(), columns.len());
    RegisterCycleTerms {
        columns,
        weights,
        extra_weights: Some(Vec::new()),
        r_bit: vec![element(3); WORD_BITS],
        reads: ReadColumns::default(),
        completion: Arc::new(CycleCompletion::default()),
        projection: None,
    }
}

fn shared_indices(columns: &mut [SparseCycleColumn], families: usize) {
    for (round, bind) in [None, Some(element(42)), Some(element(43))]
        .into_iter()
        .take(families + 1)
        .enumerate()
    {
        let mut allocations = BTreeMap::new();
        for (i, column) in columns.iter_mut().enumerate() {
            if let Some(challenge) = bind {
                column.bind(challenge).unwrap();
            }
            let CycleColumnStorage::Sparse(support) = column.storage() else {
                unreachable!("the bound columns remain at most half full");
            };
            assert_eq!(support.len(), BINARY_N);
            let offset = if i < SOURCES.len() { 0 } else { 4 };
            let last = (BINARY_N - 1) * 4 * families + offset;
            assert_eq!(support.last(), Some(last >> round));
            for (indices, _) in support.segments() {
                let _ = allocations.insert(indices.as_ptr(), size_of_val(indices));
            }
        }
        assert_eq!(
            allocations.values().sum::<usize>(),
            families * BINARY_N * size_of::<u32>()
        );
    }
}

// keep: (c) a cancellation can split one bound column without changing its siblings
#[test]
fn folded_support_splits_only_at_cancellation() {
    let r = element(7);
    let cycles = [0, 1, 4, 5, 8, 9];
    let order = CycleOrder::new(&cycles).unwrap();
    let mut supports = order
        .view(std::slice::from_ref(&(0..cycles.len())))
        .unwrap()
        .gather(3, |record, sums| {
            sums.fill(F128::one());
            if matches!(record, 2 | 3) {
                sums[1] = if record == 2 { r } else { r + F128::one() };
            }
        });
    for i in [1, 0, 2] {
        supports[i].bind(r);
    }
    let one = F128::one();
    assert_eq!(supports[0].flatten(), [(0, one), (2, one), (4, one)]);
    assert_eq!(supports[1].flatten(), [(0, one), (4, one)]);
    assert_eq!(supports[2].flatten(), supports[0].flatten());
    let indices = |i: usize| supports[i].segments().next().unwrap().0.as_ptr();
    assert_eq!(indices(0), indices(2));
    assert_ne!(indices(0), indices(1));
}
