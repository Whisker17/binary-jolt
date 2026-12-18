use super::super::tables::OPENING_BYTES;
use super::*;

// keep: (e) Admission charges the late batch before applying the work cap
#[test]
fn late_batch_counts_against_the_work_cap() {
    let late = Placement::new(
        Some(SparseDims {
            log_records: 18,
            bit_rounds: 6,
        }),
        Some(SparseDims {
            log_records: 16,
            bit_rounds: 5,
        }),
    );
    let request = ScheduleRequest {
        log_N: 26,
        defect_bits: 64,
        log_records: 18,
        fq_rows: 4,
        fq_multiplications: 300,
        late: None,
        guards: true,
    };
    let unbounded = BitzVersion {
        work_budget: u64::MAX,
        ..BitzVersion::DEFAULT
    };
    let without = request.model_plan(&unbounded).unwrap().unwrap();
    let with = ScheduleRequest { late, ..request }
        .model_plan(&unbounded)
        .unwrap()
        .unwrap();
    assert_eq!(with.levels, without.levels);
    assert!(with.work > without.work);
    let tight = BitzVersion {
        work_budget: without.work,
        ..BitzVersion::DEFAULT
    };
    assert_eq!(
        request.model_plan(&tight).unwrap().unwrap().levels,
        without.levels
    );
    let charged = ScheduleRequest { late, ..request }
        .model_plan(&tight)
        .unwrap();
    assert!(charged
        .as_ref()
        .is_none_or(|s| s.levels != without.levels && s.work <= without.work));
}

/// At 64-bit keys, a record round shared by comparisons and the decoder sends five values, a
/// decoder record round alone sends four, and comparisons alone also send five.
// keep: (b) Joint P8 rounds were underpriced by one field element
#[test]
fn joint_and_comparison_only_prices() {
    let dims = |log_records, bit_rounds| SparseDims {
        log_records,
        bit_rounds,
    };
    let cases = [
        (Some(dims(4, 6)), Some(dims(20, 6)), 32, 30 + 5 * 4 + 4 * 16),
        (Some(dims(20, 6)), Some(dims(4, 6)), 32, 30 + 5 * 20),
        (Some(dims(20, 6)), Some(dims(20, 6)), 32, 30 + 5 * 20),
        (Some(dims(20, 6)), Some(dims(20, 5)), 32, 30 + 5 * 20),
        (Some(dims(20, 6)), None, 32, 30 + 5 * 20),
    ];
    for (comparison, decoder, rounds, elements) in cases {
        let late = Placement::new(comparison, decoder).unwrap();
        assert_eq!(
            (late.rounds(), late.elements()),
            (rounds, elements),
            "{comparison:?} {decoder:?}"
        );
    }
}

/// The largest admitted `record_bits` is `narrowest M advice + 2^(MAX_CHUNK_BITS + 1) - 2`. There
/// `RecordLayout` picks the least `d` that fits on every M class and `log_T`. One past it, and at
/// 8255 bits (`log_T` 13 with a Mul record), the version is rejected.
// keep: (b) P7 rejects the record-width regression at 8255 bits
#[test]
fn record_bits_upper_bound_keeps_p7_on_the_spec_rule() {
    let narrowest = IntegerClass::ALL
        .iter()
        .filter(|c| c.is_m())
        .map(|c| c.descriptor().advice_bits)
        .min()
        .unwrap();
    let largest = narrowest + (1 << (MAX_CHUNK_BITS + 1)) - 2;
    let at = |record_bits| BitzVersion {
        record_bits,
        ..BitzVersion::DEFAULT
    };
    assert_eq!(at(largest).check(), Ok(()));
    for past in [largest + 1, 8255] {
        assert!(matches!(
            at(past).check(),
            Err(PlanError::InvalidVersion(_))
        ));
    }
    let spec_bits = |log_T: u32, d: u32| {
        let (low, high) = (log_T / d, log_T % d);
        u128::from(d - high) * ((1u128 << low) - 1) + u128::from(high) * ((1u128 << (low + 1)) - 1)
    };
    for class in IntegerClass::ALL.iter().filter(|c| c.is_m()) {
        let advice = class.descriptor().advice_bits;
        for log_T in 1..=LOG_T_MAX {
            let bound = u32::from(log_T).min(MAX_CHUNKS as u32);
            let spec = (1..=bound)
                .find(|&d| {
                    u128::from(advice) + spec_bits(u32::from(log_T), d) <= u128::from(largest)
                })
                .unwrap_or(bound);
            let (chunks, _) = pointer_chunks_and_bits(log_T, advice, &at(largest));
            assert_eq!(u32::from(chunks), spec, "{class:?} at log T {log_T}");
        }
    }
    let mut counts = [0; IntegerClass::COUNT];
    counts[IntegerClass::Mul as usize] = 1;
    let shape = IntegerShape { counts, log_T: 13 };
    assert!(matches!(
        plan(&shape, &at(8255)),
        Err(PlanError::InvalidVersion(_))
    ));
}

// keep: (e) Primary and shared layouts retain their canonical schedules near the exponent bound
#[test]
fn primary_and_shared_layouts_use_the_same_scheduler() {
    let witness_counts = [
        (IntegerClass::Rem, (1 << 22) + 1),
        (IntegerClass::Div, (1 << 21) + 1),
        (IntegerClass::Remu, (1 << 21) - 2),
    ];
    let counts = IntegerClass::ALL.map(|class| {
        witness_counts
            .iter()
            .find_map(|&(entry, count)| (entry == class).then_some(count))
            .unwrap_or(0)
    });
    let version = BitzVersion::DEFAULT;
    let shape = IntegerShape { counts, log_T: 26 };
    let native = plan(&shape, &version).unwrap().unwrap();
    assert_eq!(native.layout.log_N, 32);
    assert_eq!(native.shared_width, None);
    assert_eq!(native.schedule.work, 180_714);
    assert_eq!(native.schedule.aux.unwrap().symbol_bytes, 1 << 29);

    for (shift, work) in [(1, 181_984), (2, 182_101), (3, 193_095)] {
        let counts = counts.map(|count| count << shift);
        let layout = BitzLayout::of_counts(&counts).unwrap().unwrap();
        assert_eq!(layout.log_N, 32 + shift);
        let shape = IntegerShape { counts, log_T: 26 };
        let primary = plan_with(&shape, &version, ScheduleRequest::plan);
        let selected = plan(&shape, &version).unwrap().unwrap();
        assert_eq!(selected.layout.log_N, layout.log_N);
        assert_eq!(selected.schedule.work, work);
        assert_eq!(primary, Ok(Some(selected.clone())));
        assert_eq!(selected.shared_width, None);
        if shift == 3 {
            let aux = selected.schedule.aux.unwrap();
            assert_eq!((aux.log_capacity, aux.rate_log), (31, 2));
            assert_eq!(selected.schedule.plain_bytes, 18_128);
            let opening = OPENING_BYTES[2 - 1][23 - 1].unwrap();
            let reduction = 16 * (2 * (31 - 7) + 128);
            assert_eq!(
                selected.schedule.bytes,
                opening.add_whole(18_128 + 64 + reduction).unwrap()
            );
        }
    }

    let mut counts = [0; IntegerClass::COUNT];
    counts[IntegerClass::Rem as usize] = 37_748_735;
    counts[IntegerClass::Div as usize] = 18_874_367;
    counts[IntegerClass::Remu as usize] = 9_437_183;
    let dense = plan(&IntegerShape { counts, log_T: 26 }, &version)
        .unwrap()
        .unwrap();
    assert_eq!((dense.log_records, dense.shared_width), (26, None));
    assert_eq!(dense.schedule.work, 196_881);
}

// keep: (c) Only a missing primary schedule permits the shared fallback.
#[test]
fn shared_retry_is_specific_to_no_schedule() {
    use super::super::{plan_selected, Present};
    let mut caps = [0; IntegerClass::COUNT];
    caps[IntegerClass::Mul as usize] = 4;
    caps[IntegerClass::Mulh as usize] = 1;
    let forced = |error: PlanError| {
        plan_selected(
            || Present::all(&caps),
            6,
            &BitzVersion::DEFAULT,
            None,
            |_, _| Err(error.clone()),
        )
    };
    let too_large = PlanError::LayoutTooLarge {
        needed: 37,
        limit: 36,
    };
    assert_eq!(forced(too_large.clone()), Err(too_large));
    let fallback = forced(PlanError::NoSchedule).unwrap().unwrap();
    assert_eq!(
        (
            fallback.log_records,
            fallback.shared_width,
            fallback.fq_multiplications
        ),
        (3, Some(8), 108)
    );
}

// keep: (c) Full-width integer records force sampled primes in admitted mixed rows
#[cfg(feature = "test-utils")]
#[test]
fn live_mixed_rows_select_a_sampled_prime() {
    use super::super::R_LOG_LIMIT;
    use crate::admission::descriptor::{contains, rows, TEST_CONTINUATIONS};
    use crate::admission::Admission;
    use crate::bitz::prepared::select_records;

    let sites = FqSites::new(0, 8, false);
    for defect_bits in [128, 512, 513] {
        for r_max in 1..=R_LOG_LIMIT {
            let (source, _) = PrimeSource::choose(defect_bits, r_max, sites).unwrap();
            assert!(
                matches!(source, PrimeSource::Sampled { .. }),
                "{defect_bits} defect bits at r_max={r_max}: {source:?}"
            );
        }
    }

    let mixed = Configuration::ALL_ON.with(Addon::Xbigint);
    let block = rows::scoped_eth_block(mixed).unwrap();
    let opt_in = Admission::admit(TEST_CONTINUATIONS, &block.encode()).unwrap();
    assert_eq!(opt_in.selected_row(), &block);
    let log_T = 16;
    let counts = MOpcode::ALL.map(|opcode| u64::from(opcode == MOpcode::MUL));
    for row in [block, rows::node().unwrap()] {
        assert!(row.fields().configuration.m());
        assert!(contains(row.fields().sizes.trace_bits, usize::from(log_T)));
        row.validate_integer_counts(&counts, log_T).unwrap();
        let plan = if row.fields().configuration.xbigint() {
            plan_bigint_records(&counts, &Default::default(), log_T)
        } else {
            select_records(&counts, log_T, &BitzVersion::DEFAULT).map(|(_, plan)| plan)
        }
        .unwrap()
        .unwrap();
        assert!(
            matches!(plan.schedule.prime, PrimeSource::Sampled { .. }),
            "{:?}",
            row.fields().configuration
        );
    }
}

// keep: (e) Production admission requires the canonical pricing model even without BitZ work.
#[test]
fn plan_rejects_other_execution_versions() {
    let shape = IntegerShape {
        counts: [0; IntegerClass::COUNT],
        log_T: 20,
    };
    let mut altered = BitzVersion::DEFAULT;
    altered.weights.h.num += 1;
    assert_eq!(plan(&shape, &altered), Err(PlanError::FrontierVersion));
    let mut altered = BitzVersion::DEFAULT;
    altered.work_budget += 1;
    assert_eq!(plan(&shape, &altered), Err(PlanError::FrontierVersion));
    let mut narrow = BitzVersion::DEFAULT;
    narrow.r_log_cap -= 1;
    narrow.log_n_max -= 1;
    assert_eq!(plan(&shape, &narrow), Ok(None));
}

// keep: (c) the pinned M classes agree with their arithmetic definitions
#[test]
fn m_classes_match_the_arithmetic_catalog() {
    use super::super::catalog::ClassDescriptor;
    use binary_jolt_arith::integer::ViewKind;

    for opcode in MOpcode::ALL {
        let pinned = IntegerClass::of_opcode(opcode).descriptor();
        let arithmetic = opcode.class();
        assert!(
            u64::from(pinned.defect_bits) >= arithmetic.residual_bits(),
            "{opcode:?}"
        );
        let derived = ClassDescriptor {
            word_bits: arithmetic.width().bits(),
            logical_bits: arithmetic.logical_bits(),
            advice_bits: arithmetic.hint_bits(),
            defect_bits: pinned.defect_bits,
            comparison: arithmetic.comparison().is_some(),
            decoder: arithmetic
                .views()
                .iter()
                .any(|view| matches!(view.kind, ViewKind::Quotient)),
            fq_rows: u32::try_from(arithmetic.equations().len()).unwrap(),
        };
        assert_eq!(pinned, derived, "{opcode:?}");
    }
}

// keep: (c) The final REMUW collapses 23 rank spans to one and brings the joint plan under budget.
#[test]
fn remuw_capacity_changes_joint_admission() {
    use super::super::{plan_selected, Present};

    let cap = 1 << 23;
    for (remuw, products, minimum) in [(cap - 1, 16_811, 132_301), (cap, 14_608, 128_688)] {
        let counts = IntegerClass::ALL.map(|class| match class.opcode() {
            None => 0,
            Some(MOpcode::REMUW) => remuw,
            Some(MOpcode::DIVW) => cap,
            Some(_) => cap - 1,
        });
        let plan = plan_selected(
            || Present::all(&counts),
            27,
            &BitzVersion::XBIGINT,
            None,
            |request, version| {
                assert_eq!(request.fq_multiplications, products);
                let mut tight = *version;
                tight.work_budget = minimum - 1;
                assert!(request.model_plan(&tight)?.is_none());
                tight.work_budget = minimum;
                assert_eq!(request.model_plan(&tight)?.unwrap().work, minimum);
                request.plan(version)
            },
        );
        if remuw < cap {
            assert_eq!(plan, Err(PlanError::NoSchedule));
        } else {
            // At the full budget the byte-first objective prefers an extra level.
            assert_eq!(plan.unwrap().unwrap().schedule.work, 130_567);
        }
    }
}
