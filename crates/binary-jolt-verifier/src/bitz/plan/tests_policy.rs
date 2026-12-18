use super::*;
use crate::bitz::prime::{verify_planned, PrimeError};
use binary_jolt_transcript::LaneKeccak;
use jolt_transcript::verifier_transcript;

// keep: (d) Pinned MUL shapes fix the P5 schedule winners and P6 capacities across tiers.
#[test]
#[expect(
    clippy::unwrap_used,
    reason = "the pinned MUL schedules have auxiliary roots"
)]
fn c6_schedules_and_sampler_headroom() {
    let version = BitzVersion::DEFAULT;
    assert_eq!(version.work_budget, 262_144);
    for (log_N, rows, capacity) in [
        (22, &[9, 9, 9, 9, 9][..], 21),
        (24, &[10, 10, 10, 10], 22),
        (26, &[10, 10, 10, 10, 10], 24),
        (28, &[11, 11, 11, 11], 25),
        (30, &[12, 11, 12, 12], 26),
        (32, &[12, 12, 12, 12], 28),
        (36, &[12, 12, 12, 12, 12], 32),
    ] {
        let request = ScheduleRequest {
            log_N,
            defect_bits: 128,
            log_records: log_N - 8,
            fq_rows: 1,
            fq_multiplications: 7 * u64::from(log_N) - 20,
            late: None,
            guards: true,
        };
        let schedule = request.plan(&version).unwrap().unwrap();
        assert_eq!(
            request.model_plan(&version).unwrap().as_ref(),
            Some(&schedule)
        );
        assert_eq!(
            schedule.levels,
            Levels::checked(log_N, rows, &version).unwrap()
        );
        assert_eq!(schedule.prime.r_max(), version.r_log_cap_for(log_N));
        let aux = schedule.aux.unwrap();
        assert_eq!(aux.log_capacity, capacity);
        assert_eq!(aux.symbol_bytes, (1u64 << (capacity + aux.rate_log)) / 8);

        // Replay constructs Meter before checking the projection nonce.
        let fixed = schedule.work - schedule.sampler_work;
        assert!(version.work_budget - fixed > schedule.sampler_work);
        let replay = |work_budget| {
            let mut transcript = verifier_transcript::<LaneKeccak>(&[1; 32], &7u64, &[]);
            verify_planned(
                &mut transcript,
                &schedule,
                &BitzVersion {
                    work_budget,
                    ..version
                },
                None,
            )
            .err()
        };
        assert_eq!(replay(version.work_budget), Some(PrimeError::MissingNonce));
        assert_eq!(replay(fixed - 1), Some(PrimeError::WorkReservation));
    }
}

// keep: (c) P5 applies the tier only to the initial exponent and respects narrower versions.
#[test]
fn row_cap_boundaries() {
    for (n, tier) in [(22, 9), (23, 10), (26, 10), (27, 11), (28, 11), (29, 12)] {
        for r_log_cap in 1..=R_LOG_LIMIT {
            let version = BitzVersion {
                r_log_cap,
                ..BitzVersion::DEFAULT
            };
            assert_eq!(version.r_log_cap_for(n), r_log_cap.min(tier));
        }
    }
}

// keep: (c) Whole-unit P5 cost charges preserve even the last fractional byte bit.
#[test]
fn c6_shift_boundaries() {
    let bytes = ExpectedBytes::new(7, 1);
    for (work, symbols, whole) in [(63, 65_535, 1031), (64, 65_535, 1032), (63, 65_536, 1032)] {
        assert_eq!(
            cost(&BitzVersion::DEFAULT, bytes, work, 2, symbols),
            Ok(ExpectedBytes::new(whole, 1))
        );
    }
}
