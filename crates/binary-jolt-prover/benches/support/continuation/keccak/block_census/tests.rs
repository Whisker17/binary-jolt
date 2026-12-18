// keep: (c) the observer assigns absolute port cycles to the admitted cut that executes them
#[test]
#[expect(clippy::unwrap_used, reason = "fixture ports have valid cut geometry")]
fn block_census_clips_port_cycles_into_admitted_cuts() {
    use super::rebase_port;
    use binary_jolt_isa::{KeccakCall, PortCall, PortCycle};
    let ports = [7, 8, 12].map(|cycle| PortCycle {
        cycle,
        call: PortCall::Keccak(KeccakCall::KeccakF),
        ports: Vec::new(),
    });
    assert_eq!(
        ports
            .each_ref()
            .map(|port| rebase_port(port, 4..8).unwrap()),
        [Some(3), None, None],
    );
    assert_eq!(
        ports
            .each_ref()
            .map(|port| rebase_port(port, 8..16).unwrap()),
        [None, Some(0), Some(4)],
    );
}

// keep: (e) incomplete records cannot enter either cut's population
#[test]
fn block_census_rejects_a_cut_inside_a_port_record() {
    use super::{clip_record, CensusError};
    let record = 7..9;
    for cut in [0..8, 8..16] {
        assert!(matches!(
            clip_record(record.clone(), cut),
            Err(CensusError::SplitRecord { .. })
        ));
    }
}

// keep: (c) decreasing the cursor does not erase the earlier peak
#[test]
#[expect(
    clippy::unwrap_used,
    reason = "fixture cursor writes are inside the arena"
)]
fn block_census_tracks_the_allocator_cursor_high_water() {
    use super::{memory::Cursor, CensusError};
    let mut cursor = Cursor::new(100, 300).unwrap();
    assert!(matches!(
        cursor.high_water(),
        Err(CensusError::MissingCursor)
    ));
    for value in [100, 154, 140, 205, 186] {
        cursor.observe(value).unwrap();
    }
    assert_eq!(cursor.high_water().unwrap(), 105);
    assert!(matches!(
        cursor.observe(301),
        Err(CensusError::ArenaCursor(301))
    ));
}

// keep: (e) arbitrary endpoints cannot cause the observer to clip an atomic record partially
#[test]
fn arbitrary_intervals_have_checked_record_geometry() {
    use super::clip_record;
    use rand::{rngs::StdRng, Rng, SeedableRng};
    let mut rng = StdRng::seed_from_u64(61);
    for _ in 0..4_096 {
        let [start, end, a, b] = std::array::from_fn(|_| rng.gen_range(0..usize::MAX));
        if let Ok(Some(local)) = clip_record(start..end, a..b) {
            assert_eq!(local.start.checked_add(a), Some(start));
            assert_eq!(local.end.checked_add(a), Some(end));
            assert!(end <= b);
        }
    }
}

// keep: (e) arbitrary cursor writes cannot wrap allocator usage
#[test]
fn arbitrary_cursor_writes_have_checked_geometry() {
    use super::memory::Cursor;
    use rand::{rngs::StdRng, Rng, SeedableRng};
    let mut rng = StdRng::seed_from_u64(67);
    for _ in 0..4_096 {
        let (base, end, value) = rng.gen::<(u64, u64, u64)>();
        if let Ok(mut cursor) = Cursor::new(base, end) {
            if cursor.observe(value).is_ok() {
                assert_eq!(cursor.high_water().ok(), value.checked_sub(base));
                assert!(value <= end);
            }
        }
    }
}

// keep: (b) the scoped cut's wire inventory uses the single class-counted M slot.
#[test]
#[expect(
    clippy::unwrap_used,
    reason = "the scoped configuration and counts are valid"
)]
fn scoped_block_census_reports_wire_exponents() {
    use super::occupancy::Families;
    use binary_jolt_arith::Configuration;

    let families = Families {
        m: 3,
        keccak: 514,
        gf: 2,
        zbc: 4,
        ..Families::default()
    };
    let (_, wire) = families
        .exponents(Configuration::from_mask(63).unwrap(), [513, 0, 1, 0])
        .unwrap();
    assert_eq!(
        wire,
        serde_json::json!({
            "Xgf128": 2, "XkeccakShort": 1, "XkeccakSponge": 11, "M-direct": 0,
            "Zbc": 3, "Xbigint": 0, "StraddleLoad": 0, "StraddleStore": 0,
        })
    );
}
