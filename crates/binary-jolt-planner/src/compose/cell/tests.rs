#![expect(clippy::unwrap_used, reason = "valid segment and cell fixtures")]

use super::*;

fn inventory(v: u64) -> CellInventory {
    CellInventory {
        other_queries: v,
        ..CellInventory::default()
    }
}

fn segment(phases: &[Phase], v: u64) -> SegmentEnvelope {
    SegmentEnvelope::from_phases(phases, inventory(v)).unwrap()
}

// keep: (c) rounding to millibits hides the cost of a long squeeze
#[test]
fn cell_prices_merged_squeezes_before_rounding() {
    let mut bound = Bound::empty();
    bound.eta = h();
    let queries = 1 << 40;
    let budget = |squeezed_blocks| {
        CellInventory {
            squeezed_blocks,
            max_phase_blocks: squeezed_blocks.min(10),
            other_queries: queries - squeezed_blocks,
            ..CellInventory::default()
        }
        .average_budget(&bound, queries)
        .unwrap()
    };
    let short = budget(10);
    let long = budget(queries);
    assert_eq!(budget(1), short);
    assert!(long < short);
    assert_eq!(milli_log2(&short), milli_log2(&long));
}

// keep: (e) later grinding cannot repair an early H2 failure
#[test]
fn cell_refuses_h2_even_when_h3_and_floor_pass() {
    let phases = [
        Phase::new(Site::Bridge, 0, Dyadic::units(2u32)),
        Phase::new(Site::Ood(1), 8, Dyadic::units(1u32)),
    ];
    let bound = Bound::of_phases(&phases);
    assert!(bound.fv < Dyadic::new(863_886u32.into(), 148));
    assert!(matches!(
        SegmentEnvelope::from_phases(&phases, inventory(1 << 30)),
        Err(CellError::H2(Site::Bridge))
    ));
}

// keep: (e) a cell meeting H2 and H3 can still fall below the average-case floor
#[test]
fn cell_refuses_the_committed_floor() {
    let phases = [
        Phase::new(Site::Bridge, 0, h()),
        Phase::new(Site::Ood(1), 0, Dyadic::new(3u32.into(), 130)),
    ];
    let v = 1 << 30;
    assert_eq!(Bound::of_phases(&phases).fv, Dyadic::new(7u32.into(), 130));
    assert!(matches!(
        certify_cell(
            ProgramMode::Committed,
            &[vec![segment(&phases, v)]],
            inventory(v)
        ),
        Err(CellError::Floor {
            required: 127_133,
            measured: Some(126_540)
        })
    ));
}

// keep: (c) pins both sides of each floor after upward rounding
#[test]
fn cell_floor_boundaries() {
    let last_pass = 863_886u32;
    for mode in [ProgramMode::Committed, ProgramMode::Public] {
        for units in [last_pass, last_pass + 1] {
            let mut remaining = units;
            let phases = [Site::Bridge, Site::Ood(1), Site::Ood(2)].map(|site| {
                let units = remaining.min(1 << 20);
                remaining -= units;
                Phase::new(site, 0, Dyadic::new(units.into(), 148))
            });
            let v = 1 << 30;
            assert_eq!(
                certify_cell(mode, &[vec![segment(&phases, v)]], inventory(v)).is_ok(),
                units == last_pass,
                "{mode:?}, {units}"
            );
        }
    }
}

// keep: (c) composes the maximum segment error with the minimum suffix grind
#[test]
fn cell_composes_segment_envelopes_in_order() {
    let first = segment(&[Phase::new(Site::Bridge, 0, h())], 1);
    let later = SegmentEnvelope::envelope([
        segment(&[Phase::new(Site::Ood(1), 4, h())], 2),
        segment(&[Phase::new(Site::Ood(1), 2, Dyadic::units(2u32))], 1),
    ])
    .unwrap();
    let skeletons = [vec![first, later]];
    let result = certify_cell(ProgramMode::Committed, &skeletons, inventory(3)).unwrap();
    assert_eq!(result.f_star, Dyadic::new(3u32.into(), 130));
    assert_eq!(result.verifier_queries, 3);
    assert!(matches!(
        certify_cell(ProgramMode::Committed, &skeletons, inventory(2)),
        Err(CellError::H4)
    ));
    let over_cap = MAX_VERIFIER_QUERIES + 1;
    let segment = segment(&[Phase::new(Site::Bridge, 0, h())], over_cap);
    assert!(matches!(
        certify_cell(
            ProgramMode::Committed,
            &[vec![segment]],
            inventory(over_cap)
        ),
        Err(CellError::H4)
    ));
}
