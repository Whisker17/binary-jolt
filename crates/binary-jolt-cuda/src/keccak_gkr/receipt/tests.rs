use std::error::Error;

use super::{Cost, Model, Pass, Shape, Timings, Value};

const PASS: Pass<'static> = Pass {
    head: "test",
    suite: "reference",
    case: "balanced",
    cut: 1,
    generation: 2,
    index: 3,
    warm: true,
};

// keep: (c) The two independent model predictions fix every group limit before timing.
#[test]
fn dense_controls() -> Result<(), Box<dyn Error>> {
    for (n, sites, expected) in [
        (
            18,
            354,
            [
                2.362_687, 13.912_796, 46.859_551, 5.010_237, 2.050_662, 70.195_934,
            ],
        ),
        (
            24,
            426,
            [
                149.983_442,
                889.284_943,
                2_997.877_295,
                318.420_456,
                34.523_666,
                4_390.089_802,
            ],
        ),
    ] {
        let count = Some(1 << (n - 1));
        let model = Model::k1(Shape::new(n, 12)?, count, count)?;
        assert_eq!(
            model.costs.map(|cost| cost.nodes),
            [13, 12, 12, 24, 68, 0, 0]
        );
        assert_eq!(model.costs[4].sites, sites);
        let predicted = model.costs.map(Cost::predicted_ms);
        for (actual, limit) in predicted.iter().zip(expected).take(5) {
            assert!((actual - limit).abs() < 0.000_000_5);
        }
        assert!((predicted.iter().sum::<f64>() - expected[5]).abs() < 0.000_000_5);
    }
    Ok(())
}

// keep: (c) Count compact dead representatives at every level, including the corner join.
#[test]
fn sparse_and_absent() -> Result<(), Box<dyn Error>> {
    let shape = Shape::new(18, 12)?;
    let sparse = Model::k1(shape, Some(1), Some(513))?;
    assert_eq!(
        sparse.fold_rows,
        [16, 12, 12, 12, 12, 12, 12, 12, 8, 4, 2, 1]
    );
    assert_eq!(sparse.costs[0].bytes, 26 * 204_800 * 4);
    assert!(Model::k1(shape, Some(1 << 18), Some(0)).is_err());
    let empty = Timings {
        boundaries_ns: &[],
        draws: &[],
        reductions_ns: &[],
        resets_ns: &[],
        table_transcript_ns: &[],
        trials: 0,
    };
    let mut output = Vec::new();
    assert!(Model::k1(shape, None, None)?.write_jsonl(&mut output, PASS, empty)?);
    assert!(Model::k1(shape, None, Some(0))?.measure(empty).is_err());
    Ok(())
}

// keep: (a) Reconcile every timing interval and fail a slow group even if the GKR total fits.
#[test]
fn exclusive_intervals() -> Result<(), Box<dyn Error>> {
    let model = Model::k1(Shape::new(18, 12)?, Some(1 << 17), Some(1 << 17))?;
    let boundaries: Vec<u64> = (0..=129).map(|i| 10_000 * i).collect();
    let mut table: Vec<[u64; 2]> = (0..132)
        .map(|i| [100 + 200 * (i % 11), 200 + 200 * (i % 11)])
        .collect();
    let timings = Timings {
        boundaries_ns: &boundaries,
        draws: &[],
        reductions_ns: &[500; 24],
        resets_ns: &[[100, 200, 300]; 12],
        table_transcript_ns: &table,
        trials: 1234,
    };
    model.assert_ownership(timings)?;
    let mut output = Vec::new();
    assert!(model.write_jsonl(&mut output, PASS, timings)?);
    let rows = String::from_utf8(output)?
        .lines()
        .map(serde_json::from_str::<Value>)
        .collect::<Result<Vec<_>, _>>()?;
    assert_eq!(rows.len(), 8);
    for (row, ns) in rows
        .iter()
        .zip([130_000, 127_200, 128_400, 230_400, 674_000, 0, 0, 1_290_000])
    {
        assert_eq!(row["exclusive_ns"], ns);
    }
    assert_eq!(rows[4]["actual_trials"], 1234);
    assert_eq!(rows[5]["active"], false);
    assert_eq!(rows[6]["active"], false);
    let mut slow = boundaries.clone();
    for end in &mut slow[5..] {
        *end += 5_000_000;
    }
    let slower = Timings {
        boundaries_ns: &slow,
        ..timings
    };
    assert!(!model.write_jsonl(&mut Vec::new(), PASS, slower)?);
    assert!(model.write_jsonl(
        &mut Vec::new(),
        Pass {
            warm: false,
            ..PASS
        },
        slower
    )?);
    assert!(model
        .measure(Timings {
            trials: 0,
            ..timings
        })
        .is_err());
    assert!(model
        .measure(Timings {
            reductions_ns: &[0; 24],
            ..timings
        })
        .is_err());
    assert!(model
        .measure(Timings {
            boundaries_ns: &slow[..129],
            ..timings
        })
        .is_err());
    for reset in [
        [0, 200, 300],
        [100, 0, 300],
        [100, 200, 0],
        [10_000, 1, 1],
        [1, 9_500, 1],
        [1, 1, 9_500],
    ] {
        assert!(model
            .measure(Timings {
                resets_ns: &[reset; 12],
                ..timings
            })
            .is_err());
    }
    table[1][0] = 199;
    assert!(model
        .measure(Timings {
            table_transcript_ns: &table,
            boundaries_ns: &boundaries,
            draws: &[],
            reductions_ns: &[500; 24],
            resets_ns: &[[100, 200, 300]; 12],
            trials: 1234,
        })
        .is_err());
    Ok(())
}

// keep: (b) A diagnostic draw belongs to one phase and the batch of its wire nonce.
#[test]
fn census_draws() -> Result<(), Box<dyn Error>> {
    use binary_jolt_keccak::{EventSchedule, Phase};

    use crate::keccak_gkr::KeccakGkrBackend;

    let shape = Shape::new(17, 12)?;
    let plan = KeccakGkrBackend::resident_plan(shape, Some(105_856), None, 0)?
        .ok_or("missing census plan")?;
    let mut wire = vec![0; plan.proof_bytes()];
    let mut words = vec![0u64; 73 + 240];
    let mut at = 100;
    for site in EventSchedule::shared(shape, 0)?
        .events()
        .iter()
        .filter_map(|e| e.challenge_row())
    {
        if let Phase::PackSegment {
            layer,
            round: round @ 4..,
        } = site.phase
        {
            let index = 73 + 2 * (layer * 10 + round - 4);
            words[index] = at - 1;
            words[index + 1] = at + 31;
        }
        let batch = if site.bits <= 2 { 8 } else { 256 };
        words[0] += batch;
        words.extend([at, at + 10, at + 20, at + 30, batch, 1]);
        at += 100;
    }
    let mut raw: Vec<_> = words.into_iter().flat_map(u64::to_le_bytes).collect();
    let parsed = plan.diagnostics(&wire, &raw)?;
    let spans = Timings::from_drain(&[], &parsed);
    let profile = super::draws::profile(spans.draws, 342, spans.trials)?;
    assert_eq!(profile["total"]["trials"], 6208);
    assert_eq!(profile["by_phase"]["position"]["sites"], 132);
    assert_eq!(profile["by_phase"]["table"]["sites"], 120);
    assert!(plan.diagnostics(&wire, &raw[8..]).is_err());
    let first_pack = wire.len() - 2 * (342 - 2);
    wire[first_pack] = 8;
    assert!(plan.diagnostics(&wire, &raw).is_err());
    wire[first_pack] = 0;
    raw[74 * 8..75 * 8].fill(0);
    assert!(plan.diagnostics(&wire, &raw).is_err());
    Ok(())
}
