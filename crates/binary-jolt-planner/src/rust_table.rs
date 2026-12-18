//! The Rust tables of the Johnson schedules in `crates/binary-jolt-verifier/src/whir/`:
//! `trace_johnson.rs`, for each parameter set and `t`, the certified Johnson trace row
//! one record per shape; `static_johnson.rs` and `snapshot_johnson.rs`, one row per
//! `b_s` and `s`; and `committed_johnson.rs`, the committed selections. Each schedule is
//! one record of small integers in the layout that `whir/johnson.rs` decodes.

use std::fmt::Write as _;

use thiserror::Error;

use binary_jolt_verifier::whir::params::LevelKind;

use crate::certificate::Certified;
use crate::cost::STATIC_ROW_EXPONENTS;
use crate::join::{committed_openings, Opening};
use crate::phases::{Phase, Site};
use crate::report::Openings;
use crate::row::{Role, Row, RowId};
use crate::search::{has_row, parameter_sets, trace_parameter_sets, SNAPSHOT_EXPONENTS};

mod committed;

pub(crate) use committed::johnson_committed_text;

/// The command that writes the tables.
pub const JOHNSON_COMMAND: &str =
    "cargo run --release -p binary-jolt-planner --bin gen_whir_schedules -- --write-johnson";

/// A certified Johnson row or committed selection that cannot be exported.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum ExportError {
    #[error("missing certified Johnson row {0}")]
    MissingRow(RowId),
    #[error("missing committed opening t={t} set {set} b_s={b_s}")]
    MissingOpening { t: u32, set: u8, b_s: u32 },
    #[error("Johnson row {row:?} has {count} {phase} phases; its record needs exactly one")]
    Phase {
        row: RowId,
        phase: &'static str,
        count: usize,
    },
    #[error("Johnson row {row:?} has a {what} outside its record field")]
    Range { row: RowId, what: &'static str },
    #[error("committed opening t={t} set {set} b_s={b_s} has a {what} outside its record field")]
    Opening {
        t: u32,
        set: u8,
        b_s: u32,
        what: &'static str,
    },
}

/// One generated table: its file name in the verifier's `whir` directory and its text.
pub struct Table {
    pub file: &'static str,
    pub text: String,
}

/// The grinding bits of the one phase whose site `wanted` accepts. A missing or repeated
/// mandatory phase is an error, never zero bits.
fn phase_bits(
    row: &Row,
    phases: &[Phase],
    phase: &'static str,
    wanted: impl Fn(Site) -> bool,
) -> Result<u32, ExportError> {
    let mut matches = phases.iter().filter(|candidate| wanted(candidate.site));
    match (matches.next(), matches.count()) {
        (Some(found), 0) => Ok(found.bits),
        (first, rest) => Err(ExportError::Phase {
            row: row.id,
            phase,
            count: usize::from(first.is_some()) + rest,
        }),
    }
}

/// The bits of a row's bridge phase, which draws the level-0 challenges of its role.
fn bridge_bits(row: &Row, phases: &[Phase]) -> Result<u32, ExportError> {
    phase_bits(row, phases, "bridge", |site| match row.role() {
        Role::Trace => matches!(site, Site::Bridge | Site::BridgeSampled),
        Role::Static => site == Site::StaticBridges,
        Role::Snapshot => matches!(site, Site::SnapshotBridges | Site::SnapshotBridgesSampled),
    })
}

/// One record: the bridge bits and the level count; per level its kind (0 exact,
/// 1 Johnson, 2 static0), `k`, `c` and `d`, a static0 level's flag (1 when it opens every
/// position), a sampled level's query count (high byte first) and query bits, the batching
/// bits of the next level (0 after the last) and the `k` fold bits; then the closing bits.
fn record(row: &Row) -> Result<Vec<u8>, ExportError> {
    let byte = |value: u64, what: &'static str| {
        u8::try_from(value).map_err(|_| ExportError::Range { row: row.id, what })
    };
    let phases = row.opening_phases(false);
    let mut out = vec![
        byte(bridge_bits(row, &phases)?.into(), "bridge")?,
        byte(row.levels.len() as u64, "level count")?,
    ];
    for (i, body) in row.levels.iter().enumerate() {
        let level = &body.level;
        let next = i + 1;
        let batch = if next < row.levels.len() {
            phase_bits(
                row,
                &phases,
                "batching",
                |site| matches!(site, Site::BatchingSampled(j) | Site::Batching(j) if j == next),
            )?
        } else {
            0
        };
        out.push(level.kind.code());
        for value in [level.k, level.c, level.d] {
            out.push(byte(value.into(), "shape")?);
        }
        if level.kind == LevelKind::Static0 {
            out.push(u8::from(level.all));
        }
        if !level.all {
            let q = u16::try_from(level.q).map_err(|_| ExportError::Range {
                row: row.id,
                what: "query count",
            })?;
            out.extend(q.to_be_bytes());
            out.push(byte(level.gq.into(), "query bits")?);
        }
        out.push(byte(batch.into(), "batching bits")?);
        for &g in &level.gf {
            out.push(byte(g.into(), "fold bits")?);
        }
    }
    for &g in &row.closing_g {
        out.push(byte(g.into(), "closing bits")?);
    }
    Ok(out)
}

fn record_text(row: &Row) -> Result<String, ExportError> {
    let bytes: Vec<_> = record(row)?.iter().map(u8::to_string).collect();
    Ok(format!("&[{}]", bytes.join(", ")))
}

fn header() -> String {
    format!(
        "// @generated by `{JOHNSON_COMMAND}`\n\
         // from scripts/binary_jolt_johnson_schedules.json; do not edit.\n\n\
         #[rustfmt::skip]\n"
    )
}

/// One trace record per `(set, t)`, empty only for an unsupported auxiliary shape.
pub fn johnson_trace_text(traces: &[Row]) -> Result<String, ExportError> {
    let sets = parameter_sets();
    let mut out = header();
    let _ = writeln!(
        out,
        "pub(super) const JOHNSON_ROWS: [(u8, [&[u8]; 32]); {}] = [",
        sets.len()
    );
    for set in sets {
        let _ = writeln!(out, "    ({}, [", set.id());
        for t in 1..=32 {
            let id = RowId::Trace { t, set };
            let record = if let Some(row) = traces.iter().find(|row| row.id == id) {
                record_text(row)?
            } else if has_row(t, set) {
                return Err(ExportError::MissingRow(id));
            } else {
                "&[]".into()
            };
            let _ = writeln!(out, "        {record}, // t = {t}");
        }
        out.push_str("    ]),\n");
    }
    out.push_str("];\n");
    Ok(out)
}

/// A table of one record per row id, in `ids` order, named `name`.
fn rows_text(name: &str, ids: &[RowId], rows: &[Row]) -> Result<String, ExportError> {
    let mut out = header();
    let _ = writeln!(out, "pub(super) const {name}: [&[u8]; {}] = [", ids.len());
    for &id in ids {
        let Some(row) = rows.iter().find(|row| row.id == id) else {
            unreachable!("a certified manifest has every Johnson row")
        };
        let _ = writeln!(out, "    {}, // {id}", record_text(row)?);
    }
    out.push_str("];\n");
    Ok(out)
}

/// The static table text: one record per `b_s`, in increasing order.
pub fn johnson_static_text(statics: &[Row]) -> Result<String, ExportError> {
    let ids: Vec<_> = STATIC_ROW_EXPONENTS
        .map(|b_s| RowId::Static { b_s })
        .collect();
    rows_text("STATIC_JOHNSON", &ids, statics)
}

/// The snapshot table text: one record per `s`, in increasing order.
pub fn johnson_snapshot_text(snapshots: &[Row]) -> Result<String, ExportError> {
    let ids: Vec<_> = SNAPSHOT_EXPONENTS.map(|s| RowId::Snapshot { s }).collect();
    rows_text("SNAPSHOT_JOHNSON", &ids, snapshots)
}

fn tables_with_openings(
    certified: &Certified,
    openings: &[Opening],
) -> Result<[Table; 4], ExportError> {
    let tops: Vec<Row> = certified
        .traces()
        .iter()
        .chain(certified.auxiliary())
        .cloned()
        .collect();
    Ok([
        Table {
            file: "trace_johnson.rs",
            text: johnson_trace_text(&tops)?,
        },
        Table {
            file: "static_johnson.rs",
            text: johnson_static_text(certified.statics())?,
        },
        Table {
            file: "snapshot_johnson.rs",
            text: johnson_snapshot_text(certified.snapshots())?,
        },
        Table {
            file: "committed_johnson.rs",
            text: johnson_committed_text(openings)?,
        },
    ])
}

/// The committed selection table `committed_johnson.rs` for `openings`, which must cover
/// every trace parameter set.
pub fn johnson_committed_table(openings: &Openings) -> Result<Table, ExportError> {
    Ok(Table {
        file: "committed_johnson.rs",
        text: johnson_committed_text(openings.list())?,
    })
}

/// The four Johnson tables of a certified manifest, reusing `openings` for the committed
/// selection table.
pub fn johnson_tables_from(openings: &Openings) -> Result<[Table; 4], ExportError> {
    tables_with_openings(openings.certified(), openings.list())
}

/// The four Johnson tables of a certified manifest, with the committed selections of
/// every trace parameter set.
pub fn johnson_tables(certified: &Certified) -> Result<[Table; 4], ExportError> {
    let openings = committed_openings(
        certified.traces(),
        certified.statics(),
        &trace_parameter_sets(),
    );
    tables_with_openings(certified, &openings)
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::certificate::{check, check_snapshot, check_static, check_trace};
    use crate::cost::TRACE_EXPONENTS;
    use crate::emit::{parse_manifest, Manifest};
    use crate::report::openings;
    use binary_jolt_verifier::commitment::BitsGeometry;
    use binary_jolt_verifier::grinding::GrindBits;
    use binary_jolt_verifier::whir::params::{ParameterSet, Schedule};

    fn manifest() -> Manifest {
        parse_manifest(
            include_str!("../../../scripts/binary_jolt_johnson_schedules.json"),
            &parameter_sets(),
        )
        .unwrap()
    }

    fn johnson_row(manifest: &Manifest, t: u32, set: ParameterSet) -> Row {
        check_trace(manifest, RowId::Trace { t, set }).unwrap()
    }

    /// The verifier's bridge grinding bits for a public Johnson trace opening.
    fn runtime_bridge_bits(t: u32, set: ParameterSet) -> Option<GrindBits> {
        Schedule::public_trace(
            BitsGeometry {
                log_rows: t as usize,
            },
            set,
        )
        .unwrap()
        .parameters()
        .bridge_grind_bits
    }

    /// The sampled trace-bridge example has 156 list candidates and 437 bad words.
    #[test]
    fn sampled_bridge_loss_needs_nine_bits() {
        let (n, degree, a) = (1u128 << 19, (1u128 << 18) + 4, 371_223u128);
        let ell = n * (a - degree) / (a * a - n * degree);
        let units = 125 + 2 * ell;
        let bits = (units - 1).bit_width();
        assert_eq!((ell, units, bits), (156, 437, 9));
    }

    /// Every runtime Johnson schedule grinds its bridge at the bits of the certified bridge
    /// phase that its level-0 kind requires: `BridgeSampled` for Johnson, `Bridge` otherwise.
    #[test]
    fn every_johnson_bridge_matches_its_certified_phase() {
        let manifest = manifest();
        for set in parameter_sets() {
            for t in (1..=32).filter(|&t| has_row(t, set)) {
                let row = johnson_row(&manifest, t, set);
                let site = if row.levels[0].level.kind == LevelKind::Johnson {
                    Site::BridgeSampled
                } else {
                    Site::Bridge
                };
                let phases = row.opening_phases(false);
                let certified: Vec<_> = phases.iter().filter(|phase| phase.site == site).collect();
                assert_eq!(certified.len(), 1, "{:?}", row.id);
                assert_eq!(
                    runtime_bridge_bits(t, set),
                    GrindBits::new(certified[0].bits),
                    "{:?}",
                    row.id
                );
            }
        }
    }

    #[test]
    fn a_missing_bridge_phase_is_an_error() {
        let row = johnson_row(&manifest(), 22, ParameterSet::new(1).unwrap());
        let phases: Vec<_> = row
            .opening_phases(false)
            .into_iter()
            .filter(|phase| !matches!(phase.site, Site::Bridge | Site::BridgeSampled))
            .collect();
        assert_eq!(
            bridge_bits(&row, &phases),
            Err(ExportError::Phase {
                row: row.id,
                phase: "bridge",
                count: 0,
            })
        );
    }

    /// The committed verifier table is the planner's output for the committed manifest:
    /// a manifest or planner change without `--write-johnson` fails here.
    #[test]
    fn johnson_table_is_current() {
        let manifest = manifest();
        let mut traces = Vec::new();
        for t in 1..=32 {
            for set in parameter_sets().into_iter().filter(|&set| has_row(t, set)) {
                let top = johnson_row(&manifest, t, set);
                traces.push(top);
            }
        }
        assert!(
            johnson_trace_text(&traces).unwrap()
                == include_str!("../../binary-jolt-verifier/src/whir/trace_johnson.rs"),
            "stale Johnson trace table; run `{JOHNSON_COMMAND}`"
        );
    }

    #[test]
    fn static_table_is_current() {
        let manifest = manifest();
        let statics: Vec<_> = STATIC_ROW_EXPONENTS
            .map(|b_s| check_static(&manifest, b_s).unwrap())
            .collect();
        assert!(
            johnson_static_text(&statics).unwrap()
                == include_str!("../../binary-jolt-verifier/src/whir/static_johnson.rs"),
            "stale Johnson static table; run `{JOHNSON_COMMAND}`"
        );
    }

    #[test]
    fn snapshot_table_is_current() {
        let manifest = manifest();
        let snapshots: Vec<_> = SNAPSHOT_EXPONENTS
            .map(|s| check_snapshot(&manifest, s).unwrap())
            .collect();
        assert!(
            johnson_snapshot_text(&snapshots).unwrap()
                == include_str!("../../binary-jolt-verifier/src/whir/snapshot_johnson.rs"),
            "stale Johnson snapshot table; run `{JOHNSON_COMMAND}`"
        );
    }

    #[test]
    fn committed_table_is_current() {
        let manifest = manifest();
        let sets = trace_parameter_sets();
        let mut traces = Vec::new();
        for t in 1..=32 {
            for &set in &sets {
                let top = johnson_row(&manifest, t, set);
                traces.push(top);
            }
        }
        let statics: Vec<_> = STATIC_ROW_EXPONENTS
            .map(|b_s| check_static(&manifest, b_s).unwrap())
            .collect();
        let openings = committed_openings(&traces, &statics, &sets);
        assert!(
            johnson_committed_text(&openings).unwrap()
                == include_str!("../../binary-jolt-verifier/src/whir/committed_johnson.rs"),
            "stale Johnson committed table; run `{JOHNSON_COMMAND}`"
        );
    }

    // keep: (b) commitment compatibility must not substitute r1-s1 on committed r1-s2 traces
    #[test]
    fn default_committed_openings_use_r1_s2() {
        let certified = check(&manifest()).unwrap();
        let set = ParameterSet::default();
        let selected = openings(&certified, &[set]).unwrap();
        assert_eq!(set.id(), 5);
        assert_eq!(
            selected.list().len(),
            TRACE_EXPONENTS.count() * STATIC_ROW_EXPONENTS.count()
        );
        for opening in selected.list() {
            assert_eq!(
                opening.source.set, set,
                "t={}, b_s={}",
                opening.t, opening.b_s
            );
        }
    }

    // keep: (a) johnson_committed_table rejects Openings missing a trace parameter set
    #[test]
    fn committed_table_rejects_partial_sets() {
        let certified = check(&manifest()).unwrap();
        let sets = trace_parameter_sets();
        let partial = openings(&certified, &sets[..1]).unwrap();
        assert!(matches!(
            johnson_committed_table(&partial),
            Err(ExportError::MissingOpening { .. })
        ));
    }
}
