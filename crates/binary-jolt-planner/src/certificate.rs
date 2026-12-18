//! The certificate: rebuild every manifest row from its recorded decisions, including
//! each Johnson round's witness `(m, D, B)`, and verify every hypothesis and
//! every phase bound exactly, without searching. It proves feasibility, not byte
//! optimality or Rust conformance.

use std::sync::Arc;

use binary_jolt_arith::LOG_T_MAX;
use num::bigint::BigUint;
use num::One;
use rayon::prelude::*;
use thiserror::Error;

use binary_jolt_verifier::whir::params::LevelKind;

use crate::bounds::{affine_mca_at, johnson};
use crate::compose::{execution_rows, public_floor, public_front_ends};
use crate::emit::{Manifest, ManifestError, RecordedRow};
use crate::exact::Dyadic;
use crate::geometry::level0_layout;
use crate::levels::{final_degree, level_body, Body, Level};
use crate::phases::{
    closing_bits, entry_phases, fold_phase_errors, positions_error, COMMIT_SAMPLE_ERROR_BITS,
    SAMPLED_SNAPSHOT_FROM,
};
use crate::row::{Role, Row, RowId};
use crate::search::{jobs, level_caps, make_row, rates};
use binary_jolt_verifier::grinding::policy::DEFAULT_MAX_BITS;

/// A manifest row that fails a hypothesis or a bound.
#[derive(Debug, Error)]
#[error("{row}: {what}")]
pub struct CertificateError {
    pub row: RowId,
    pub what: String,
}

struct Checker {
    row: RowId,
}

impl Checker {
    fn ensure(&self, holds: bool, what: impl FnOnce() -> String) -> Result<(), CertificateError> {
        if holds {
            Ok(())
        } else {
            Err(CertificateError {
                row: self.row,
                what: what(),
            })
        }
    }
}

/// Recomputes one recorded level's body from its decisions alone.
fn rebuild_level(v: &Level) -> Option<Body> {
    let witnesses = (v.kind == LevelKind::Johnson).then_some(v.mca.as_slice());
    let body = level_body(v.k, v.c, v.d, v.a0, v.kind, v.gq, witnesses)?;
    (body.level.q == v.q && body.level.all == v.all && body.level.gf == v.gf).then_some(body)
}

fn verify_level(
    check: &Checker,
    v: &Level,
    previous: Option<&Level>,
) -> Result<(), CertificateError> {
    v.well_formed().map_err(|what| CertificateError {
        row: check.row,
        what,
    })?;
    let (k, c, d) = (v.k, v.c, v.d);
    let (n, big_k) = (v.n(), v.big_k());
    check.ensure(big_k + u64::from(k) < n, || {
        format!("folded degree must stay below n - 1 at {v:?}")
    })?;
    if let Some(p) = previous {
        check.ensure(c + k == p.c && d < p.d && d + k < p.d + p.k, || {
            format!("level {v:?} does not follow {p:?}")
        })?;
        check.ensure(
            matches!(v.kind, LevelKind::Johnson | LevelKind::Exact),
            || format!("later level kind {:?}", v.kind),
        )?;
    }
    if v.kind == LevelKind::Johnson {
        let (a0, degree) = (v.a0.unwrap_or(0), final_degree(k, c));
        check.ensure(
            u128::from(a0) * u128::from(a0) > u128::from(n) * u128::from(degree)
                && a0 + u64::from(k) < n,
            || format!("A0 out of range at {v:?}"),
        )?;
        check.ensure(u64::from(k) <= big_k, || {
            format!("overflow shortcut needs k <= K at {v:?}")
        })?;
        for (j, &(m, big_d, b)) in v.mca.iter().enumerate() {
            let agree = a0 + j as u64 + 1;
            let mca = affine_mca_at(n, degree, agree, m, big_d, b);
            check.ensure(
                mca.as_ref().is_some_and(|x| {
                    u128::from(b) * u128::from(b) > u128::from(n) * u128::from(degree + 1)
                        && degree + 1 < b
                        && b < agree
                        && x.big_m >= 1
                }),
                || format!("Theorem 4.10 hypotheses at the recorded witness, round {j} of {v:?}"),
            )?;
            check.ensure(johnson(n, degree, agree - 1).is_some(), || {
                format!("parent list of round {j} of {v:?}")
            })?;
        }
        check.ensure(johnson(n, degree, a0).is_some(), || {
            format!("entry list of {v:?}")
        })?;
    }
    let folds = fold_phase_errors(v);
    check.ensure(folds.is_some(), || {
        format!("recorded folds do not rebuild at {v:?}")
    })?;
    for (error, bits) in folds.unwrap_or_default() {
        check.ensure(error.filtered_within_target(bits), || {
            format!("fold error above 2^-128 at {v:?}")
        })?;
    }
    if v.all {
        check.ensure(v.gq == 0 && n < 1 << 32, || {
            format!("all-positions level {v:?}")
        })?;
    } else {
        check.ensure(positions_error(v, v.q).filtered_within_target(v.gq), || {
            format!("positions error above 2^-128 at {v:?}")
        })?;
        if v.q > 1 {
            check.ensure(
                !positions_error(v, v.q - 1).filtered_within_target(v.gq),
                || format!("Q not minimal at {v:?}"),
            )?;
        }
    }
    Ok(())
}

/// Rebuilds and verifies one recorded row (`verify_row` of the ledger).
pub fn verify_row(recorded: &RecordedRow) -> Result<Row, CertificateError> {
    let check = Checker { row: recorded.id };
    let (mu, role, levels) = (recorded.mu, recorded.role, &recorded.levels);
    check.ensure(
        mu == recorded.id.mu() && role == recorded.id.role() && !levels.is_empty(),
        || "mu, role or levels".into(),
    )?;
    // `verify_level` checks `Level::well_formed` first, so every level computation below,
    // including the closing vector of `res`, sees a level with defined sizes and priced
    // grinding sites, whoever built the row.
    for (i, v) in levels.iter().enumerate() {
        verify_level(&check, v, i.checked_sub(1).map(|p| &levels[p]))?;
    }
    let res = levels[levels.len() - 1].c;
    let r0 = levels[0].d - levels[0].c;
    check.ensure(levels.iter().map(|v| v.k).sum::<u32>() + res == mu, || {
        "lane total".into()
    })?;
    let layout = level0_layout(mu, r0);
    check.ensure((levels[0].k, levels[0].c, levels[0].d) == layout, || {
        "level-0 layout".into()
    })?;
    check.ensure(recorded.closing_g == closing_bits(res), || {
        "closing bits".into()
    })?;
    let kind0_ok = match role {
        Role::Static => levels[0].kind == LevelKind::Static0,
        Role::Trace | Role::Snapshot => {
            matches!(levels[0].kind, LevelKind::Johnson | LevelKind::Exact)
        }
    };
    check.ensure(kind0_ok, || "level-0 kind".into())?;
    let mut bodies = Vec::with_capacity(levels.len());
    for v in levels {
        let body = rebuild_level(v);
        check.ensure(body.is_some(), || format!("level {v:?} does not rebuild"))?;
        bodies.extend(body.map(Arc::new));
    }
    for (i, v) in bodies.iter().enumerate() {
        let caps = level_caps(recorded.id, i, DEFAULT_MAX_BITS);
        check.ensure(
            v.level.gq <= caps.positions && v.level.gf.iter().all(|&g| g <= caps.site),
            || format!("grinding cap exceeded at level {i}"),
        )?;
        let previous_q = i.checked_sub(1).map(|p| bodies[p].level.q);
        let (entry, _) = entry_phases(&v.level, i, previous_q, role, mu);
        for p in entry {
            check.ensure(p.bits <= caps.site && p.within_target(), || {
                format!("entry phase {} of level {i}", p.site)
            })?;
        }
    }
    let row = make_row(recorded.id, bodies);
    check.ensure(row.is_some(), || "an entry phase is infeasible".into())?;
    let row = row.unwrap_or_else(|| unreachable!());
    let (bytes_num, bytes_den) = row.bytes.fraction();
    let (seconds_num, seconds_den) = row.seconds.fraction();
    check.ensure(
        (bytes_num, bytes_den) == recorded.bytes
            && (BigUint::from(seconds_num), BigUint::from(seconds_den)) == recorded.seconds,
        || "bytes or seconds differ from the rebuilt schedule".into(),
    )?;
    check.ensure(row.ps == recorded.model_picoseconds, || {
        "modelled picoseconds differ from the rebuilt schedule".into()
    })?;
    check.ensure(
        row.commit_sample_bytes == recorded.commit_sample_bytes,
        || "commit sample bytes".into(),
    )?;
    for p in row.opening_phases(false).iter().chain(&row.commit_phases()) {
        check.ensure(p.bits <= DEFAULT_MAX_BITS && p.within_target(), || {
            format!("phase {} above 2^-128", p.site)
        })?;
    }
    Ok(row)
}

/// Certified rows of a manifest, in manifest order. Only [`check`] builds one, so it
/// holds exactly one row per id of [`jobs`].
pub struct Certified {
    traces: Vec<Row>,
    statics: Vec<Row>,
    snapshots: Vec<Row>,
    auxiliary: Vec<Row>,
    auxiliary_pricing: Vec<Row>,
    public_kappa_milli: u64,
}

impl Certified {
    /// The least `floor(1000 kappa_avg)` of the public program over every row.
    pub fn public_kappa_milli(&self) -> u64 {
        self.public_kappa_milli
    }

    pub fn traces(&self) -> &[Row] {
        &self.traces
    }

    pub fn statics(&self) -> &[Row] {
        &self.statics
    }

    pub fn snapshots(&self) -> &[Row] {
        &self.snapshots
    }

    /// The trace-role rows of the auxiliary sets. They are outside
    /// part of the public program.
    pub fn auxiliary(&self) -> &[Row] {
        &self.auxiliary
    }

    /// Speculative BitZ prices, without runtime schedule identities.
    pub fn auxiliary_pricing(&self) -> &[Row] {
        &self.auxiliary_pricing
    }
}

fn find(rows: &[RecordedRow], id: RowId) -> Result<&RecordedRow, CertificateError> {
    rows.iter().find(|r| r.id == id).ok_or(CertificateError {
        row: id,
        what: "missing from the manifest".into(),
    })
}

pub(crate) fn check_trace(manifest: &Manifest, id: RowId) -> Result<Row, CertificateError> {
    let (rate, shrink) = rates(id);
    let section = match id.section() {
        "auxiliary" => &manifest.auxiliary,
        "auxiliary_pricing" => &manifest.auxiliary_pricing,
        _ => &manifest.traces,
    };
    let recorded = find(section, id)?;
    let check = Checker { row: id };
    let levels = &recorded.levels;
    check.ensure(
        levels
            .first()
            .is_some_and(|v| v.d.checked_sub(v.c) == Some(rate)),
        || "level-0 rate".into(),
    )?;
    check.ensure(levels.windows(2).all(|w| w[1].d + shrink == w[0].d), || {
        "trace shrink".into()
    })?;
    verify_row(recorded)
}

pub(crate) fn check_static(manifest: &Manifest, b_s: u32) -> Result<Row, CertificateError> {
    let id = RowId::Static { b_s };
    let recorded = find(&manifest.statics, id)?;
    let check = Checker { row: id };
    let level0 = recorded.levels.first();
    check.ensure(
        level0.is_some_and(|v| v.d.checked_sub(v.c) == Some(3)),
        || "static rate".into(),
    )?;
    check.ensure(level0.is_some_and(|v| v.k == 5.min(b_s - 1)), || {
        "the static key layout is unchanged".into()
    })?;
    verify_row(recorded)
}

pub(crate) fn check_snapshot(manifest: &Manifest, s: u32) -> Result<Row, CertificateError> {
    let id = RowId::Snapshot { s };
    let recorded = find(&manifest.snapshots, id)?;
    let check = Checker { row: id };
    check.ensure(
        recorded
            .levels
            .first()
            .is_some_and(|v| v.d.checked_sub(v.c) == Some(1)),
        || "snapshot rate".into(),
    )?;
    let row = verify_row(recorded)?;
    // From SAMPLED_SNAPSHOT_FROM on, level 0 is Johnson and the canonical commit
    // session draws its samples; below it, level 0 is exact and the session only absorbs.
    let commit = row.commit_phases();
    let sampled = s >= SAMPLED_SNAPSHOT_FROM;
    check.ensure(
        (row.levels[0].level.kind == LevelKind::Johnson) == sampled && commit.is_empty() != sampled,
        || format!("snapshot commit sampling: level-0 kind or commit samples at s = {s}"),
    )?;
    let ceiling = Dyadic::new(BigUint::one(), COMMIT_SAMPLE_ERROR_BITS);
    check.ensure(commit.iter().all(|p| p.error <= ceiling), || {
        "snapshot commit sampling: a commit sample phase above 2^-176".into()
    })?;
    Ok(row)
}

/// Certifies every row of a manifest (`check` of the ledger). The manifest must hold
/// exactly one row per id of [`jobs`].
pub fn check(manifest: &Manifest) -> Result<Certified, ManifestError> {
    let ids = jobs();
    let recorded = manifest.traces.len()
        + manifest.statics.len()
        + manifest.snapshots.len()
        + manifest.auxiliary.len()
        + manifest.auxiliary_pricing.len();
    if recorded != ids.len() {
        return Err(ManifestError::new(format!(
            "{recorded} rows, expected {}",
            ids.len()
        )));
    }
    let rows = ids
        .par_iter()
        .with_max_len(1)
        .map(|&id| match id {
            RowId::Trace { .. } | RowId::AuxiliaryPricing { .. } => check_trace(manifest, id),
            RowId::Static { b_s } => check_static(manifest, b_s),
            RowId::Snapshot { s } => check_snapshot(manifest, s),
        })
        .collect::<Result<Vec<Row>, CertificateError>>()
        .map_err(|e| ManifestError::new(e.to_string()))?;
    let error = |e: CertificateError| ManifestError::new(e.to_string());
    let front_ends: Vec<_> = (1..=u32::from(LOG_T_MAX))
        .into_par_iter()
        .map(public_front_ends)
        .collect();
    let public = execution_rows(&rows).collect::<Vec<_>>();
    let floors = public
        .par_iter()
        .with_max_len(1)
        .map(|row| {
            let t = row.mu() - 1;
            let (holds, milli) = public_floor(row, &front_ends[(t - 1) as usize]);
            Checker { row: row.id }
                .ensure(holds, || {
                    format!("public kappa_avg {milli} / 1000 below the floor or eta above 2^-128")
                })
                .map(|()| milli)
        })
        .collect::<Result<Vec<u64>, CertificateError>>()
        .map_err(error)?;
    let mut certified = Certified {
        traces: Vec::new(),
        statics: Vec::new(),
        snapshots: Vec::new(),
        auxiliary: Vec::new(),
        auxiliary_pricing: Vec::new(),
        public_kappa_milli: floors.into_iter().min().unwrap_or(u64::MAX),
    };
    for row in rows {
        match row.id.section() {
            "auxiliary" => certified.auxiliary.push(row),
            "auxiliary_pricing" => certified.auxiliary_pricing.push(row),
            "statics" => certified.statics.push(row),
            "snapshots" => certified.snapshots.push(row),
            _ => certified.traces.push(row),
        }
    }
    Ok(certified)
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use serde_json::Value;

    use super::*;
    use crate::emit::{parse_manifest, parse_row};
    use crate::search::{has_row, parameter_sets};
    use binary_jolt_verifier::whir::params::SetRole;

    /// The `s = 12` snapshot as one exact level that opens every position: a priced,
    /// feasible opening, but not the sampled Johnson session that `SAMPLED_SNAPSHOT_FROM`
    /// requires from `s = 12` on.
    const EXACT_S12: &str = r#"{"mu": 13, "role": "snapshot", "levels": [{"kind": "exact", "k": 5, "c": 8, "d": 9, "A0": null, "gq": 0, "Q": 512, "all": true, "gf": [1, 1, 1, 1, 1]}], "closing_g": [1, 1, 1, 1, 1, 1, 1, 4], "bytes": ["5671621614123159029831102889592645830369371", "21267647932558653966460912964485513216"], "seconds": ["5664275090257", "518062080000000000"], "model_picoseconds": 259897832, "commit_sample_bytes": 0, "s": 12}"#;

    #[test]
    fn exact_snapshot_at_s12_is_rejected() {
        let row = parse_row(&serde_json::from_str::<Value>(EXACT_S12).unwrap(), &[]).unwrap();
        assert!(verify_row(&row).is_ok());
        let mut manifest = parse_manifest(
            include_str!("../../../scripts/binary_jolt_johnson_schedules.json"),
            &parameter_sets(),
        )
        .unwrap();
        assert!(check_snapshot(&manifest, 12).is_ok());
        let slot = manifest
            .snapshots
            .iter_mut()
            .find(|r| r.id == RowId::Snapshot { s: 12 })
            .unwrap();
        *slot = row;
        let err = check_snapshot(&manifest, 12).unwrap_err();
        assert!(err.what.starts_with("snapshot commit sampling"), "{err}");
    }

    /// Every auxiliary-set row (r5-s1 to r8-s1) certifies at each `t` whose level-0
    /// domain fits, with every opening and commit-sample phase within 2^-128 after
    /// grinding, and no row exists past that domain.
    #[test]
    fn auxiliary_rows_meet_the_soundness_target() {
        let manifest = parse_manifest(
            include_str!("../../../scripts/binary_jolt_johnson_schedules.json"),
            &parameter_sets(),
        )
        .unwrap();
        let mut rows = Vec::new();
        for set in parameter_sets() {
            if set.role() != SetRole::Auxiliary {
                continue;
            }
            let last = 36 - u32::from(set.log_inverse_rate());
            for t in 1..=32 {
                let id = RowId::Trace { t, set };
                assert_eq!(has_row(t, set), t <= last, "{id}");
                let Ok(row) = check_trace(&manifest, id) else {
                    assert!(t > last, "{id}");
                    continue;
                };
                assert!(t <= last, "{id}");
                for phase in row.opening_phases(false).iter().chain(&row.commit_phases()) {
                    assert!(phase.within_target(), "{id} {}", phase.site);
                }
                rows.push((t, set.id()));
            }
        }
        assert_eq!(rows.len(), 31 + 30 + 29 + 28);
        let recorded: Vec<_> = manifest
            .auxiliary
            .iter()
            .map(|r| match r.id {
                RowId::Trace { t, set } => (t, set.id()),
                id => unreachable!("{id} is not an auxiliary row"),
            })
            .collect();
        rows.sort_unstable();
        assert_eq!(recorded, rows);
    }

    /// A row whose last level has `c = 0` keeps its lane total and level-0 layout, but has
    /// no final message; `check` must reject it before building its closing sites.
    #[test]
    fn check_rejects_a_level_without_a_final_message() {
        let mut manifest = parse_manifest(
            include_str!("../../../scripts/binary_jolt_johnson_schedules.json"),
            &parameter_sets(),
        )
        .unwrap();
        let row = manifest
            .traces
            .iter_mut()
            .find(|r| r.levels.len() > 1)
            .unwrap();
        let last = row.levels.last_mut().unwrap();
        last.k += last.c;
        last.c = 0;
        let err = check(&manifest).err().unwrap();
        assert!(err.to_string().contains(": level shape "), "{err}");
    }

    // keep: (b) the native composition floor skips auxiliary rows and physical-only row exponents
    #[test]
    fn native_floor_rows_are_admitted_executions() {
        let manifest = parse_manifest(
            include_str!("../../../scripts/binary_jolt_johnson_schedules.json"),
            &parameter_sets(),
        )
        .unwrap();
        let set = manifest
            .traces
            .iter()
            .find_map(|row| match row.id {
                RowId::Trace { set, .. } => Some(set),
                _ => None,
            })
            .unwrap();
        let native = RowId::Trace {
            t: u32::from(LOG_T_MAX),
            set,
        };
        let rows = [
            native,
            RowId::Trace { t: 32, set },
            manifest.auxiliary[0].id,
        ]
        .map(|id| check_trace(&manifest, id).unwrap());
        let ids: Vec<_> = execution_rows(&rows).map(|row| row.id).collect();
        assert_eq!(ids, [native]);
    }
}
