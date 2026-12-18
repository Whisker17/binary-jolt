//! The schedule manifest `scripts/binary_jolt_johnson_schedules.json`: writing it in
//! canonical line-per-row JSON layout and reading its recorded decisions.

use std::fmt::Write as _;

use binary_jolt_verifier::whir::params::LevelKind;
use binary_jolt_verifier::whir::params::ParameterSet;
use num::bigint::BigUint;
use serde_json::Value;
use thiserror::Error;

use crate::exact::{FIELD_BITS, SYMBOL_BYTES};
use crate::levels::Level;
use crate::phases::{COMMIT_SAMPLES, OOD_SAMPLES};
use crate::row::{Role, Row, RowId};
use binary_jolt_verifier::grinding::policy::DEFAULT_MAX_BITS;

pub const SCHEMA: &str = "f128-johnson-v1";
const COMMITTED_SELECTION: &str = "compatible-manifest-sources-v1";
/// The numerical header fields, in manifest order. The certificate assumes these values,
/// so a manifest must declare exactly them.
const HEADER: [(&str, u32); 4] = [
    ("field_bits", FIELD_BITS),
    ("symbol_bytes", SYMBOL_BYTES),
    ("ood_samples", OOD_SAMPLES),
    ("commit_samples", COMMIT_SAMPLES),
];
/// The row sections, in manifest order; [`RowId::section`] places each row.
const SECTIONS: [&str; 5] = [
    "traces",
    "statics",
    "snapshots",
    "auxiliary",
    "auxiliary_pricing",
];
const SEARCH: &str = "eta grid i/3200 (i<8), i/400 (i<=40), i/100 (11<=i<=20); exact geometry DP; bytes then difficulty bits";
const GRINDING_POLICY: &str = "bytes-then-bits-v1";

/// A JSON value with ordered object keys.
enum Json {
    Null,
    Bool(bool),
    Int(u128),
    Str(String),
    List(Vec<Json>),
    Object(Vec<(&'static str, Json)>),
}

impl Json {
    /// The value on one line, as Python's `json.dumps` writes it (separators `", "` and
    /// `": "`, ASCII escapes).
    fn write(&self, out: &mut String) {
        match self {
            Json::Null => out.push_str("null"),
            Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Json::Int(i) => {
                let _ = write!(out, "{i}");
            }
            Json::Str(s) => {
                out.push('"');
                for ch in s.chars() {
                    match ch {
                        '"' => out.push_str("\\\""),
                        '\\' => out.push_str("\\\\"),
                        c if c.is_ascii() && !c.is_ascii_control() => out.push(c),
                        c => {
                            let _ = write!(out, "\\u{:04x}", c as u32);
                        }
                    }
                }
                out.push('"');
            }
            Json::List(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    item.write(out);
                }
                out.push(']');
            }
            Json::Object(fields) => {
                out.push('{');
                for (i, (key, value)) in fields.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    let _ = write!(out, "\"{key}\": ");
                    value.write(out);
                }
                out.push('}');
            }
        }
    }
}

fn int(x: impl Into<u128>) -> Json {
    Json::Int(x.into())
}

fn fraction(num: &BigUint, den: &BigUint) -> Json {
    Json::List(vec![Json::Str(num.to_string()), Json::Str(den.to_string())])
}

fn level_json(v: &Level) -> Json {
    let mut fields = vec![
        ("kind", Json::Str(v.kind.name().into())),
        ("k", int(v.k)),
        ("c", int(v.c)),
        ("d", int(v.d)),
        ("A0", v.a0.map_or(Json::Null, int)),
        ("gq", int(v.gq)),
        ("Q", int(v.q)),
        ("all", Json::Bool(v.all)),
        ("gf", Json::List(v.gf.iter().map(|&g| int(g)).collect())),
    ];
    if v.kind == LevelKind::Johnson {
        fields.push((
            "mca",
            Json::List(
                v.mca
                    .iter()
                    .map(|&(m, big_d, b)| Json::List(vec![int(m), int(big_d), int(b)]))
                    .collect(),
            ),
        ));
    }
    Json::Object(fields)
}

fn row_json(row: &Row) -> Json {
    let (bytes_num, bytes_den) = row.bytes.fraction();
    let (seconds_num, seconds_den) = row.seconds.fraction();
    let mut fields = vec![
        ("mu", int(row.mu())),
        ("role", Json::Str(row.role().name().into())),
        (
            "levels",
            Json::List(row.levels.iter().map(|b| level_json(&b.level)).collect()),
        ),
        (
            "closing_g",
            Json::List(row.closing_g.iter().map(|&g| int(g)).collect()),
        ),
        ("bytes", fraction(&bytes_num, &bytes_den)),
        (
            "seconds",
            fraction(&seconds_num.into(), &seconds_den.into()),
        ),
        ("model_picoseconds", int(row.ps)),
        ("commit_sample_bytes", int(row.commit_sample_bytes)),
    ];
    match row.id {
        RowId::Trace { t, set } => fields.extend([
            ("t", int(t)),
            ("set_id", int(set.id())),
            ("set", Json::Str(set.name().into())),
        ]),
        RowId::AuxiliaryPricing { t, rate } => {
            fields.extend([("t", int(t)), ("rate", int(rate)), ("shrink", int(1u32))]);
        }
        RowId::Static { b_s } => fields.push(("b_s", int(b_s))),
        RowId::Snapshot { s } => fields.push(("s", int(s))),
    }
    Json::Object(fields)
}

/// The manifest text, rows in manifest order: each top-level key on its own line, each
/// row on its own line, and a trailing newline. The auxiliary sets' rows come last, in
/// `auxiliary`.
pub fn manifest_text(rows: &[Row]) -> String {
    let section = |key: &'static str| {
        let rows = rows.iter().filter(|r| r.id.section() == key);
        (key, Json::List(rows.map(row_json).collect()))
    };
    let mut fields = vec![("schema", Json::Str(SCHEMA.into()))];
    fields.extend(HEADER.map(|(key, value)| (key, int(value))));
    fields.extend([
        ("grinding_policy", Json::Str(GRINDING_POLICY.into())),
        ("max_grinding_bits", int(DEFAULT_MAX_BITS)),
        ("committed_selection", Json::Str(COMMITTED_SELECTION.into())),
        ("search", Json::Str(SEARCH.into())),
    ]);
    fields.extend(SECTIONS.map(section));
    let mut out = String::from("{\n");
    for (i, (key, value)) in fields.iter().enumerate() {
        if i > 0 {
            out.push_str(",\n");
        }
        let _ = write!(out, " \"{key}\": ");
        match value {
            Json::List(rows) if !rows.is_empty() => {
                out.push_str("[\n");
                for (j, row) in rows.iter().enumerate() {
                    if j > 0 {
                        out.push_str(",\n");
                    }
                    out.push_str("  ");
                    row.write(&mut out);
                }
                out.push_str("\n ]");
            }
            value => value.write(&mut out),
        }
    }
    out.push_str("\n}\n");
    out
}

/// A malformed manifest.
#[derive(Debug, Error)]
#[error("manifest: {0}")]
pub struct ManifestError(String);

impl ManifestError {
    pub fn new(what: impl Into<String>) -> Self {
        Self(what.into())
    }
}

fn bad(what: impl Into<String>) -> ManifestError {
    ManifestError::new(what)
}

/// A row as the manifest records it, before its levels are rebuilt.
#[derive(Clone, Debug)]
pub struct RecordedRow {
    pub id: RowId,
    pub mu: u32,
    pub role: Role,
    pub levels: Vec<Level>,
    pub closing_g: Vec<u32>,
    pub bytes: (BigUint, BigUint),
    pub seconds: (BigUint, BigUint),
    pub model_picoseconds: u128,
    pub commit_sample_bytes: u64,
}

/// The manifest's rows by section. Only [`parse_manifest`] builds one outside this crate,
/// so every level it holds passed `Level::well_formed`.
pub struct Manifest {
    pub(crate) traces: Vec<RecordedRow>,
    pub(crate) statics: Vec<RecordedRow>,
    pub(crate) snapshots: Vec<RecordedRow>,
    /// The trace-role rows of the auxiliary sets.
    pub(crate) auxiliary: Vec<RecordedRow>,
    pub(crate) auxiliary_pricing: Vec<RecordedRow>,
}

fn field<'a>(value: &'a Value, key: &str) -> Result<&'a Value, ManifestError> {
    value.get(key).ok_or_else(|| bad(format!("missing {key}")))
}

fn uint(value: &Value, key: &str) -> Result<u64, ManifestError> {
    field(value, key)?
        .as_u64()
        .ok_or_else(|| bad(format!("{key} is not an integer")))
}

fn small(value: &Value, key: &str) -> Result<u32, ManifestError> {
    u32::try_from(uint(value, key)?).map_err(|_| bad(format!("{key} is too large")))
}

fn uints(value: &Value, key: &str) -> Result<Vec<u64>, ManifestError> {
    field(value, key)?
        .as_array()
        .ok_or_else(|| bad(format!("{key} is not a list")))?
        .iter()
        .map(|x| {
            x.as_u64()
                .ok_or_else(|| bad(format!("{key} holds a non-integer")))
        })
        .collect()
}

fn smalls(value: &Value, key: &str) -> Result<Vec<u32>, ManifestError> {
    uints(value, key)?
        .into_iter()
        .map(|x| u32::try_from(x).map_err(|_| bad(format!("{key} is too large"))))
        .collect()
}

fn text<'a>(value: &'a Value, key: &str) -> Result<&'a str, ManifestError> {
    field(value, key)?
        .as_str()
        .ok_or_else(|| bad(format!("{key} is not a string")))
}

fn pair(value: &Value, key: &str) -> Result<(BigUint, BigUint), ManifestError> {
    let items = field(value, key)?
        .as_array()
        .filter(|a| a.len() == 2)
        .ok_or_else(|| bad(format!("{key} is not a pair")))?;
    let parse = |x: &Value| -> Result<BigUint, ManifestError> {
        x.as_str()
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| bad(format!("{key} holds a non-decimal")))
    };
    Ok((parse(&items[0])?, parse(&items[1])?))
}

fn parse_level(value: &Value) -> Result<Level, ManifestError> {
    let kind =
        LevelKind::from_name(text(value, "kind")?).ok_or_else(|| bad("unknown level kind"))?;
    let a0 = match field(value, "A0")? {
        Value::Null => None,
        x => Some(x.as_u64().ok_or_else(|| bad("A0 is not an integer"))?),
    };
    let mca = if kind == LevelKind::Johnson {
        field(value, "mca")?
            .as_array()
            .ok_or_else(|| bad("mca is not a list"))?
            .iter()
            .map(|w| match w.as_array().map(Vec::as_slice) {
                Some([m, big_d, b]) => match (m.as_u64(), big_d.as_u64(), b.as_u64()) {
                    (Some(m), Some(big_d), Some(b)) => Ok((m, big_d, b)),
                    _ => Err(bad("witness entries")),
                },
                _ => Err(bad("a witness is not a triple")),
            })
            .collect::<Result<_, _>>()?
    } else {
        Vec::new()
    };
    let level = Level {
        kind,
        k: small(value, "k")?,
        c: small(value, "c")?,
        d: small(value, "d")?,
        a0,
        gq: small(value, "gq")?,
        q: uint(value, "Q")?,
        all: field(value, "all")?
            .as_bool()
            .ok_or_else(|| bad("all is not a bool"))?,
        gf: smalls(value, "gf")?,
        mca,
    };
    level.well_formed().map_err(bad)?;
    Ok(level)
}

pub(crate) fn parse_row(
    value: &Value,
    sets: &[ParameterSet],
) -> Result<RecordedRow, ManifestError> {
    let role = Role::parse(text(value, "role")?).ok_or_else(|| bad("unknown role"))?;
    let id = match role {
        Role::Trace if value.get("rate").is_some() => {
            let t = small(value, "t")?;
            let rate = small(value, "rate")?;
            if !(1..=22).contains(&t)
                || !(9..=10).contains(&rate)
                || small(value, "shrink")? != 1
                || value.get("set_id").is_some()
                || value.get("set").is_some()
            {
                return Err(bad("unsupported auxiliary pricing shape"));
            }
            RowId::AuxiliaryPricing { t, rate }
        }
        Role::Trace => {
            let set_id = uint(value, "set_id")?;
            let set = *sets
                .iter()
                .find(|s| u64::from(s.id()) == set_id)
                .ok_or_else(|| bad("unknown parameter set"))?;
            if text(value, "set")? != set.name() {
                return Err(bad("set name does not match set_id"));
            }
            let t = small(value, "t")?;
            RowId::Trace { t, set }
        }
        Role::Static => RowId::Static {
            b_s: small(value, "b_s")?,
        },
        Role::Snapshot => RowId::Snapshot {
            s: small(value, "s")?,
        },
    };
    Ok(RecordedRow {
        id,
        mu: small(value, "mu")?,
        role,
        levels: field(value, "levels")?
            .as_array()
            .ok_or_else(|| bad("levels is not a list"))?
            .iter()
            .map(parse_level)
            .collect::<Result<_, _>>()?,
        closing_g: smalls(value, "closing_g")?,
        bytes: pair(value, "bytes")?,
        seconds: pair(value, "seconds")?,
        model_picoseconds: field(value, "model_picoseconds")?
            .as_u64()
            .map(u128::from)
            .ok_or_else(|| bad("model_picoseconds is not an integer"))?,
        commit_sample_bytes: uint(value, "commit_sample_bytes")?,
    })
}

/// Reads a manifest's recorded rows.
pub fn parse_manifest(text_: &str, sets: &[ParameterSet]) -> Result<Manifest, ManifestError> {
    let value: Value = serde_json::from_str(text_).map_err(|e| bad(e.to_string()))?;
    if text(&value, "schema")? != SCHEMA {
        return Err(bad("unknown schema"));
    }
    for (key, expected) in HEADER {
        if small(&value, key)? != expected {
            return Err(bad(format!("{key} is not {expected}")));
        }
    }
    if text(&value, "grinding_policy")? != GRINDING_POLICY
        || small(&value, "max_grinding_bits")? != DEFAULT_MAX_BITS
    {
        return Err(bad("unknown grinding policy"));
    }
    if text(&value, "committed_selection")? != COMMITTED_SELECTION {
        return Err(bad("unknown committed selection policy"));
    }
    // Each row belongs to the one section `RowId::section` names.
    let section = |key: &str| -> Result<Vec<RecordedRow>, ManifestError> {
        field(&value, key)?
            .as_array()
            .ok_or_else(|| bad(format!("{key} is not a list")))?
            .iter()
            .map(|row| {
                let row = parse_row(row, sets)?;
                if row.id.section() == key {
                    Ok(row)
                } else {
                    Err(bad(format!("{key} holds a row of another section")))
                }
            })
            .collect()
    };
    Ok(Manifest {
        traces: section("traces")?,
        statics: section("statics")?,
        snapshots: section("snapshots")?,
        auxiliary: section("auxiliary")?,
        auxiliary_pricing: section("auxiliary_pricing")?,
    })
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn header_must_declare_f128_and_two_samples() {
        let manifest = |field_bits: u32| {
            format!(
                r#"{{"schema": "{SCHEMA}", "field_bits": {field_bits}, "symbol_bytes": 16, "ood_samples": 2, "commit_samples": 2, "grinding_policy": "{GRINDING_POLICY}", "max_grinding_bits": {DEFAULT_MAX_BITS}, "committed_selection": "{COMMITTED_SELECTION}", "traces": [], "statics": [], "snapshots": [], "auxiliary": [], "auxiliary_pricing": []}}"#
            )
        };
        assert!(parse_manifest(&manifest(128), &[]).is_ok());
        let err = parse_manifest(&manifest(64), &[]).err().unwrap();
        assert_eq!(err.to_string(), "manifest: field_bits is not 128");
        let stale = manifest(128).replace(COMMITTED_SELECTION, "legacy-selection");
        assert_eq!(
            parse_manifest(&stale, &[]).err().unwrap().to_string(),
            "manifest: unknown committed selection policy"
        );
    }

    #[test]
    fn exact_level_must_open_every_position() {
        let level = |all: bool, q: u32| {
            serde_json::from_str::<Value>(&format!(
                r#"{{"kind": "exact", "k": 0, "c": 2, "d": 3, "A0": null, "gq": 0, "Q": {q}, "all": {all}, "gf": []}}"#
            ))
            .unwrap()
        };
        assert!(parse_level(&level(true, 8)).is_ok());
        let err = parse_level(&level(false, 1)).err().unwrap();
        assert!(
            err.to_string().starts_with("manifest: exact level state"),
            "{err}"
        );
    }

    /// The grinding table prices sites of at most 25 bits. Both levels are manifest
    /// levels with one grinding field raised past it: the `b_s = 7` static level 0 with
    /// `gq = 26` (whose `Q = 32` is minimal at 26 bits) and the last Johnson level of the
    /// `r1-s1`, `t = 22` trace row with a 64-bit first fold.
    #[test]
    fn grinding_bits_above_the_table_are_rejected() {
        for level in [
            r#"{"kind": "static0", "k": 5, "c": 3, "d": 6, "A0": null, "gq": 26, "Q": 32, "all": false, "gf": [1, 1, 1, 1, 1]}"#,
            r#"{"kind": "johnson", "k": 4, "c": 9, "d": 17, "A0": 8551, "gq": 14, "Q": 29, "all": false, "gf": [64, 10, 10, 10], "mca": [[96, 11623, 8000], [96, 11623, 8000], [96, 11623, 8000], [128, 17434, 8000]]}"#,
        ] {
            let err = parse_level(&serde_json::from_str::<Value>(level).unwrap())
                .err()
                .unwrap();
            assert!(
                err.to_string()
                    .starts_with("manifest: grinding bits above 25"),
                "{err}"
            );
        }
    }

    /// A sampled level queries fewer than its `n = 2^d` positions; one that opens every
    /// position queries exactly `n`.
    #[test]
    fn query_count_must_fit_the_domain() {
        let level = |q: u64, all: bool| {
            serde_json::from_str::<Value>(&format!(
                r#"{{"kind": "static0", "k": 5, "c": 3, "d": 6, "A0": null, "gq": 0, "Q": {q}, "all": {all}, "gf": [1, 1, 1, 1, 1]}}"#
            ))
            .unwrap()
        };
        assert!(parse_level(&level(63, false)).is_ok());
        assert!(parse_level(&level(64, true)).is_ok());
        for (q, all) in [(0, false), (64, false), (1 << 40, false), (63, true)] {
            let err = parse_level(&level(q, all)).err().unwrap();
            assert!(
                err.to_string().starts_with("manifest: query count of"),
                "{err}"
            );
        }
    }
}
