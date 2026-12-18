//! Reading, value-hashing, checking, and writing the fixture files under the checkout's
//! `BinaryJoltQed/fixtures/`.
//!
//! Every fixture path is a chain of real directories below the canonical checkout ending in a
//! regular file: a symbolic link anywhere below the checkout, or a FIFO, device or directory at
//! the fixture's name, is refused before it is opened. A write stages every file under a name
//! unique to the run, stops at the first failure, and removes its staging files when it returns
//! or panics; a run killed by a signal cannot clean up and leaves its staging files. The checks
//! and the later opens resolve the same names again, so a concurrent process that swaps a parent
//! directory between them is outside what they guard.

use std::collections::hash_map::RandomState;
use std::fmt::{Formatter, Result as FmtResult, Write as FmtWrite};
use std::fs::{self, OpenOptions};
use std::hash::{BuildHasher, Hasher};
use std::io::Write;
use std::path::{Component, Path, PathBuf};

use serde::de::{Deserialize, Deserializer, Error as DeError, MapAccess, SeqAccess, Visitor};
use serde_json::{json, Map, Number, Value};
use sha2::{Digest, Sha256};

/// The fixture directory in the repository.
const FIXTURE_DIR: &str = "BinaryJoltQed/fixtures";

/// Maximum positive (unsigned or `+`) JSON exponent accepted by Lean 4.36's
/// `Lean.Data.Json.Parser`; negative exponents are shifted right without this cap.
const LEAN_MAX_JSON_EXPONENT: u64 = 100_000;

/// Lowercase hexadecimal SHA-256 digest of `data`. Cost: O(n) for n bytes.
pub fn sha256_hex(data: &[u8]) -> String {
    let digest = Sha256::digest(data);
    let mut out = String::with_capacity(64);
    for byte in digest {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// Deserializes JSON into `Value` while rejecting duplicate object keys at every nesting depth,
/// matching Lean 4's `Lean.Data.Json.Parser`.
struct UniqueJsonValue(Value);

impl<'de> Deserialize<'de> for UniqueJsonValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct UniqueVisitor;

        impl<'de> Visitor<'de> for UniqueVisitor {
            type Value = Value;

            fn expecting(&self, formatter: &mut Formatter<'_>) -> FmtResult {
                formatter.write_str("any valid JSON value with unique object keys")
            }

            fn visit_bool<E: DeError>(self, value: bool) -> Result<Value, E> {
                Ok(Value::Bool(value))
            }

            fn visit_i64<E: DeError>(self, value: i64) -> Result<Value, E> {
                Ok(Value::Number(value.into()))
            }

            fn visit_u64<E: DeError>(self, value: u64) -> Result<Value, E> {
                Ok(Value::Number(value.into()))
            }

            fn visit_f64<E: DeError>(self, value: f64) -> Result<Value, E> {
                Number::from_f64(value)
                    .map(Value::Number)
                    .ok_or_else(|| DeError::custom("non-finite JSON number"))
            }

            fn visit_str<E: DeError>(self, value: &str) -> Result<Value, E> {
                Ok(Value::String(value.to_owned()))
            }

            fn visit_string<E: DeError>(self, value: String) -> Result<Value, E> {
                Ok(Value::String(value))
            }

            fn visit_none<E: DeError>(self) -> Result<Value, E> {
                Ok(Value::Null)
            }

            fn visit_unit<E: DeError>(self) -> Result<Value, E> {
                Ok(Value::Null)
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Value, A::Error> {
                let mut values = Vec::new();
                while let Some(elem) = seq.next_element::<UniqueJsonValue>()? {
                    values.push(elem.0);
                }
                Ok(Value::Array(values))
            }

            fn visit_map<A: MapAccess<'de>>(self, mut access: A) -> Result<Value, A::Error> {
                let mut map = Map::new();
                while let Some(key) = access.next_key::<String>()? {
                    if map.contains_key(&key) {
                        return Err(DeError::custom(format!("duplicate JSON key {key:?}")));
                    }
                    let value = access.next_value::<UniqueJsonValue>()?;
                    map.insert(key, value.0);
                }
                Ok(Value::Object(map))
            }
        }

        deserializer
            .deserialize_any(UniqueVisitor)
            .map(UniqueJsonValue)
    }
}

/// Rejects JSON number literals whose positive (unsigned or `+`) exponent exceeds
/// `LEAN_MAX_JSON_EXPONENT`.
///
/// `serde_json` parses zero-significand literals like `0e2147483648` as `0.0`, whereas
/// Lean 4.36's `Lean.Data.Json.Parser` rejects any positive exponent above `100_000` while
/// parsing the document. Negative exponents call `JsonNumber.shiftr` without that `100_000` cap.
fn validate_lean_json_numbers(path: &Path, text: &str) -> Result<(), String> {
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => {
                i += 1;
                while i < bytes.len() {
                    match bytes[i] {
                        b'\\' => i += 2,
                        b'"' => {
                            i += 1;
                            break;
                        }
                        _ => i += 1,
                    }
                }
            }
            b'-' | b'0'..=b'9' => {
                if bytes[i] == b'-' {
                    i += 1;
                }
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                if i < bytes.len() && bytes[i] == b'.' {
                    i += 1;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                if i < bytes.len() && matches!(bytes[i], b'e' | b'E') {
                    i += 1;
                    let mut negative_exp = false;
                    if i < bytes.len() && matches!(bytes[i], b'+' | b'-') {
                        negative_exp = bytes[i] == b'-';
                        i += 1;
                    }
                    let mut exp: u64 = 0;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        exp = exp
                            .saturating_mul(10)
                            .saturating_add(u64::from(bytes[i] - b'0'));
                        if !negative_exp && exp > LEAN_MAX_JSON_EXPONENT {
                            return Err(format!(
                                "{} contains a JSON number with positive exponent above \
                                 {LEAN_MAX_JSON_EXPONENT}, which Lean's Json.parse rejects",
                                path.display()
                            ));
                        }
                        i += 1;
                    }
                }
            }
            _ => i += 1,
        }
    }
    Ok(())
}

fn parse_unique_json(path: &Path, text: &str) -> Result<Value, String> {
    let value = serde_json::from_str::<UniqueJsonValue>(text)
        .map(|wrapped| wrapped.0)
        .map_err(|error| format!("{} is not valid JSON: {error}", path.display()))?;
    validate_lean_json_numbers(path, text)?;
    Ok(value)
}

/// Validates the fixture envelope fields outside `fixtures` values so unchecked metadata cannot
/// smuggle arbitrary JSON structures past `check`.
fn validate_envelope(path: &Path, object: &Map<String, Value>) -> Result<(), String> {
    for key in object.keys() {
        if !matches!(
            key.as_str(),
            "family" | "fixtures" | "generator" | "provenance"
        ) {
            return Err(format!(
                "{} has unexpected top-level key {key:?}; regenerate the fixtures",
                path.display()
            ));
        }
    }
    if let Some(generator) = object.get("generator") {
        if !generator.is_string() {
            return Err(format!(
                "{} has a non-string `generator` field; regenerate the fixtures",
                path.display()
            ));
        }
    }
    if let Some(provenance) = object.get("provenance") {
        let Some(prov_map) = provenance.as_object() else {
            return Err(format!(
                "{} has a non-object `provenance` field; regenerate the fixtures",
                path.display()
            ));
        };
        for (key, value) in prov_map {
            if !matches!(value, Value::String(_) | Value::Bool(_)) {
                return Err(format!(
                    "{} has non-string/bool provenance.{key}; regenerate the fixtures",
                    path.display()
                ));
            }
        }
    }
    Ok(())
}

/// Returns the fixture values with the top-level prose `source` note removed, so renaming a Rust
/// helper in the generator's description does not trigger false staleness when every value agrees.
fn strip_source_note(fixtures: &Value) -> Value {
    match fixtures {
        Value::Object(map) => {
            let mut stripped = map.clone();
            stripped.remove("source");
            Value::Object(stripped)
        }
        other => other.clone(),
    }
}

/// Deterministic SHA-256 digest of a fixture's `family` and `fixtures` values (excluding the
/// top-level prose `fixtures.source` note), serialized as compact canonical JSON
/// (`serde_json::Map` orders object keys with `BTreeMap`).
pub fn value_hash(family: &str, fixtures: &Value) -> Result<String, String> {
    let payload = json!({
        "family": family,
        "fixtures": strip_source_note(fixtures),
    });
    let bytes = serde_json::to_vec(&payload)
        .map_err(|error| format!("cannot serialize fixture values: {error}"))?;
    Ok(sha256_hex(&bytes))
}

/// Describes the first JSON path where `expected` and `actual` differ, if any.
fn first_diff(expected: &Value, actual: &Value, prefix: &str) -> Option<String> {
    if expected == actual {
        return None;
    }
    match (expected, actual) {
        (Value::Object(exp), Value::Object(act)) => {
            for (key, exp_val) in exp {
                let path = format!("{prefix}.{key}");
                match act.get(key) {
                    None => return Some(format!("{path}: missing in committed fixture")),
                    Some(act_val) if act_val != exp_val => {
                        return first_diff(exp_val, act_val, &path);
                    }
                    Some(_) => {}
                }
            }
            for key in act.keys() {
                if !exp.contains_key(key) {
                    return Some(format!(
                        "{prefix}.{key}: unexpected key in committed fixture"
                    ));
                }
            }
            None
        }
        (Value::Array(exp), Value::Array(act)) => {
            if exp.len() != act.len() {
                return Some(format!(
                    "{prefix}: expected array of length {}, found {}",
                    exp.len(),
                    act.len()
                ));
            }
            for (i, (exp_val, act_val)) in exp.iter().zip(act.iter()).enumerate() {
                if exp_val != act_val {
                    return first_diff(exp_val, act_val, &format!("{prefix}[{i}]"));
                }
            }
            None
        }
        _ => Some(format!("{prefix}: expected {expected}, found {actual}")),
    }
}

/// The path of fixture `name` under `checkout` (canonical). Every directory between them must be
/// a real directory, created when `create` is set and it is missing, and the fixture itself must
/// be a regular file or, when `create` is set, absent. Cost: O(d) metadata calls for a path of
/// depth d.
pub fn fixture_path(checkout: &Path, name: &str, create: bool) -> Result<PathBuf, String> {
    let relative = Path::new(FIXTURE_DIR).join(name);
    let parts: Vec<_> = relative.components().collect();
    let mut path = checkout.to_path_buf();
    for (i, part) in parts.iter().enumerate() {
        let Component::Normal(part) = part else {
            return Err(format!("{name} is not a plain relative path"));
        };
        path.push(part);
        let leaf = i + 1 == parts.len();
        match fs::symlink_metadata(&path) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(format!(
                    "{} is a symbolic link; fixtures must be regular files in the checkout",
                    path.display()
                ))
            }
            Ok(meta) if leaf && !meta.file_type().is_file() => {
                return Err(format!("{} is not a regular file", path.display()))
            }
            Ok(meta) if !leaf && !meta.is_dir() => {
                return Err(format!("{} is not a directory", path.display()))
            }
            Ok(_) => {}
            Err(_) if leaf && create => {}
            Err(_) if create => {
                fs::create_dir(&path).map_err(|error| format!("{}: {error}", path.display()))?
            }
            Err(error) => return Err(format!("{}: {error}", path.display())),
        }
    }
    Ok(path)
}

/// Fails unless the fixture at `path` parses as JSON without duplicate object keys (matching
/// Lean 4's `Lean.Data.Json.Parser`) and its `family` and `fixtures` values match
/// `expected_family`, `expected_fixtures`, and `expected_hash` value by value and hash by hash.
/// If the committed file records `provenance.values_sha256`, that digest must also match its
/// values; unrelated source-tree hashes in legacy `provenance` fields are ignored so edits outside
/// fixture values do not trigger false staleness.
pub fn check(
    path: &Path,
    expected_family: &str,
    expected_fixtures: &Value,
    expected_hash: &str,
) -> Result<(), String> {
    let text = fs::read_to_string(path)
        .map_err(|error| format!("{} is unreadable: {error}", path.display()))?;
    let current = parse_unique_json(path, &text)?;
    let Some(object) = current.as_object() else {
        return Err(format!("{} is not a JSON object", path.display()));
    };
    validate_envelope(path, object)?;
    let Some(current_family) = object.get("family").and_then(Value::as_str) else {
        return Err(format!(
            "{} is missing a string `family` field",
            path.display()
        ));
    };
    if current_family != expected_family {
        return Err(format!(
            "{} has family {current_family:?}, expected {expected_family:?}; regenerate the \
             fixtures",
            path.display()
        ));
    }
    let Some(current_fixtures) = object.get("fixtures") else {
        return Err(format!("{} is missing a `fixtures` field", path.display()));
    };
    if let Some(source) = current_fixtures
        .as_object()
        .and_then(|map| map.get("source"))
    {
        if !source.is_string() {
            return Err(format!(
                "{} has a non-string fixtures.source; regenerate the fixtures",
                path.display()
            ));
        }
    }
    let current_hash = value_hash(current_family, current_fixtures)?;
    if let Some(recorded) = object
        .get("provenance")
        .and_then(|prov| prov.get("values_sha256"))
    {
        match recorded.as_str() {
            Some(hash) if hash == current_hash => {}
            Some(hash) => {
                return Err(format!(
                    "{} records values_sha256 {hash}, but its fixture values hash to \
                     {current_hash}; regenerate the fixtures",
                    path.display()
                ));
            }
            None => {
                return Err(format!(
                    "{} has a non-string provenance.values_sha256; regenerate the fixtures",
                    path.display()
                ));
            }
        }
    }
    let current_values = strip_source_note(current_fixtures);
    let expected_values = strip_source_note(expected_fixtures);
    if current_hash != expected_hash || current_values != expected_values {
        let detail = first_diff(&expected_values, &current_values, "fixtures")
            .map(|diff| format!(" ({diff})"))
            .unwrap_or_default();
        return Err(format!(
            "{} differs from the generated fixture values: committed values_sha256 \
             {current_hash}, generated {expected_hash}{detail}; regenerate the fixtures",
            path.display()
        ));
    }
    Ok(())
}

/// Files staged beside their destinations under names unique to this run. Dropping it removes
/// every staging file not yet renamed into place, on return or unwinding, and reports any it
/// cannot remove: one unlink per such file.
pub struct Staged {
    files: Vec<(PathBuf, PathBuf)>,
    renamed: usize,
    salt: u64,
}

impl Staged {
    /// An empty staging area with a random salt for its names. Cost: O(1).
    pub fn new() -> Self {
        let mut hasher = RandomState::new().build_hasher();
        hasher.write_u32(std::process::id());
        Self {
            files: Vec::new(),
            renamed: 0,
            salt: hasher.finish(),
        }
    }

    /// Writes `text` and syncs it to a new staging file beside `path`. The name carries the
    /// process id, a random salt and a counter, and `create_new` never opens an existing file.
    /// Cost: O(n) for n bytes of text.
    pub fn stage(&mut self, path: &Path, text: &str) -> Result<(), String> {
        let name = path.file_name().expect("a file name").to_string_lossy();
        let staging = path.with_file_name(format!(
            ".{name}.{}.{:016x}.{}.tmp",
            std::process::id(),
            self.salt,
            self.files.len()
        ));
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&staging)
            .map_err(|error| format!("{}: {error}", staging.display()))?;
        self.files.push((staging.clone(), path.to_path_buf()));
        file.write_all(text.as_bytes())
            .and_then(|()| file.sync_all())
            .map_err(|error| format!("{}: {error}", staging.display()))
    }

    /// Renames every staged file into place, in order, stopping at the first failure. A failure
    /// at the first rename leaves the previous set; a later one leaves a set mixing this run's
    /// files with the previous run's, which the error names. `--check` compares every file's
    /// values and value hashes, so it fails on a mixed set unless the two runs' files agree.
    /// Cost: one rename per file.
    pub fn publish(mut self) -> Result<(), String> {
        while let Some((staging, path)) = self.files.get(self.renamed) {
            if let Err(error) = fs::rename(staging, path) {
                let outcome = match self.renamed {
                    0 => "no file was replaced, so the previous set is intact".to_owned(),
                    n => format!(
                        "{n} of {} files were replaced, so the set mixes this run's files with \
                         the previous ones, and fixtures.sh --check fails on it unless they agree",
                        self.files.len()
                    ),
                };
                return Err(format!("{}: {error}; {outcome}", path.display()));
            }
            self.renamed += 1;
        }
        Ok(())
    }
}

impl Drop for Staged {
    fn drop(&mut self) {
        for (staging, _) in &self.files[self.renamed..] {
            if let Err(error) = fs::remove_file(staging) {
                eprintln!("FAIL: cannot remove {}: {error}", staging.display());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_fixture(tag: &str, contents: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "bjq-fixtures-publish-{}-{tag}.json",
            std::process::id()
        ));
        fs::write(&path, contents).unwrap();
        path
    }

    // keep: (c) value_hash matches an independently computed SHA-256 over canonical compact JSON
    #[test]
    fn value_hash_matches_canonical_json_vector() {
        let body = json!({
            "source": "ignored top-level note",
            "z": [2, 1],
            "nested": { "b": 1, "source": "kept", "a": 2 }
        });
        assert_eq!(
            value_hash("demo", &body).unwrap(),
            "5fb758658e9642a18bfe0f73eae462abba341da6a8fc116605d9541d096ee6b5"
        );
    }

    // keep: (e) check rejects duplicate JSON keys recursively to match Lean's Json.parse
    #[test]
    fn check_rejects_duplicate_json_keys() {
        let expected = json!({ "round_pow_bits": [{ "degree": 1, "bits": 0 }] });
        let expected_hash = value_hash("demo", &expected).unwrap();

        let duplicate_in_fixtures = r#"{
            "family": "demo",
            "fixtures": {
                "round_pow_bits": [],
                "round_pow_bits": [{ "degree": 1, "bits": 0 }]
            }
        }"#;
        let path = temp_fixture("dup-fixtures", duplicate_in_fixtures);
        let err = check(&path, "demo", &expected, &expected_hash).unwrap_err();
        let _ = fs::remove_file(&path);
        assert!(
            err.contains("duplicate JSON key \"round_pow_bits\""),
            "{err}"
        );

        let duplicate_in_array_obj = r#"{
            "family": "demo",
            "fixtures": {
                "round_pow_bits": [{ "degree": 2, "degree": 1, "bits": 0 }]
            }
        }"#;
        let path = temp_fixture("dup-nested", duplicate_in_array_obj);
        let err = check(&path, "demo", &expected, &expected_hash).unwrap_err();
        let _ = fs::remove_file(&path);
        assert!(err.contains("duplicate JSON key \"degree\""), "{err}");
    }

    // keep: (a) check ignores unrelated legacy crates provenance when fixture values match
    #[test]
    fn check_accepts_matching_values_with_legacy_or_hashed_provenance() {
        let body = json!({ "b": [1, 2], "a": "ok" });
        let hash = value_hash("demo", &body).unwrap();

        let legacy = json!({
            "family": "demo",
            "fixtures": { "source": "old helper name", "a": "ok", "b": [1, 2] },
            "provenance": { "crates": "0000000000000000000000000000000000000000" }
        });
        let legacy_path = temp_fixture("legacy", &legacy.to_string());
        let res = check(&legacy_path, "demo", &body, &hash);
        let _ = fs::remove_file(&legacy_path);
        assert!(res.is_ok(), "unexpected error: {res:?}");

        let hashed = json!({
            "family": "demo",
            "fixtures": body,
            "provenance": { "values_sha256": hash }
        });
        let hashed_path = temp_fixture("hashed", &hashed.to_string());
        let res = check(&hashed_path, "demo", &body, &hash);
        let _ = fs::remove_file(&hashed_path);
        assert!(res.is_ok(), "unexpected error: {res:?}");
    }

    // keep: (e) check rejects drifted values and mismatched recorded value hashes
    #[test]
    fn check_rejects_drifted_values_and_tampered_hash() {
        let expected = json!({ "round_pow_bits": [{ "degree": 1, "bits": 0 }] });
        let expected_hash = value_hash("demo", &expected).unwrap();

        let drifted = json!({
            "family": "demo",
            "fixtures": { "round_pow_bits": [{ "degree": 1, "bits": 9 }] },
            "provenance": { "crates": "1111111111111111111111111111111111111111" }
        });
        let drifted_path = temp_fixture("drifted", &drifted.to_string());
        let err = check(&drifted_path, "demo", &expected, &expected_hash).unwrap_err();
        let _ = fs::remove_file(&drifted_path);
        assert!(err.contains("fixtures.round_pow_bits[0].bits"), "{err}");

        let tampered_hash = json!({
            "family": "demo",
            "fixtures": expected,
            "provenance": { "values_sha256": "deadbeef" }
        });
        let tampered_path = temp_fixture("tampered", &tampered_hash.to_string());
        let err = check(&tampered_path, "demo", &expected, &expected_hash).unwrap_err();
        let _ = fs::remove_file(&tampered_path);
        assert!(err.contains("records values_sha256 deadbeef"), "{err}");
    }

    // keep: (e) check rejects Lean-incompatible exponents and non-string fixtures.source while keeping string provenance
    #[test]
    fn check_rejects_lean_incompatible_exponents_and_non_string_source() {
        let expected = json!({ "round_pow_bits": [{ "degree": 1, "bits": 0 }] });
        let expected_hash = value_hash("demo", &expected).unwrap();

        let huge_exp_source = r#"{
            "family": "demo",
            "fixtures": {
                "source": 0e2147483648,
                "round_pow_bits": [{ "degree": 1, "bits": 0 }]
            }
        }"#;
        let path = temp_fixture("huge-exp-source", huge_exp_source);
        let err = check(&path, "demo", &expected, &expected_hash).unwrap_err();
        let _ = fs::remove_file(&path);
        assert!(err.contains("positive exponent above 100000"), "{err}");

        let non_string_source = r#"{
            "family": "demo",
            "fixtures": {
                "source": 42,
                "round_pow_bits": [{ "degree": 1, "bits": 0 }]
            }
        }"#;
        let path = temp_fixture("non-string-source", non_string_source);
        let err = check(&path, "demo", &expected, &expected_hash).unwrap_err();
        let _ = fs::remove_file(&path);
        assert!(err.contains("non-string fixtures.source"), "{err}");

        let expected_float = json!({ "value": 0.0 });
        let expected_float_hash = value_hash("demo", &expected_float).unwrap();
        let huge_exp_value = r#"{
            "family": "demo",
            "fixtures": { "value": 0e+2147483648 }
        }"#;
        let path = temp_fixture("huge-exp-value", huge_exp_value);
        let err = check(&path, "demo", &expected_float, &expected_float_hash).unwrap_err();
        let _ = fs::remove_file(&path);
        assert!(err.contains("positive exponent above 100000"), "{err}");

        let huge_neg_exp_value = r#"{
            "family": "demo",
            "fixtures": { "value": 1e-100001 }
        }"#;
        let path = temp_fixture("huge-neg-exp-value", huge_neg_exp_value);
        let res = check(&path, "demo", &expected_float, &expected_float_hash);
        let _ = fs::remove_file(&path);
        assert!(res.is_ok(), "unexpected error: {res:?}");

        let string_with_exp_text = r#"{
            "family": "demo",
            "fixtures": {
                "source": "legacy note \"0e2147483648\" \\",
                "round_pow_bits": [{ "degree": 1, "bits": 0 }]
            },
            "provenance": { "crates": "0000000000000000000000000000000000000000", "generator clean": true }
        }"#;
        let path = temp_fixture("string-exp-text", string_with_exp_text);
        let res = check(&path, "demo", &expected, &expected_hash);
        let _ = fs::remove_file(&path);
        assert!(res.is_ok(), "unexpected error: {res:?}");
    }
}
