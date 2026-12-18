//! Fixture producer for the BinaryJoltQed Lean tests.
//!
//! Writes JSON fixtures into `BinaryJoltQed/fixtures/` of the repository that holds this crate,
//! using only public APIs of its crates (with their `test-utils` features). `Cargo.toml` takes
//! every path dependency from the repository, and `runs` compiles the prover's test support from
//! it. From `BinaryJoltQed/scripts/fixtures/`:
//!
//! ```text
//! ./fixtures.sh [--check]
//! ```
//!
//! Without `--check` it writes the files. With `--check` it compares them with freshly generated
//! values and exits nonzero on any difference or missing file.
//!
//! Families 1 and 3 (duplex scripts, draws, grinding, schedules and a two-round compressed
//! sum-check) are generated here, the route weights (`route_weights.json`) in `routes`,
//! families 2, 4 and 5 (initialized states, whole runs and trace
//! digests) in `runs`, which compiles the prover's test support
//! (`crates/binary-jolt-prover/tests/support/mod.rs`) read-only, the derived values of the
//! base path (`derived_values.json`) in `derived`, on programs of that test support, and the
//! router folds of the runs at `log_T = 6` (`router_folds.json`) in `router_folds`.
//!
//! Each file records `provenance.values_sha256`: the SHA-256 digest of the canonical compact JSON
//! of its `family` and `fixtures` values (excluding the top-level prose `fixtures.source` note).
//! Freshness checks compare the committed `family` and `fixtures` values against freshly generated
//! values both value by value and by their `values_sha256` digest, rather than hashing git source
//! trees such as `crates/`, so unrelated Rust edits do not mark fixtures stale.
//! Fixture I/O (`publish`) accepts only real directories and regular files, stages a write under
//! names unique to the run, and stops and cleans up at the first
//! failure. `fixtures.sh` rejects any argument but `--check` before Cargo runs, builds with
//! `--locked` in check mode, refuses any symbolic link or special file under the inputs and from
//! the checkout down to the generator before Cargo reads them, and names its checkout, which the
//! binary must have been compiled from.

mod derived;
mod publish;
mod router_folds;
mod routes;
mod runs;
mod whir;
mod wide_ram;

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use binary_jolt_transcript::sumcheck::{append_scheduled_round, BinaryDegreeSchedule};
use binary_jolt_transcript::{inspect_prover_lane, LaneInspection, LaneKeccak};
use binary_jolt_verifier::grinding::phase_bits;
use binary_jolt_verifier::transcript::{
    BinaryJoltTranscript, PayloadBuffer, Session, SessionTranscript, Word,
};
use jolt_field::F128;
use jolt_sumcheck::{DegreeSchedule, SumcheckVerifier};
use jolt_transcript::{FieldTranscript, ProverTranscript, Transcript};
use serde_json::{json, Value};
use spongefish::{DuplexSpongeInit, DuplexSpongeInterface, VerificationError};

use publish::Staged;

const GENERATOR: &str = "BinaryJoltQed/scripts/fixtures";

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn state(inspection: &LaneInspection) -> Value {
    json!({
        "lanes": inspection.lanes.iter().map(|lane| format!("{lane:016x}")).collect::<Vec<_>>(),
        "absorb_pos": inspection.absorb_pos,
        "squeeze_pos": inspection.squeeze_pos,
    })
}

/// The repository root, which holds this crate at `GENERATOR`.
const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../..");

fn element(value: F128) -> String {
    format!("{:032x}", value.to_raw())
}

/// The bytes `(3 i + salt) mod 256` for `i < len`.
fn pattern(len: usize, salt: usize) -> Vec<u8> {
    (0..len).map(|i| ((3 * i + salt) % 256) as u8).collect()
}

/// Family 1: duplex scripts on `LaneKeccak` whose lengths cross the 128-byte rate. Cost: a few
/// absorbs and squeezes of at most 384 bytes each, O(1) permutations.
fn duplex_scripts() -> Value {
    const LENGTHS: [usize; 7] = [0, 8, 120, 128, 136, 256, 384];
    let session: [u8; 32] = std::array::from_fn(|i| (5 * i + 1) as u8);
    let mut scripts = Vec::new();
    for absorb_first in [true, false] {
        let mut duplex = LaneKeccak::init(&session);
        let initial = state(&duplex.inspect());
        let mut steps = Vec::new();
        for (index, &len) in LENGTHS.iter().enumerate() {
            let order = if absorb_first {
                [true, false]
            } else {
                [false, true]
            };
            for absorb in order {
                if absorb {
                    let bytes = pattern(len, index);
                    let _ = duplex.absorb(&bytes);
                    steps.push(json!({
                        "op": "absorb",
                        "bytes": hex(&bytes),
                        "state": state(&duplex.inspect()),
                    }));
                } else {
                    let mut out = vec![0; len];
                    let _ = duplex.squeeze(&mut out);
                    steps.push(json!({
                        "op": "squeeze",
                        "length": len,
                        "output": hex(&out),
                        "state": state(&duplex.inspect()),
                    }));
                }
            }
        }
        scripts.push(json!({
            "name": if absorb_first { "absorb_first" } else { "squeeze_first" },
            "initial": initial,
            "steps": steps,
        }));
    }
    // An empty absorb between two nonempty squeezes leaves the squeeze cursor where it was
    // (`crates/binary-jolt-transcript/src/lane.rs::LaneKeccak::absorb`).
    let mut duplex = LaneKeccak::init(&session);
    let initial = state(&duplex.inspect());
    let mut steps = Vec::new();
    for (op, len) in [
        ("squeeze", 40),
        ("absorb", 0),
        ("squeeze", 40),
        ("absorb", 0),
        ("squeeze", 100),
    ] {
        if op == "absorb" {
            let _ = duplex.absorb(&[]);
            steps.push(json!({ "op": "absorb", "bytes": "", "state": state(&duplex.inspect()) }));
        } else {
            let mut out = vec![0; len];
            let _ = duplex.squeeze(&mut out);
            steps.push(json!({
                "op": "squeeze",
                "length": len,
                "output": hex(&out),
                "state": state(&duplex.inspect()),
            }));
        }
    }
    scripts.push(json!({ "name": "squeeze_resume", "initial": initial, "steps": steps }));
    json!({
        "source": "LaneKeccak (crates/binary-jolt-transcript/src/lane.rs), DuplexSpongeInit::init \
                   then alternating absorb and squeeze; states from LaneKeccak::inspect",
        "session": hex(&session),
        "scripts": scripts,
    })
}

/// The snapshot commit session whose instance is the word `seed`.
fn fixed_session(seed: u64) -> Session {
    let mut instance = PayloadBuffer::new();
    instance.push(&Word::new(seed, u64::MAX).expect("every word is in range"));
    Session::snapshot_commit(instance)
}

fn fixed_transcript(seed: u64) -> BinaryJoltTranscript {
    BinaryJoltTranscript::from_session(&fixed_session(seed))
}

fn outcome(result: Result<(), VerificationError>) -> &'static str {
    if result.is_ok() {
        "accept"
    } else {
        "reject"
    }
}

const SEEDS: [u64; 2] = [0, 0x0123_4567_89ab_cdef];

const FIXED_STATES: &str = "BinaryJoltTranscript::from_session of Session::snapshot_commit with \
                            instance Word(seed)";

/// Family 3, draws: challenge vectors from fixed states. Cost: dominated by the accepted cap draw,
/// one squeeze of 2^24 bytes (2^17 permutations of the 128-byte rate) and the decoding and
/// encoding of its 2^20 elements; the refused draw stops before the sponge, and the other draws
/// squeeze at most 256 bytes each.
fn draws() -> Value {
    let mut draws = Vec::new();
    for seed in SEEDS {
        for len in [0usize, 1, 2, 7, 16] {
            let mut transcript = fixed_transcript(seed);
            let before = state(&inspect_prover_lane(&transcript));
            let values = transcript
                .challenge_vector(len)
                .expect("lengths below the cap draw");
            draws.push(json!({
                "seed": seed,
                "length": len,
                "before": before,
                "values": values.into_iter().map(element).collect::<Vec<_>>(),
                "after": state(&inspect_prover_lane(&transcript)),
            }));
        }
    }
    // `challenge_powers(0)` returns nothing but still draws one element.
    let mut powers = Vec::new();
    for seed in SEEDS {
        let mut transcript = fixed_transcript(seed);
        let before = state(&inspect_prover_lane(&transcript));
        let values: Vec<F128> = transcript.challenge_powers(0).expect("powers draw");
        assert!(values.is_empty());
        powers.push(json!({
            "seed": seed,
            "length": 0,
            "before": before,
            "after": state(&inspect_prover_lane(&transcript)),
        }));
    }
    // `crates/jolt-transcript/src/challenge.rs::message_bytes` applies the 2^24-byte cap.
    // It accepts 2^20 elements of 16 bytes and rejects 2^20 + 1 before any sponge operation.
    // We record the unchanged state after the rejected draw. Lean's interpreter skips the
    // accepted draw, which squeezes 2^24 bytes.
    let mut cap = Vec::new();
    for len in [1usize << 20, (1 << 20) + 1] {
        let mut transcript = fixed_transcript(0);
        let before = state(&inspect_prover_lane(&transcript));
        let result: Result<Vec<F128>, _> = transcript.challenge_vector(len);
        let after = state(&inspect_prover_lane(&transcript));
        assert_eq!(
            result.is_ok(),
            len == 1 << 20,
            "the cap falls between 2^20 and 2^20 + 1"
        );
        assert_eq!(
            after == before,
            result.is_err(),
            "only the accepted draw moves the state"
        );
        let mut record = json!({
            "seed": 0,
            "length": len,
            "result": if result.is_ok() { "accept" } else { "reject" },
            "before": before,
        });
        if result.is_err() {
            record["after"] = after;
        }
        cap.push(record);
    }
    json!({
        "source": format!("{FIXED_STATES}. {}", concat!(
            "crates/jolt-transcript/src/transcript.rs::FieldTranscript::challenge_vector ",
            "and crates/jolt-transcript/src/transcript.rs::FieldTranscript::challenge_powers. ",
            "crates/jolt-transcript/src/challenge.rs::message_bytes checks the length ",
            "against crates/jolt-transcript/src/challenge.rs::MAX_CHALLENGE_BYTES",
        )),
        "draws": draws,
        "powers": powers,
        "cap": cap,
    })
}

/// Family 3, grinding: proof-of-work checks from fixed states. Cost: per seed and difficulty b
/// in {1, 4, 8}, Rust's search and the recheck of every smaller nonce, each at most 2^(b+7)
/// nonce checks of one absorb and one squeeze; then nine single checks.
fn grind() -> Value {
    let mut grinds = Vec::new();
    for seed in SEEDS {
        for bits in [1u32, 4, 8] {
            // Rust's own bounded search for the least passing nonce below 2^(bits+7).
            let accepted = fixed_transcript(seed)
                .public_grind(bits)
                .expect("the search finds a nonce")
                .expect("a positive difficulty sends a nonce");
            for nonce in 0..accepted {
                assert!(
                    fixed_transcript(seed)
                        .check_public_grind(bits, Some(nonce))
                        .is_err(),
                    "public_grind returns the least passing nonce"
                );
            }
            let mut transcript = fixed_transcript(seed);
            transcript
                .check_public_grind(bits, Some(accepted))
                .expect("the found nonce passes");
            grinds.push(json!({
                "seed": seed,
                "bits": bits,
                "nonce": accepted,
                "after": state(&inspect_prover_lane(&transcript)),
                "rejected_below": (0..accepted).collect::<Vec<_>>(),
            }));
        }
    }
    let mut cases = Vec::new();
    for (bits, nonce) in [
        (0u32, None),
        (0, Some(0u64)),
        (1, None),
        (1, Some(1u64 << 8)),
        (8, Some(1u64 << 15)),
        (57, Some((1u64 << 57) + 1)),
        (58, Some(0)),
        (58, None),
    ] {
        let result = fixed_transcript(0).check_public_grind(bits, nonce);
        cases.push(json!({ "seed": 0, "bits": bits, "nonce": nonce, "result": outcome(result) }));
    }
    // The last legal nonce at difficulty 57 reaches the hash check: the state after the check
    // differs from the state before it.
    let mut transcript = fixed_transcript(0);
    let before = state(&inspect_prover_lane(&transcript));
    let result = transcript.check_public_grind(57, Some(u64::MAX));
    let after = state(&inspect_prover_lane(&transcript));
    assert_ne!(
        before, after,
        "the nonce at u64::MAX is absorbed and checked"
    );
    let last = json!({
        "seed": 0,
        "bits": 57,
        "nonce": u64::MAX,
        "result": outcome(result),
        "before": before,
        "after": after,
    });
    json!({
        "source": format!("{FIXED_STATES}. {}", concat!(
            "crates/jolt-transcript/src/prover.rs::ProverState::public_grind finds ",
            "the least passing nonce using crates/jolt-transcript/src/pow/search.rs::search. ",
            "crates/jolt-transcript/src/transcript.rs::Transcript::check_submitted_public_grind ",
            "checks it",
        )),
        "grinds": grinds,
        "grind_cases": cases,
        "last_nonce_57": last,
    })
}

/// Family 3, schedules: the difficulty of each sumcheck round degree and of each challenge
/// vector length. Cost: O(1) per degree and per length, 77 lookups in all.
fn schedule() -> Value {
    let round_bits: Vec<_> = (1..=8)
        .map(|degree| {
            let bits = jolt_sumcheck::round_pow_bits::<F128, BinaryJoltTranscript>(degree)
                .expect("degrees up to 8 have a difficulty");
            json!({ "degree": degree, "bits": bits })
        })
        .collect();
    let lengths: Vec<usize> = (0..=64)
        .chain([1 << 24, (1 << 25) - 1, 1 << 25, (1 << 25) + 1])
        .collect();
    let vector_bits: Vec<_> = lengths
        .into_iter()
        .map(|length| match phase_bits(length as u64) {
            Ok(Some(bits)) => json!({ "length": length, "bits": bits.get() }),
            Ok(None) => json!({ "length": length, "bits": 0 }),
            Err(_) => json!({ "length": length, "bits": null }),
        })
        .collect();
    json!({
        "source": "jolt_sumcheck::round_pow_bits; phase_bits \
                   (crates/binary-jolt-verifier/src/grinding.rs)",
        "round_pow_bits": round_bits,
        "vector_bits": vector_bits,
    })
}

/// The compressed rounds `[c0, c2, …, cd]` of salt `salt`: round `i`, coefficient `j` is the
/// field element `1000 salt + 17 i + 5 j + 3`.
fn salted_rounds(salt: u128, rounds: usize, degree: usize) -> Vec<Vec<F128>> {
    (0..rounds)
        .map(|i| {
            (0..degree)
                .map(|j| F128::from_raw(1000 * salt + 17 * i as u128 + 5 * j as u128 + 3))
                .collect()
        })
        .collect()
}

/// Family 3, sum-check: two compressed rounds of degree 3 from a fixed state. The prover side
/// absorbs each round, grinds its nonce with `public_grind` and draws the challenge; the rounds
/// are those of the least salt whose two nonces differ. Rust's verifier then checks them and
/// gives the challenges and the final claim, and rejects the same rounds with the nonces swapped.
/// Cost: for each salt tried, two `public_grind` searches of at most 2^(b+7) nonce checks at the
/// round difficulty b; then two verifications of two rounds.
fn sumcheck() -> Value {
    const DEGREE: usize = 3;
    const ROUNDS: usize = 2;
    const SEED: u64 = SEEDS[1];
    let bits = jolt_sumcheck::round_pow_bits::<F128, BinaryJoltTranscript>(DEGREE)
        .expect("degree 3 has a difficulty");
    assert!(bits > 0, "degree 3 grinds");
    let claim = F128::from_raw(0x0123_4567_89ab_cdef_0011_2233_4455_6677);
    let (rounds, nonces, drawn) = (0u128..)
        .find_map(|salt| {
            let rounds = salted_rounds(salt, ROUNDS, DEGREE);
            let mut prover = fixed_transcript(SEED);
            let mut nonces = Vec::new();
            let mut drawn = Vec::new();
            for coeffs in &rounds {
                append_scheduled_round(&mut prover, coeffs);
                nonces.extend(prover.public_grind(bits).expect("the search finds a nonce"));
                drawn.push(
                    FieldTranscript::<F128>::challenge(&mut prover).expect("one element draws"),
                );
            }
            (nonces[0] != nonces[1]).then_some((rounds, nonces, drawn))
        })
        .expect("some salt gives distinct nonces");
    let schedule = DegreeSchedule::binary_uniform(ROUNDS, DEGREE);
    let coefficients: Vec<&[F128]> = rounds.iter().map(Vec::as_slice).collect();
    let mut transcript = fixed_transcript(SEED);
    let before = state(&inspect_prover_lane(&transcript));
    let result = SumcheckVerifier::verify_compressed_scheduled_borrowed(
        claim,
        &schedule,
        &coefficients,
        &nonces,
        &mut transcript,
    )
    .expect("the ground rounds verify");
    let challenges = result.point.as_slice().to_vec();
    assert_eq!(
        challenges, drawn,
        "the verifier draws the prover's challenges in round order"
    );
    let swapped: Vec<u64> = nonces.iter().rev().copied().collect();
    let rejected = SumcheckVerifier::verify_compressed_scheduled_borrowed(
        claim,
        &schedule,
        &coefficients,
        &swapped,
        &mut fixed_transcript(SEED),
    )
    .is_err();
    assert!(rejected, "the swapped nonces fail a proof of work");
    json!({
        "source": format!("{FIXED_STATES}; append_scheduled_round, ProverTranscript::public_grind \
                           and FieldTranscript::challenge on the prover side; \
                           SumcheckVerifier::verify_compressed_scheduled_borrowed \
                           (upstream/crates/jolt-sumcheck/src/verifier.rs) with a uniform degree and scheduled-width encoding"),
        "seed": SEED,
        "degree": DEGREE,
        "bits": bits,
        "claim": element(claim),
        "rounds": rounds
            .iter()
            .map(|coeffs| coeffs.iter().copied().map(element).collect::<Vec<_>>())
            .collect::<Vec<_>>(),
        "nonces": nonces,
        "before": before,
        "challenges": challenges.into_iter().map(element).collect::<Vec<_>>(),
        "final_claim": element(result.value),
        "after": state(&inspect_prover_lane(&transcript)),
        "swapped_nonces": "reject",
    })
}

/// The checkout `fixtures.sh` was invoked in (`BJQ_FIXTURES_CHECKOUT`), which must be the one
/// this binary was compiled from, so that a binary built elsewhere never writes or certifies
/// this checkout's fixtures. Cost: two path resolutions.
fn invocation_checkout() -> Result<PathBuf, String> {
    let compiled = Path::new(ROOT)
        .canonicalize()
        .map_err(|error| format!("{ROOT} does not resolve: {error}"))?;
    let invoked = std::env::var_os("BJQ_FIXTURES_CHECKOUT")
        .ok_or("run the generator through fixtures.sh, which names its checkout")?;
    let invoked = Path::new(&invoked)
        .canonicalize()
        .map_err(|error| format!("{} does not resolve: {error}", invoked.to_string_lossy()))?;
    if invoked != compiled {
        return Err(format!(
            "this binary was compiled from {}, not from the invoking checkout {}",
            compiled.display(),
            invoked.display()
        ));
    }
    Ok(compiled)
}

struct Fixture {
    name: String,
    compact: bool,
    family: String,
    body: Value,
    values_sha256: String,
}

impl Fixture {
    fn new(
        name: impl Into<String>,
        compact: bool,
        family: impl Into<String>,
        body: Value,
    ) -> Result<Self, String> {
        let family = family.into();
        let values_sha256 = publish::value_hash(&family, &body)?;
        Ok(Self {
            name: name.into(),
            compact,
            family,
            body,
            values_sha256,
        })
    }

    fn check_bytes(&self, path: &Path) -> Result<(), String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        if bytes != render(&self.document(), self.compact).as_bytes() {
            return Err(format!(
                "{} differs from the generated bytes",
                path.display()
            ));
        }
        Ok(())
    }

    fn document(&self) -> Value {
        json!({
            "generator": format!("bjq-fixtures {} ({GENERATOR}); regenerate, do not edit",
                                 env!("CARGO_PKG_VERSION")),
            "family": self.family,
            "provenance": {
                "values_sha256": self.values_sha256,
            },
            "fixtures": self.body,
        })
    }
}

/// Elements per line of an array of scalars.
const PER_LINE: usize = 8;

/// Pretty JSON whose arrays of scalars put `PER_LINE` elements on a line, so that long arrays
/// (bytecode rows, transcript events) stay readable without one line per element.
fn write_json(value: &Value, indent: usize, out: &mut String) {
    let pad = |n: usize| " ".repeat(2 * n);
    let scalar = |v: &Value| !matches!(v, Value::Array(_) | Value::Object(_));
    match value {
        Value::Array(items) if items.is_empty() => out.push_str("[]"),
        Value::Array(items) if items.iter().all(scalar) => {
            if items.len() <= PER_LINE {
                let parts: Vec<String> = items.iter().map(|v| v.to_string()).collect();
                out.push_str(&format!("[{}]", parts.join(", ")));
            } else {
                out.push_str("[\n");
                for (i, chunk) in items.chunks(PER_LINE).enumerate() {
                    if i > 0 {
                        out.push_str(",\n");
                    }
                    let parts: Vec<String> = chunk.iter().map(|v| v.to_string()).collect();
                    out.push_str(&format!("{}{}", pad(indent + 1), parts.join(", ")));
                }
                out.push_str(&format!("\n{}]", pad(indent)));
            }
        }
        Value::Array(items) => {
            out.push_str("[\n");
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(",\n");
                }
                out.push_str(&pad(indent + 1));
                write_json(item, indent + 1, out);
            }
            out.push_str(&format!("\n{}]", pad(indent)));
        }
        Value::Object(map) if map.is_empty() => out.push_str("{}"),
        Value::Object(map) => {
            out.push_str("{\n");
            for (i, (key, item)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(",\n");
                }
                out.push_str(&format!(
                    "{}{}: ",
                    pad(indent + 1),
                    Value::String(key.clone())
                ));
                write_json(item, indent + 1, out);
            }
            out.push_str(&format!("\n{}}}", pad(indent)));
        }
        _ => out.push_str(&value.to_string()),
    }
}

/// Every fixture file: its name, whether it uses `write_json`'s layout (families 1 and 3 keep
/// serde's), and its contents and value hash. Cost: generating every family, dominated by the
/// proofs of the run family (`runs::files`).
fn families() -> Result<Vec<Fixture>, String> {
    let mut files = vec![
        Fixture::new(
            "duplex_scripts.json",
            false,
            "duplex scripts",
            duplex_scripts(),
        )?,
        Fixture::new("draws.json", false, "challenge draws", draws())?,
        Fixture::new("grind.json", false, "proof-of-work checks", grind())?,
        Fixture::new("schedule.json", false, "difficulty schedules", schedule())?,
        Fixture::new("sumcheck.json", false, "compressed sum-check", sumcheck())?,
        Fixture::new("route_weights.json", true, "route weights", routes::body())?,
        Fixture::new(
            "derived_values.json",
            true,
            "derived values",
            derived::body(),
        )?,
        Fixture::new(
            "router_folds.json",
            true,
            "router folds",
            router_folds::body(),
        )?,
    ];
    files.extend(whir::files()?);
    for (name, family, body) in runs::files() {
        files.push(Fixture::new(name, true, family, body)?);
    }
    Ok(files)
}

/// The text of a fixture file. Cost: O(n) for n bytes of output.
fn render(value: &Value, compact: bool) -> String {
    let mut text = String::new();
    if compact {
        write_json(value, 0, &mut text);
    } else {
        text = serde_json::to_string_pretty(value).expect("serializes");
    }
    text.push('\n');
    text
}

/// Generates the fixtures from the checkout's crates and checks or writes them. Cost: `families`,
/// plus per-fixture path validation and either JSON parsing and value-hash comparison (`--check`)
/// or rendering, staging, and one rename per file.
fn run(check: bool) -> Result<(), String> {
    let checkout = invocation_checkout()?;
    let files = families()?;
    if check {
        whir::coverage(&files)?;
        let failures: Vec<String> = files
            .iter()
            .filter_map(|fixture| {
                publish::fixture_path(&checkout, &fixture.name, false)
                    .and_then(|path| {
                        publish::check(
                            &path,
                            &fixture.family,
                            &fixture.body,
                            &fixture.values_sha256,
                        )?;
                        if fixture.name.starts_with("whir/") {
                            fixture.check_bytes(&path)?;
                        }
                        Ok(())
                    })
                    .err()
            })
            .collect();
        return match failures.is_empty() {
            true => Ok(()),
            false => Err(failures.join("\nFAIL: ")),
        };
    }
    // Every path is checked before anything is staged, and nothing is renamed unless every file
    // stages cleanly; `Staged` removes its files on every early return.
    let paths = files
        .iter()
        .map(|fixture| publish::fixture_path(&checkout, &fixture.name, true))
        .collect::<Result<Vec<_>, String>>()?;
    let mut staged = Staged::new();
    for (fixture, path) in files.iter().zip(&paths) {
        staged.stage(path, &render(&fixture.document(), fixture.compact))?;
    }
    staged.publish()
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let check = match args.as_slice() {
        [] => false,
        [flag] if flag == "--check" => true,
        _ => {
            eprintln!("usage: bjq-fixtures [--check]");
            return ExitCode::from(2);
        }
    };
    match run(check) {
        Ok(()) => {
            if check {
                println!("PASS: fixtures match");
            }
            ExitCode::SUCCESS
        }
        Err(reason) => {
            eprintln!("FAIL: {reason}");
            ExitCode::FAILURE
        }
    }
}
