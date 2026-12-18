//! Renders `Tests/Protocol/Succinct.lean`: Rust's succinct polynomials of
//! `binary-jolt-verifier/src/points.rs` (`eq`, `lt`, `next`, `lift`, `chunk`) and
//! `binary_jolt_arith::mirror_target` at seeded points, which `Protocol/Tables/Succinct.lean`
//! (`eq`, `lt`, `next`, `lift`, `chunkEval`, `mirrorTarget`) on `ConcreteBF128Ghash` must
//! reproduce. Both sides take low-variable-first points, so no point is reversed.

use std::error::Error;
use std::fmt::Write as _;

use binary_jolt_arith::{mirror_target, Chunk};
use binary_jolt_verifier::points::{self, PointsError};
use jolt_field::{One, Zero, F128};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::expr_tests::{literal, sample};
use super::layouts::HEADER;

/// The generated Lean file, relative to `BinaryJoltQed/`.
pub const PROTOCOL_SUCCINCT_TESTS_PATH: &str = "BinaryJoltQed/Tests/Protocol/Succinct.lean";

/// The ChaCha seed of the sampled points.
const PROTOCOL_SUCCINCT_SEED: u64 = 0x7375_6363_696e_6374;

/// Point dimensions for `eq`, `lt` and `next`: the empty point, small ones, and one larger one.
const DIMENSIONS: [usize; 5] = [0, 1, 3, 8, 22];
/// Points of a word lift.
const LIFT_SAMPLES: usize = 6;
/// Digit widths of the chunk tests, from one bit up to four, which includes the width of the
/// position chunks.
const CHUNK_BITS: [u8; 4] = [1, 2, 3, 4];
/// Point dimensions of the mirror target tests.
const MIRROR_DIMENSIONS: [usize; 4] = [1, 3, 4, 6];

/// How the coordinates of a point are drawn.
#[derive(Clone, Copy)]
enum Draw {
    /// Every coordinate is a seeded field element.
    Random,
    /// Each coordinate is zero, one or a seeded field element, so that the Boolean branches of
    /// `points::lt` are reached.
    Mixed,
}

/// One seeded coordinate.
fn coordinate(rng: &mut ChaCha8Rng, draw: Draw) -> F128 {
    match draw {
        Draw::Random => sample(rng),
        Draw::Mixed => match rng.next_u32() % 3 {
            0 => F128::zero(),
            1 => F128::one(),
            _ => sample(rng),
        },
    }
}

/// A seeded point of `n` coordinates, low coordinate first.
fn point(rng: &mut ChaCha8Rng, n: usize, draw: Draw) -> Vec<F128> {
    (0..n).map(|_| coordinate(rng, draw)).collect()
}

/// A Lean list of field literals.
fn list(values: &[F128]) -> String {
    let items: Vec<String> = values.iter().map(|v| literal(*v)).collect();
    format!("[{}]", items.join(", "))
}

/// The Lean term of a point of `values.len()` coordinates.
fn lean_point(values: &[F128]) -> String {
    format!("(point {} {})", values.len(), list(values))
}

/// One guard: the Lean term `lhs` evaluates to `value`.
fn guard(out: &mut String, lhs: &str, value: F128) -> Result<(), Box<dyn Error>> {
    writeln!(out, "#guard ({lhs}).toBitVec ==\n  {}\n", literal(value))?;
    Ok(())
}

/// The `eq`, `lt` and `next` guards.
fn render_binary(out: &mut String, rng: &mut ChaCha8Rng) -> Result<(), Box<dyn Error>> {
    type Weight = fn(&[F128], &[F128]) -> Result<F128, PointsError>;
    let weights: [(&str, &str, Weight); 3] = [
        (
            "eq",
            "crates/binary-jolt-verifier/src/points.rs::eq",
            points::eq,
        ),
        (
            "lt",
            "crates/binary-jolt-verifier/src/points.rs::lt",
            points::lt,
        ),
        (
            "next",
            "crates/binary-jolt-verifier/src/points.rs::next",
            points::next,
        ),
    ];
    for (name, site, weight) in weights {
        writeln!(
            out,
            "/-! ### `{name}`\n\nRust: `points::{name}` (`{site}`). -/\n"
        )?;
        for n in DIMENSIONS {
            for draw in [Draw::Random, Draw::Mixed] {
                let x = point(rng, n, draw);
                let y = point(rng, n, draw);
                let lhs = format!("Protocol.{name} {}\n    {}", lean_point(&x), lean_point(&y));
                guard(out, &lhs, weight(&x, &y)?)?;
            }
        }
    }
    Ok(())
}

/// The `lift` guards.
fn render_lift(out: &mut String, rng: &mut ChaCha8Rng) -> Result<(), Box<dyn Error>> {
    out.push_str(
        "/-! ### `lift`\n\nRust: `points::lift` \
         (`crates/binary-jolt-verifier/src/points.rs::lift`). -/\n\n",
    );
    for index in 0..LIFT_SAMPLES {
        let draw = if index % 2 == 0 {
            Draw::Random
        } else {
            Draw::Mixed
        };
        let word = rng.next_u64();
        let p = point(rng, 6, draw);
        let lhs = format!("Protocol.lift 0x{word:016x}#64 {}", lean_point(&p));
        guard(out, &lhs, points::lift(word, &p)?)?;
    }
    Ok(())
}

/// The `chunkEval` guards: seeded stored entries, and one-hot entries as on an honest row.
fn render_chunk(out: &mut String, rng: &mut ChaCha8Rng) -> Result<(), Box<dyn Error>> {
    out.push_str(
        r"/-! ### `chunkEval`

Rust: `points::chunk` (`crates/binary-jolt-verifier/src/points.rs::chunk`) on a chunk starting at
column 0. `ChunkWeights::evaluate` reads the stored entry of digit `v` from column
`start + v - 1` (`points.rs::ChunkWeights::evaluate`), which is column `v - 1`
here. -/

",
    );
    for bits in CHUNK_BITS {
        let descriptor = Chunk::new(0, bits)?;
        let k = usize::from(bits);
        let u = point(rng, k, Draw::Random);
        let random = point(rng, descriptor.indicators(), Draw::Random);
        let hot = rng.next_u32() as usize % (descriptor.indicators() + 1);
        let one_hot = (1..=descriptor.indicators())
            .map(|digit| {
                if digit == hot {
                    F128::one()
                } else {
                    F128::zero()
                }
            })
            .collect::<Vec<F128>>();
        for columns in [random, one_hot] {
            let lhs = format!(
                "Protocol.chunkEval (entries {k} {})\n    {}",
                list(&columns),
                lean_point(&u)
            );
            guard(out, &lhs, points::chunk(descriptor, &u, &columns)?)?;
        }
    }
    Ok(())
}

/// The `mirrorTarget` guards.
fn render_mirror(out: &mut String, rng: &mut ChaCha8Rng) -> Result<(), Box<dyn Error>> {
    out.push_str(
        "/-! ### `mirrorTarget`\n\nRust: `binary_jolt_arith::mirror_target`\n\
         (`crates/binary-jolt-arith/src/mirror.rs::mirror_target`). -/\n\n",
    );
    for k in MIRROR_DIMENSIONS {
        let u = point(rng, k, Draw::Random);
        let lhs = format!("Protocol.mirrorTarget {}", lean_point(&u));
        guard(out, &lhs, mirror_target(&u))?;
    }
    Ok(())
}

const PREAMBLE: &str = r"/-! # Succinct polynomials against Rust

48 `#guard` tests of Rust's evaluations of the succinct polynomials at seeded points, from
`crates/binary-jolt-verifier/src/points.rs` and `binary_jolt_arith::mirror_target`. Each guard
checks that the computable definition of `Protocol/Tables/Succinct.lean` on CompPoly's
`ConcreteBF128Ghash` gives the same field element. Points are low coordinate first on both
sides. Some points mix Boolean and random coordinates, so the Boolean branches of `points::lt`
are reached. -/

namespace BinaryJoltQed.Tests.Protocol.Succinct

open BinaryJoltQed BF128Ghash

/-- The field Rust evaluates in. -/
abbrev F := ConcreteBF128Ghash

/-- The point of `n` coordinates whose coordinate `i` is `xs[i]`, low coordinate first. -/
def point (n : Nat) (xs : List (BitVec 128)) : Fin n → F :=
  fun i => ofBitVec (xs.getD i.val 0)

/-- The stored entries of a chunk with `k` index bits: entry `j` (digit `j + 1`) is `xs[j]`. -/
def entries (k : Nat) (xs : List (BitVec 128)) : Fin (2 ^ k - 1) → F :=
  fun j => ofBitVec (xs.getD j.val 0)

";

/// Renders `Tests/Protocol/Succinct.lean`.
///
/// # Errors
///
/// Fails when a Rust evaluation rejects its point, which the dimensions above rule out.
pub fn render_protocol_succinct_tests() -> Result<String, Box<dyn Error>> {
    let mut rng = ChaCha8Rng::seed_from_u64(PROTOCOL_SUCCINCT_SEED);
    let mut out = String::from(HEADER);
    out.push_str(
        "\nimport BinaryJoltQed.Protocol.Tables.Succinct\nimport CompPoly.Fields.Binary.BF128Ghash.Impl\n\n",
    );
    out.push_str(PREAMBLE);
    render_binary(&mut out, &mut rng)?;
    render_lift(&mut out, &mut rng)?;
    render_chunk(&mut out, &mut rng)?;
    render_mirror(&mut out, &mut rng)?;
    out.push_str("end BinaryJoltQed.Tests.Protocol.Succinct\n");
    Ok(out)
}
