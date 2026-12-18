//! Renders `Tests/Protocol/Routes.lean`: the entry counts and fingerprints of Rust's lane route
//! tensors (`RouteTensors::lane`,
//! `crates/binary-jolt-verifier/src/public/routes.rs::RouteTensors::lane`) at
//! every sample layout and at layouts with a width-2 RAM chunk, against `canonical` of
//! `Protocol/Routes.lean`, and Rust's router column weights (`LaneWeights::column`,
//! `crates/binary-jolt-verifier/src/public/routes/lane.rs::column`) against
//! `EvalContext.laneWeight` at a seeded point.

use std::error::Error;
use std::fmt::Write as _;

use binary_jolt_arith::{theta_power, Configuration, Layout};
use binary_jolt_verifier::ids::Router;
use binary_jolt_verifier::public::routes::lane::LaneWeights;
use binary_jolt_verifier::public::routes::{RouteEntry, RouteTensors};
use jolt_field::F128;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use super::expr_tests::{literal, sample as draw};
use super::layouts::{samples, HEADER};

/// The generated Lean file, relative to `BinaryJoltQed/`.
pub const PROTOCOL_ROUTES_TESTS_PATH: &str = "BinaryJoltQed/Tests/Protocol/Routes.lean";

/// The routers in `Router` order, which is `LaneRouter` order.
pub(super) const ROUTERS: [Router; 5] = [
    Router::Variant,
    Router::Shift,
    Router::Memory,
    Router::Compare,
    Router::Branch,
];

/// A layout beyond the samples, by its exponents and chunk widths.
pub(super) struct ExtraLayout {
    /// The Lean name of its chunk widths.
    pub(super) name: &'static str,
    /// The bytecode exponent.
    pub(super) b: usize,
    /// The RAM exponent.
    pub(super) a: usize,
    pub(super) bytecode: &'static [u8],
    pub(super) ram: &'static [u8],
}

/// The layouts beyond the samples: none of the samples has a RAM chunk of width 2.
pub(super) const EXTRA_LAYOUTS: [ExtraLayout; 2] = [
    ExtraLayout {
        name: "ramPairLayout",
        b: 3,
        a: 6,
        bytecode: &[3],
        ram: &[4, 2],
    },
    ExtraLayout {
        name: "ramPairFirstLayout",
        b: 4,
        a: 5,
        bytecode: &[4],
        ram: &[2, 3],
    },
];

/// The lowest RAM address of the extra layouts. One address per layout suffices: RV64I reads
/// no lowest-address bit, since `CAPADDR`, the only reader, is not an RV64I variant.
pub(super) const EXTRA_LOWEST: u64 = 0x5555_5550;

/// The seed of the weight point.
const WEIGHT_SEED: u64 = 0x726f_7574_6573;

/// The witness columns.
const COLUMNS: usize = 448;

/// `mix` of `Protocol/Routes.lean`: the SplitMix64 finalizer.
const fn mix(x: u64) -> u64 {
    let x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// `Entry.code` of `Protocol/Routes.lean`. An entry with column at least 448, source at least
/// $2^{10}$ or selector at least $2^9$ is an error; below these bounds the code is injective. The
/// bounds are wider than the per-router ranges of `Tables.RouteTensor`: Memory source 128, which
/// Zicclsm uses, passes, though RV64I's Memory source has 7 bits. Cost: three comparisons, two
/// multiplications, two additions and one conversion; a rejected entry also formats one message.
fn code(entry: &RouteEntry) -> Result<u64, Box<dyn Error>> {
    if entry.column >= 448 || entry.source >= 1 << 10 || entry.selector >= 1 << 9 {
        return Err(format!("route entry {entry:?} is outside the Lean index ranges").into());
    }
    Ok(u64::try_from(
        (entry.column * 1024 + entry.source) * 512 + entry.selector,
    )?)
}

/// `fingerprint` of `Protocol/Routes.lean` on Rust's canonical entries. Cost: one `code` and two
/// `mix` calls per entry, linear in the entries.
pub(super) fn fingerprint(entries: &[RouteEntry]) -> Result<(u64, u64), Box<dyn Error>> {
    let mut sums = (0, 0);
    for entry in entries {
        let code = code(entry)?;
        sums.0 ^= mix(code);
        sums.1 ^= mix(code ^ 0x9e37_79b9_7f4a_7c15);
    }
    Ok(sums)
}

const PREAMBLE: &str = r"/-! # Lane route tensors against Rust

12 `#guard` tests. At each sample of `Tests/Protocol/Samples.lean`, and at two layouts with a
RAM chunk of width 2, each router's `Routes.canonical` entries in `Protocol/Routes.lean` lie in
the index ranges and have the count and the fingerprint of the entries of Rust's
`RouteTensors::lane` (`crates/binary-jolt-verifier/src/public/routes.rs::RouteTensors::lane`).
`Routes.laneRoute` reads `canonical`, and both lists are sorted and free of repeats. Then the
router column weights `EvalContext.laneWeight` agree with Rust's `LaneWeights::column`
(`crates/binary-jolt-verifier/src/public/routes/lane.rs::column`) at a seeded row point and lane
coefficients, through the sum $\sum_c\gamma^c w(c)$ over the 448 witness columns
(`LaneWitness::COLUMNS`, `crates/binary-jolt-arith/src/words/lane.rs::COLUMNS`) at a seeded
$\gamma$. Rust pads the columns to 512 (`COLUMN_VARIABLES`, `routes/lane.rs::COLUMN_VARIABLES`),
and `column` is zero from 448 on. -/

namespace BinaryJoltQed.Tests.Protocol.Routes

open BinaryJoltQed BinaryJoltQed.Protocol BinaryJoltQed.Protocol.Routes
  BinaryJoltQed.Tests.Protocol.Samples BF128Ghash

/-- Each router's entry count of `canonical`, whether every entry lies in the index ranges
(`Entry.inRange`, without which the fingerprint's 64-bit codes could wrap), and its
fingerprint, in `LaneRouter` order. -/
def fingerprints (widths : Layout.ChunkWidths) (lowestAddress : Nat) :
    List (Nat × Bool × UInt64 × UInt64) :=
  [.variant, .shift, .memory, .compare, .branch].map fun r =>
    let es := canonical ⟨widths, lowestAddress⟩ r
    (es.length, es.all (·.inRange r), fingerprint es)

/-- $\sum_{c<448}\gamma^c\,w(c)$ for the router weights `EvalContext.laneWeight`. -/
def weightSum (ρ₁ : Fin 6 → ConcreteBF128Ghash) (laneA laneB θ γ : ConcreteBF128Ghash) :
    ConcreteBF128Ghash :=
  ((List.range 448).foldl (fun (acc, p) c =>
    (acc + p * EvalContext.laneWeight ρ₁ laneA laneB θ c, p * γ)) (0, 1)).1

";

/// One `#guard` line comparing `fingerprints` at a layout with Rust's entries.
fn route_guard(out: &mut String, name: &str, layout: &Layout) -> Result<(), Box<dyn Error>> {
    let lowest = layout.lowest_address();
    let tensors = RouteTensors::lane(layout, false).map_err(|e| format!("{name}: {e:?}"))?;
    let prints = ROUTERS
        .iter()
        .map(|router| {
            let entries = tensors
                .entries(*router)
                .map_err(|e| format!("{name}: {e:?}"))?;
            let (a, b) = fingerprint(&entries)?;
            Ok(format!("({}, true, {a:#x}, {b:#x})", entries.len()))
        })
        .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
    writeln!(
        out,
        "#guard fingerprints {name} {lowest:#x} ==\n  [{}]",
        prints.join(",\n   ")
    )?;
    Ok(())
}

/// The weight guard: Rust's $\sum_c\gamma^c w(c)$ at a seeded point.
fn weight_guard(out: &mut String) -> Result<(), Box<dyn Error>> {
    let mut rng = ChaCha8Rng::seed_from_u64(WEIGHT_SEED);
    let rho: Vec<F128> = (0..6).map(|_| draw(&mut rng)).collect();
    let (lane_a, lane_b, gamma) = (draw(&mut rng), draw(&mut rng), draw(&mut rng));
    let theta = F128::from_raw(theta_power(1).to_raw());
    let weights = LaneWeights::new(&rho, lane_a, lane_b).map_err(|e| format!("{e:?}"))?;
    let (mut sum, mut power) = (F128::from_raw(0), F128::from_raw(1));
    for column in 0..COLUMNS {
        sum += power * weights.column(column).map_err(|e| format!("{e:?}"))?;
        power *= gamma;
    }
    let point: Vec<String> = rho
        .iter()
        .map(|v| format!("ofBitVec {}", literal(*v)))
        .collect();
    writeln!(
        out,
        "\n/-- The seeded row point. -/\ndef ρ₁ : Fin 6 → ConcreteBF128Ghash := fun i =>\n  \
         [{}].getD i.val 0\n\n#guard weightSum ρ₁ (ofBitVec {}) (ofBitVec {}) (ofBitVec {})\n    \
         (ofBitVec {}) == ofBitVec {}",
        point.join(",\n   "),
        literal(lane_a),
        literal(lane_b),
        literal(theta),
        literal(gamma),
        literal(sum)
    )?;
    Ok(())
}

/// The layouts at which the route tensors are compared with Rust, with their Lean names: the
/// samples, then `EXTRA_LAYOUTS`.
pub(super) fn route_layouts() -> Result<Vec<(String, Layout)>, Box<dyn Error>> {
    let mut layouts: Vec<(String, Layout)> = samples()?
        .into_iter()
        .map(|sample| (sample.layout_name(), sample.layout))
        .collect();
    for extra in &EXTRA_LAYOUTS {
        let layout = Layout::from_admitted_widths(
            extra.b,
            extra.a,
            EXTRA_LOWEST,
            Configuration::RV64I,
            extra.bytecode,
            extra.ram,
        )
        .map_err(|e| format!("{}: {e:?}", extra.name))?;
        layouts.push((extra.name.to_owned(), layout));
    }
    Ok(layouts)
}

/// Renders `Tests/Protocol/Routes.lean`.
///
/// # Errors
///
/// Fails when Rust rejects an extra layout, cannot build a layout's lane routes, or returns an
/// entry outside the Lean index ranges.
pub fn render_protocol_route_tests() -> Result<String, Box<dyn Error>> {
    let mut out = String::from(HEADER);
    out.push_str(
        "\nimport BinaryJoltQed.Protocol.Catalogue.Semantics\nimport BinaryJoltQed.Tests.Protocol.Samples\n\
         import CompPoly.Fields.Binary.BF128Ghash.Impl\n\n",
    );
    out.push_str(PREAMBLE);
    for extra in &EXTRA_LAYOUTS {
        let lean = |widths: &[u8]| {
            let items: Vec<String> = widths.iter().map(u8::to_string).collect();
            format!("[{}]", items.join(", "))
        };
        writeln!(
            out,
            "/-- Chunk widths with a RAM chunk of width 2. -/\ndef {} : Layout.ChunkWidths := \
             ⟨{}, {}⟩\n",
            extra.name,
            lean(extra.ram),
            lean(extra.bytecode)
        )?;
    }
    for (name, layout) in route_layouts()? {
        route_guard(&mut out, &name, &layout)?;
    }
    weight_guard(&mut out)?;
    out.push_str("\nend BinaryJoltQed.Tests.Protocol.Routes\n");
    Ok(out)
}
