//! The number of variables of each base-path polynomial at an opening.
//!
//! `Widths::arity` states each arity from its parts: a word table takes a 6-bit bit point
//! before its cycle point, memory states take address, bit, then cycle, and a router fold takes
//! its router's source and selector slots. Every width is read from Rust: `t`, `a` and `b`
//! from the sample, chunk widths from its `Layout`, selector and register widths from
//! `Configuration::RV64I` and `KindSelector`, and router slots from `public::routes`.
//!
//! `check_arities` compares it with the length of the point at which the producing member's
//! `derive_opening_points` opens the polynomial (`opening_points::opening_dimensions`).
//! `RamInitialImage` has no producing member on the base path. Batch `memory.value` evaluates the
//! image at `memory_read.final_point()` (`stages/memory/value/verify.rs`), and
//! `opening_points::opening_points` records that point by calling `final_point` on a
//! `memory.read` output built from the members' derived points.

use binary_jolt_arith::{Configuration, KindSelector, Layout, LANE_ROWS};
use binary_jolt_verifier::ids::{
    CommittedPolynomial, OpeningId, PolynomialId, Router, StaticPolynomial, VirtualPolynomial,
};
use binary_jolt_verifier::public::routes::{selector_slots, source_slots};

use super::layouts::Sample;
use super::opening_points::Dimensions;

/// The widths that the arities read at one sample.
struct Widths {
    t: usize,
    a: usize,
    b: usize,
    layout: Layout,
}

impl Widths {
    /// The widths of `sample`.
    fn new(sample: &Sample) -> Self {
        Self {
            t: sample.t,
            a: sample.a(),
            b: sample.b(),
            layout: sample.layout.clone(),
        }
    }

    /// The bit point of a 64-bit word: $p\in\mathbb{F}^6$.
    fn bit() -> usize {
        LANE_ROWS.ilog2() as usize
    }

    /// The width of chunk `index`, after at most `index + 1` iterator steps.
    fn chunk(chunks: impl Iterator<Item = u8>, index: usize) -> Result<usize, String> {
        chunks
            .map(usize::from)
            .nth(index)
            .ok_or_else(|| format!("no chunk {index}"))
    }

    /// The slots of router `r`'s fold: its source and selector projections.
    fn fold(router: Router) -> usize {
        source_slots(router).len() + selector_slots(router).len()
    }

    /// The variables of `polynomial` at its opening, or `None` off the base path. The
    /// lookup is constant time except for a walk to the selected chunk of a chunk family.
    fn arity(&self, polynomial: PolynomialId) -> Result<Option<usize>, String> {
        let (t, a, b, bit) = (self.t, self.a, self.b, Self::bit());
        let configuration = Configuration::RV64I;
        let reg = configuration.log_register_count();
        let pos = self.layout.pos_ra();
        Ok(Some(match polynomial {
            PolynomialId::Committed(p) => match p {
                CommittedPolynomial::VariantBits => source_slots(Router::Variant).len() + t,
                CommittedPolynomial::PosRa0 => Self::chunk(pos.iter().map(|c| c.bits()), 0)? + t,
                CommittedPolynomial::PosRa1 => Self::chunk(pos.iter().map(|c| c.bits()), 1)? + t,
                CommittedPolynomial::ShouldBranch | CommittedPolynomial::Column(_) => t,
                CommittedPolynomial::Inc => bit + t,
                CommittedPolynomial::BridgeColumns => return Ok(None),
            },
            PolynomialId::Virtual(p) => match p {
                VirtualPolynomial::Az
                | VirtualPolynomial::Bz
                | VirtualPolynomial::Cz
                | VirtualPolynomial::Rs1HiValue
                | VirtualPolynomial::Rs2HiValue
                | VirtualPolynomial::RdHiPreValue
                | VirtualPolynomial::Rs1Value
                | VirtualPolynomial::Rs2Value
                | VirtualPolynomial::RdPreValue
                | VirtualPolynomial::RamReadValue
                | VirtualPolynomial::NextPC
                | VirtualPolynomial::PC
                | VirtualPolynomial::Imm
                | VirtualPolynomial::FallThroughPC
                | VirtualPolynomial::PCPlusImm => bit + t,
                VirtualPolynomial::RouterFold(router) => Self::fold(router),
                VirtualPolynomial::Variant => configuration.selector_bits() + t,
                VirtualPolynomial::ShiftKind => KindSelector::Shift.bits() + t,
                VirtualPolynomial::AccessKind => KindSelector::Access.bits() + t,
                VirtualPolynomial::KeyKind => KindSelector::Key.bits() + t,
                VirtualPolynomial::Branch | VirtualPolynomial::Store => t,
                VirtualPolynomial::Rs1Ra | VirtualPolynomial::Rs2Ra | VirtualPolynomial::RdWa => {
                    reg + t
                }
                VirtualPolynomial::RegistersVal => reg + bit + t,
                VirtualPolynomial::RamVal => a + bit + t,
                VirtualPolynomial::RamFinal | VirtualPolynomial::RamInitialImage => a + bit,
                VirtualPolynomial::RamRa => a + t,
                VirtualPolynomial::BytecodeAddressClaim => b,
                VirtualPolynomial::BytecodeRaChunk(i) => {
                    Self::chunk(self.layout.bytecode_ra().iter().map(|c| c.bits()), i)? + t
                }
                VirtualPolynomial::RamRaChunk(i) => {
                    Self::chunk(self.layout.ram_ra().iter().map(|c| c.bits()), i)? + t
                }
                VirtualPolynomial::MirrorChunk(i) | VirtualPolynomial::MirrorFlip(i) => {
                    Self::chunk(self.layout.certified_chunks().map(|(_, c)| c.bits()), i)? + t
                }
                VirtualPolynomial::Exit
                | VirtualPolynomial::Capture
                | VirtualPolynomial::RamAddress
                | VirtualPolynomial::Advice
                | VirtualPolynomial::LinkWeight(_)
                | VirtualPolynomial::LinkCount
                | VirtualPolynomial::LinkTable
                | VirtualPolynomial::Tag
                | VirtualPolynomial::RamPortRa(_)
                | VirtualPolynomial::RamPortWa(_)
                | VirtualPolynomial::StraddleCount(_) => return Ok(None),
            },
            PolynomialId::Static(p) => match p {
                StaticPolynomial::BytecodeColumn(_) => b,
                StaticPolynomial::ImageColumn(_) => return Ok(None),
            },
        }))
    }
}

/// Checks that `Widths::arity` gives the Rust point length of each of `openings` at `sample`.
///
/// # Errors
///
/// Fails when Rust opens no point for an opening, or the two numbers differ.
pub(crate) fn check_arities(
    sample: &Sample,
    openings: &[OpeningId],
    dimensions: &Dimensions,
) -> Result<(), String> {
    let widths = Widths::new(sample);
    for opening in openings {
        let rust = dimensions
            .get(opening)
            .copied()
            .ok_or_else(|| format!("Rust opens no point for {opening:?}"))?;
        let stated = widths.arity(opening.polynomial)?;
        if stated != Some(rust) {
            return Err(format!(
                "Rust opens {opening:?} at {rust} coordinates, but Widths::arity gives {stated:?}"
            ));
        }
    }
    Ok(())
}
