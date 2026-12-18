//! The points at which the base path evaluates the succinct polynomials of
//! `Protocol/Tables/Succinct.lean`, checked against the lengths of Rust's points.
//!
//! `uses` lists the families in the derived-value definitions of `Protocol/Catalogue/Semantics.lean`, one
//! exhaustive `match` per Rust derived-id enum, so a new derived id does not compile until it is
//! mapped. The list is written by hand from those definitions; no check compares it with Lean.
//! `STEPS` lists the Rust verifier steps that evaluate a family outside any member expression.
//! Every constant width is read from Rust: the `Pos` chunk widths from `Layout::POS_RA`, router
//! slots from `public::routes`, selector and register widths from `Configuration::RV64I` and
//! `KindSelector`.
//!
//! At every sample, `Point::check` compares the size of each point with the length of a Rust point
//! (`opening_points::opening_dimensions`): the cycle point $t$ with the `ShouldBranch` point, the
//! lane point $6+t$ with the `Az` point, the row point and bit point with the `Az` and `Inc`
//! points less the cycle point, the address points with the `RamRa`, `BytecodeAddressClaim`
//! and `Rs1Ra` points, each chunk point $m_c$ with the `MirrorChunk(c)` and `MirrorFlip(c)`
//! points less the cycle point, each `Pos` chunk point with the `PosRa` points, the router
//! slots with the `RouterFold` points, and the selector slots with the `VariantBits`,
//! `Variant` and kind-selector points. For the word slots, the check builds each router-cycle
//! member at a random short point and compares every word weight it derives with
//! `points::eq_index` on the slots of `word_slots`. For the I/O mask,
//! `io_suffix::check_io_suffix` runs Rust's `public::io::io_mask` on random RAM address points
//! with the interval $[0,h)$, for endpoints $h$ that give every value of $v_2(h)$ below $a$. It
//! requires the mask to equal `points::lt` on the suffix of $a-v_2(h)$ coordinates and to differ
//! from `lt` on the suffix one coordinate shorter.

use binary_jolt_arith::{Configuration, KindSelector, Layout};
use binary_jolt_verifier::ids::{
    BitsReductionDerived, BytecodeAddressDerived, BytecodeCycleDerived, ChunkMirrorDerived,
    CommittedPolynomial, CycleWeight, DerivedId, OuterDerived, OutputCheckDerived, PolynomialId,
    RamRaProductDerived, RamValEvaluationDerived, ReadCheckingDerived, Router, RouterCycleDerived,
    RouterShortDerived, ValEvaluationDerived, VirtualPolynomial,
};
use binary_jolt_verifier::points;
use binary_jolt_verifier::public::routes::{
    selector_slots, source_slots, word_slots, SHORT_VARIABLES,
};
use binary_jolt_verifier::stages::router::cycles::{
    RouterCycleBranch, RouterCycleCompare, RouterCycleMemory, RouterCycleVariant,
};
use jolt_field::{Zero, F128};
use jolt_verifier::stages::relations::ConcreteSumcheck;
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::id_enum::tag;
use super::io_suffix::check_io_suffix;
use super::layouts::Sample;
use super::opening_points::Dimensions;

/// The number of coordinates of the lane row point and of the word bit point.
const BIT_COORDINATES: usize = 6;

/// A succinct family of `Protocol/Tables/Succinct.lean`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Family {
    Eq,
    Lt,
    Next,
    Lift,
    ChunkEval,
    MirrorTarget,
}

impl Family {
    /// The families in the order of `Tests/Protocol/Succinct.lean`.
    pub(crate) const ALL: [Self; 6] = [
        Self::Eq,
        Self::Lt,
        Self::Next,
        Self::Lift,
        Self::ChunkEval,
        Self::MirrorTarget,
    ];

    /// The Lean definition, relative to `BinaryJoltQed.Protocol`.
    pub(crate) fn lean(self) -> &'static str {
        match self {
            Self::Eq => "eq",
            Self::Lt => "lt",
            Self::Next => "next",
            Self::Lift => "lift",
            Self::ChunkEval => "chunkEval",
            Self::MirrorTarget => "mirrorTarget",
        }
    }

    /// The theorems that relate the definition to ArkLib, `Mirror` or Boolean indices.
    pub(crate) fn theorems(self) -> &'static [&'static str] {
        match self {
            Self::Eq => &["eq_eq_eqTilde", "eq_bits"],
            Self::Lt => &["lt_bits", "lt_eq_MLE"],
            Self::Next => &["next_bits", "next_eq_MLE"],
            Self::Lift => &["lift_bits"],
            Self::ChunkEval => &[],
            Self::MirrorTarget => &["mirrorTarget_eq_eval_target"],
        }
    }
}

/// A kind of point at which a family is evaluated.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Point {
    /// The lane row and cycle point $(\rho_1,r_1)$.
    RowCycle,
    /// The lane row point $\rho_1$.
    Row,
    /// A cycle point $r_1$ to $r_6$.
    Cycle,
    /// The word bit point $p$.
    Bit,
    /// The RAM address point $a_{\rm ram}$.
    RamAddress,
    /// The bytecode address point $a_{\rm bc}$.
    BytecodeAddress,
    /// The register address point $a_{\rm reg}$.
    RegisterAddress,
    /// The source and selector slots of a router.
    RouteSlots(Router),
    /// The word slots of a router.
    WordSlots(Router),
    /// The source slots $x_{0:10}$ of the Variant router.
    VariantSource,
    /// The selector slots of the Variant, ShiftKind, AccessKind and KeyKind selectors.
    SelectorSlots,
    /// A position chunk point $p_d$.
    PosChunk,
    /// The chunk points $m_c$, one per chunk.
    ChunkPoints,
    /// The chunk points $m_c$ and their flips $1+m_c$, one pair per chunk.
    ChunksAndFlips,
    /// The suffix of $a_{\rm ram}$ that `public/io.rs::below` (`below`) passes to `points::lt` for
    /// an I/O mask endpoint $h$.
    IoSuffix,
}

impl Point {
    /// Compares the size of the point with Rust's point lengths at `sample`.
    fn check(self, sample: &Sample, rust: &Lengths<'_>) -> Result<(), String> {
        let configuration = Configuration::RV64I;
        let virtual_ = PolynomialId::Virtual;
        let committed = PolynomialId::Committed;
        let chunks = |flips: bool| -> Result<(), String> {
            for (c, (_, chunk)) in sample.layout.certified_chunks().enumerate() {
                let bits = usize::from(chunk.bits());
                let length = rust.after_cycle(virtual_(VirtualPolynomial::MirrorChunk(c)))?;
                expect("a chunk point", length, bits)?;
                if flips {
                    let length = rust.after_cycle(virtual_(VirtualPolynomial::MirrorFlip(c)))?;
                    expect("a flipped chunk point", length, bits)?;
                }
            }
            Ok(())
        };
        match self {
            Self::RowCycle => expect(
                "the lane row and cycle point",
                rust.length(virtual_(VirtualPolynomial::Az))?,
                BIT_COORDINATES + sample.t,
            ),
            Self::Row => expect(
                "the lane row point",
                rust.after_cycle(virtual_(VirtualPolynomial::Az))?,
                BIT_COORDINATES,
            ),
            Self::Cycle => expect("the cycle point", rust.cycle, sample.t),
            Self::Bit => expect(
                "the word bit point",
                rust.after_cycle(committed(CommittedPolynomial::Inc))?,
                BIT_COORDINATES,
            ),
            Self::RamAddress => expect(
                "the RAM address point",
                rust.after_cycle(virtual_(VirtualPolynomial::RamRa))?,
                sample.a(),
            ),
            Self::BytecodeAddress => expect(
                "the bytecode address point",
                rust.length(virtual_(VirtualPolynomial::BytecodeAddressClaim))?,
                sample.b(),
            ),
            Self::PosChunk => {
                let pos = [CommittedPolynomial::PosRa0, CommittedPolynomial::PosRa1];
                for (chunk, polynomial) in Layout::POS_RA.iter().zip(pos) {
                    let length = rust.after_cycle(committed(polynomial))?;
                    expect("a position chunk point", length, usize::from(chunk.bits()))?;
                }
                Ok(())
            }
            Self::ChunkPoints => chunks(false),
            Self::ChunksAndFlips => chunks(true),
            Self::RegisterAddress => expect(
                "the register address point",
                rust.after_cycle(virtual_(VirtualPolynomial::Rs1Ra))?,
                configuration.log_register_count(),
            ),
            Self::RouteSlots(router) => expect(
                "the point of the router slots",
                rust.length(virtual_(VirtualPolynomial::RouterFold(router)))?,
                source_slots(router).len() + selector_slots(router).len(),
            ),
            Self::WordSlots(router) => check_word_slots(sample, rust.cycle, router),
            Self::VariantSource => expect(
                "the point of the Variant source slots",
                rust.after_cycle(committed(CommittedPolynomial::VariantBits))?,
                source_slots(Router::Variant).len(),
            ),
            Self::SelectorSlots => {
                for (polynomial, bits) in [
                    (VirtualPolynomial::Variant, configuration.selector_bits()),
                    (VirtualPolynomial::ShiftKind, KindSelector::Shift.bits()),
                    (VirtualPolynomial::AccessKind, KindSelector::Access.bits()),
                    (VirtualPolynomial::KeyKind, KindSelector::Key.bits()),
                ] {
                    let length = rust.after_cycle(virtual_(polynomial))?;
                    expect("the point of the selector slots", length, bits)?;
                }
                Ok(())
            }
            Self::IoSuffix => {
                check_io_suffix(rust.after_cycle(virtual_(VirtualPolynomial::RamRa))?)
            }
        }
    }
}

/// Fails unless the Rust point `what` has `stated` coordinates.
fn expect(what: &str, length: usize, stated: usize) -> Result<(), String> {
    if length == stated {
        Ok(())
    } else {
        Err(format!(
            "{what} has {length} coordinates in Rust, not {stated}"
        ))
    }
}

/// The word weights `RouterCycleDerived::WordWeight(n)` that a Rust router-cycle member derives,
/// one `(n, weight)` per `n` in its output expression, for the member `$relation` of `$router`
/// at `layout`, cycle width `cycle` and short point `x`.
macro_rules! rust_word_weights {
    ($relation:ident, $router:expr, $layout:expr, $cycle:expr, $x:expr) => {{
        let relation = stringify!($relation);
        let member = $relation::<F128>::new($layout, vec![F128::zero(); $cycle], $x)
            .map_err(|error| format!("{relation}::new: {error:?}"))?;
        let rounds = ConcreteSumcheck::<F128>::rounds(&member);
        let inputs = Default::default();
        let outputs = member
            .derive_opening_points(&vec![F128::zero(); rounds], &inputs)
            .map_err(|error| format!("{relation}::derive_opening_points: {error:?}"))?;
        let mut indices = Vec::new();
        let _ = member
            .cached_output_expression()
            .ok_or_else(|| format!("{relation} caches no output expression"))?
            .evaluate(
                |_| F128::zero(),
                |_| F128::zero(),
                |id| {
                    if let DerivedId::RouterCycle(_, RouterCycleDerived::WordWeight(n)) = id {
                        indices.push(*n);
                    }
                    F128::zero()
                },
            );
        indices.sort_unstable();
        indices.dedup();
        indices
            .into_iter()
            .map(|n| {
                let id = DerivedId::RouterCycle($router, RouterCycleDerived::WordWeight(n));
                member
                    .derive_output_term(&id, &inputs, &outputs, &Default::default())
                    .map(|weight| (n, weight))
                    .map_err(|error| format!("{relation}::derive_output_term: {error:?}"))
            })
            .collect::<Result<Vec<_>, String>>()?
    }};
}

/// Compares each word weight that Rust's router-cycle member of `router` derives at a random
/// short point $x$ with `points::eq_index` on the slots of $x$ that `word_slots(router)` names. The weights are polynomials of degree at most 1 in
/// each coordinate. A wrong slice therefore gives a different value at the random point,
/// except with negligible probability.
fn check_word_slots(sample: &Sample, cycle: usize, router: Router) -> Result<(), String> {
    let mut rng = ChaCha8Rng::seed_from_u64(0x3d_51);
    let x: Vec<F128> = (0..SHORT_VARIABLES)
        .map(|_| F128::from_raw(u128::from(rng.next_u64()) << 64 | u128::from(rng.next_u64())))
        .collect();
    let layout = &sample.layout;
    let rust = match router {
        Router::Variant => rust_word_weights!(RouterCycleVariant, router, layout, cycle, x.clone()),
        Router::Memory => rust_word_weights!(RouterCycleMemory, router, layout, cycle, x.clone()),
        Router::Compare => rust_word_weights!(RouterCycleCompare, router, layout, cycle, x.clone()),
        Router::Branch => rust_word_weights!(RouterCycleBranch, router, layout, cycle, x.clone()),
        Router::Shift => return Err("the Shift router has no word weights".to_owned()),
    };
    if rust.is_empty() {
        return Err(format!("router {} derives no word weights", tag(&router)));
    }
    let range = word_slots(router);
    let slots = x
        .get(range.clone())
        .ok_or("the word slots do not fit in the short point")?;
    for (n, weight) in rust {
        let expected =
            points::eq_index(slots, n).map_err(|error| format!("eq_index: {error:?}"))?;
        if weight != expected {
            return Err(format!(
                "router {} weights word {n} on other slots than {range:?}",
                tag(&router)
            ));
        }
    }
    Ok(())
}

/// Rust's opening point lengths at one sample, with the cycle point length.
struct Lengths<'a> {
    dimensions: &'a Dimensions,
    /// The length of the `ShouldBranch` point, the cycle point.
    cycle: usize,
}

impl<'a> Lengths<'a> {
    fn new(dimensions: &'a Dimensions) -> Result<Self, String> {
        let mut lengths = Self {
            dimensions,
            cycle: 0,
        };
        lengths.cycle =
            lengths.length(PolynomialId::Committed(CommittedPolynomial::ShouldBranch))?;
        Ok(lengths)
    }

    /// The length of every Rust point of `polynomial`, which must agree.
    fn length(&self, polynomial: PolynomialId) -> Result<usize, String> {
        let mut found = self
            .dimensions
            .iter()
            .filter(|(id, _)| id.polynomial == polynomial)
            .map(|(_, length)| *length);
        let first = found
            .next()
            .ok_or_else(|| format!("Rust opens no point for {polynomial:?}"))?;
        if found.any(|length| length != first) {
            return Err(format!(
                "Rust opens {polynomial:?} at points of different lengths"
            ));
        }
        Ok(first)
    }

    /// The length of the Rust point of `polynomial` less the cycle point at its end.
    fn after_cycle(&self, polynomial: PolynomialId) -> Result<usize, String> {
        self.length(polynomial)?
            .checked_sub(self.cycle)
            .ok_or_else(|| format!("the point of {polynomial:?} is shorter than the cycle point"))
    }
}

/// The families in the `Semantics` value of `derived`, each with its point, or `None` for an id
/// outside the base path, which `DerivedId.value` sends to zero.
fn uses(derived: DerivedId) -> Option<Vec<(Family, Point)>> {
    Some(match derived {
        DerivedId::SpartanOuter(d) => match d {
            OuterDerived::EqTau => vec![(Family::Eq, Point::RowCycle)],
        },
        DerivedId::RouterShort(d) => match d {
            RouterShortDerived::ControlOne => vec![(Family::Eq, Point::Row)],
            RouterShortDerived::RouteWeight(router) => vec![
                (Family::Eq, Point::Row),
                (Family::Eq, Point::RouteSlots(router)),
            ],
        },
        DerivedId::RouterCycle(router, d) => match d {
            RouterCycleDerived::EqCycle => vec![(Family::Eq, Point::Cycle)],
            RouterCycleDerived::WordWeight(_) => match router {
                Router::Shift => vec![],
                Router::Variant | Router::Memory | Router::Compare | Router::Branch => {
                    vec![(Family::Eq, Point::WordSlots(router))]
                }
            },
            RouterCycleDerived::OneWeight => match router {
                Router::Variant => vec![(Family::Eq, Point::VariantSource)],
                Router::Compare => vec![
                    (Family::Eq, Point::Bit),
                    (Family::Eq, Point::WordSlots(router)),
                ],
                Router::Shift | Router::Memory | Router::Branch => vec![],
            },
            RouterCycleDerived::CountWeight(_) => return None,
        },
        DerivedId::RegistersReadChecking(d) | DerivedId::RamReadChecking(d) => match d {
            ReadCheckingDerived::EqCycle => vec![(Family::Eq, Point::Cycle)],
            ReadCheckingDerived::Rs1Domain
            | ReadCheckingDerived::PortTargets
            | ReadCheckingDerived::PortProtect => return None,
        },
        DerivedId::RamOutputCheck(d) => match d {
            OutputCheckDerived::EqTau => vec![(Family::Eq, Point::RamAddress)],
            OutputCheckDerived::IoMask => vec![(Family::Eq, Point::RamAddress)],
            OutputCheckDerived::ValIo => {
                vec![(Family::Eq, Point::RamAddress), (Family::Lift, Point::Bit)]
            }
        },
        DerivedId::RegistersValEvaluation(d) => match d {
            ValEvaluationDerived::Lt => vec![(Family::Lt, Point::Cycle)],
            ValEvaluationDerived::RegistersInitial | ValEvaluationDerived::RegistersFinal => vec![],
        },
        DerivedId::RamValEvaluation(d) => match d {
            RamValEvaluationDerived::Lt => vec![(Family::Lt, Point::Cycle)],
            RamValEvaluationDerived::RamInitialInput => {
                vec![(Family::Eq, Point::RamAddress), (Family::Lift, Point::Bit)]
            }
            RamValEvaluationDerived::ProtectionWeight => vec![(Family::Eq, Point::RamAddress)],
            RamValEvaluationDerived::EqReadCycle => vec![(Family::Eq, Point::Cycle)],
            RamValEvaluationDerived::RamInitialSnapshot
            | RamValEvaluationDerived::RamFinalSnapshot => return None,
        },
        DerivedId::BytecodeReadAddress(d) => match d {
            BytecodeAddressDerived::EntryPc => vec![(Family::Lift, Point::Bit)],
            BytecodeAddressDerived::FinalPc => {
                vec![(Family::Eq, Point::Cycle), (Family::Lift, Point::Bit)]
            }
            BytecodeAddressDerived::EqFinal => vec![(Family::Eq, Point::BytecodeAddress)],
            BytecodeAddressDerived::HaltCoefficient(_) | BytecodeAddressDerived::StraddleFold => {
                return None
            }
        },
        DerivedId::BytecodeReadCycle(d) => match d {
            BytecodeCycleDerived::BytecodeFold(group) => {
                let mut list = vec![(Family::Eq, Point::BytecodeAddress)];
                match group {
                    CycleWeight::Router => {
                        list.extend([
                            (Family::Lift, Point::Bit),
                            (Family::Eq, Point::SelectorSlots),
                        ]);
                    }
                    CycleWeight::Read | CycleWeight::Val => {
                        list.push((Family::Eq, Point::RegisterAddress));
                    }
                    CycleWeight::Entry | CycleWeight::Next => {
                        list.push((Family::Lift, Point::Bit));
                    }
                }
                list
            }
            BytecodeCycleDerived::Weight(group) => match group {
                CycleWeight::Router | CycleWeight::Read | CycleWeight::Val | CycleWeight::Entry => {
                    vec![(Family::Eq, Point::Cycle)]
                }
                CycleWeight::Next => vec![(Family::Next, Point::Cycle)],
            },
            BytecodeCycleDerived::CaptureFold
            | BytecodeCycleDerived::CaptureWeight
            | BytecodeCycleDerived::AddressFold
            | BytecodeCycleDerived::AddressWeight => return None,
        },
        DerivedId::RamRaProduct(d) => match d {
            RamRaProductDerived::EqRead | RamRaProductDerived::EqVal => {
                vec![(Family::Eq, Point::Cycle)]
            }
        },
        DerivedId::BitsReduction(d) => match d {
            BitsReductionDerived::PosZero(_) => vec![(Family::Eq, Point::PosChunk)],
            BitsReductionDerived::ColumnWeight(_) => vec![
                (Family::Eq, Point::Cycle),
                (Family::Eq, Point::VariantSource),
                (Family::Eq, Point::PosChunk),
                (Family::Eq, Point::Bit),
            ],
            BitsReductionDerived::StraddleColumns => return None,
        },
        DerivedId::ChunkMirror(d) => match d {
            ChunkMirrorDerived::MirrorInput => vec![(Family::MirrorTarget, Point::ChunkPoints)],
            ChunkMirrorDerived::EqCycle => vec![(Family::Eq, Point::Cycle)],
            ChunkMirrorDerived::MirrorWeight(_) => vec![],
        },
        DerivedId::ImageInitEval(_) | DerivedId::LinkCycleGf(_) | DerivedId::LinkCycleCl(_) => {
            return None
        }
    })
}

/// A Rust verifier step that evaluates a family outside any member expression.
struct Step {
    family: Family,
    point: Point,
    /// The Rust sites of the step, each under `crates/binary-jolt-verifier/src/`: a directory, or
    /// a file path followed by `::` and an item of that file.
    sites: &'static [&'static str],
}

/// The verifier steps, with their Rust functions under `crates/binary-jolt-verifier/src/`.
const STEPS: [Step; 4] = [
    Step {
        family: Family::Eq,
        point: Point::BytecodeAddress,
        sites: &[
            "stages/memory/bytecode/verify.rs::Inputs::reduce_stream",
            "public/bytecode.rs::packed_columns",
            "public/bytecode.rs::packed_bytecode_columns",
        ],
    },
    Step {
        family: Family::Lt,
        point: Point::IoSuffix,
        sites: &["public/io.rs::below", "public/io.rs::io_mask"],
    },
    Step {
        family: Family::Lift,
        point: Point::Bit,
        sites: &[
            "stages/memory/bytecode/verify.rs::finish",
            "stages/memory/bytecode/bytecode_read.rs::BytecodeReadAddress::for_geometry",
            "stages/memory/bytecode/bytecode_read.rs::BytecodeReadAddress::public_weights",
            "public/bytecode.rs::from_columns",
        ],
    },
    Step {
        family: Family::ChunkEval,
        point: Point::ChunksAndFlips,
        sites: &["stages/reduce/cycles"],
    },
];

/// The files and directories of the steps' sites, under `crates/binary-jolt-verifier/src/`.
pub(crate) fn step_paths() -> impl Iterator<Item = &'static str> {
    STEPS
        .iter()
        .flat_map(|step| step.sites)
        .map(|site| site.split_once("::").map_or(*site, |(path, _)| path))
}

/// Checks the size of every point at which the values `derived` and the verifier steps evaluate
/// a succinct family.
///
/// # Errors
///
/// Fails when a derived id has no mapping, when a family has no use, or when a point size
/// differs from Rust's at `sample`.
pub(crate) fn check_succinct(
    derived: &[DerivedId],
    sample: &Sample,
    dimensions: &Dimensions,
) -> Result<(), String> {
    let mut found: Vec<(Family, Point)> =
        STEPS.iter().map(|step| (step.family, step.point)).collect();
    for id in derived {
        let list = uses(*id).ok_or_else(|| format!("{id:?} has no succinct-family mapping"))?;
        for used in list {
            if !found.contains(&used) {
                found.push(used);
            }
        }
    }
    for family in Family::ALL {
        if found.iter().all(|(used, _)| *used != family) {
            return Err(format!("the family {} has no use", family.lean()));
        }
    }
    let rust = Lengths::new(dimensions)?;
    found
        .iter()
        .try_for_each(|(_, point)| point.check(sample, &rust))
}
