//! Reads the verifier's opening points and registered output IDs at a sample layout.
//!
//! Distinct tags stand for each coordinate of the batch challenge vectors, and a tag's
//! low bit records addition of one. The concrete members receive tagged points in their
//! constructors and derive their own output points at their actual batch windows. The
//! generator decodes the coordinates in order, failing on any value outside the tag set.
//! Each coordinate gets an independent basis bit across several `F128` vectors. Each pass runs
//! the verifier's constructors and point derivations, with `O(n²)` work to pair the points of a
//! member with `n` output IDs. The generator then scans the returned coordinates in each pass.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Debug;
use std::sync::Arc;

use binary_jolt_arith::Layout;
use binary_jolt_verifier::ids::{ChallengeId, DerivedId, OpeningId, RelationId, VirtualPolynomial};
use binary_jolt_verifier::proof::ReadCheckingValues;
use binary_jolt_verifier::public::routes::{RouteTensors, SHORT_VARIABLES};
use binary_jolt_verifier::stages::memory::bytecode::{
    BytecodeReadAddress, MemoryBytecodeBatchSumchecks,
};
use binary_jolt_verifier::stages::memory::read::{
    MemoryReadBatchOutputClaims, MemoryReadBatchOutputPoints, MemoryReadBatchSumchecks, Output,
    RamOutputCheck, RamReadChecking, RegistersReadChecking,
};
use binary_jolt_verifier::stages::memory::value::{RamValEvaluation, RegistersValEvaluation};
use binary_jolt_verifier::stages::reduce::cycles::{
    BitsReduction, BytecodeReadCycle, ChunkMirror, RamRaProduct,
};
use binary_jolt_verifier::stages::router::cycles::{
    RouterCycleBranch, RouterCycleCompare, RouterCycleMemory, RouterCycleShift, RouterCycleVariant,
    RouterCyclesBatchSumchecks,
};
use binary_jolt_verifier::stages::router::slots::RouterShortLane;
use binary_jolt_verifier::stages::spartan::lane::spartan_outer::LANE_ROW_VARIABLES;
use binary_jolt_verifier::stages::spartan::lane::SpartanOuter;
use common::jolt_device::{JoltDevice, MemoryConfig, MemoryLayout};
use jolt_claims::{OutputClaims, SymbolicSumcheck};
use jolt_field::{Zero, F128};
use jolt_program::preprocess::PublicIoMemory;
use jolt_verifier::stages::relations::{ConcreteSumcheck, SumcheckOutputClaims};

/// The number of coordinates of each base-path output opening's point.
pub(crate) type Dimensions = BTreeMap<OpeningId, usize>;

/// A tagged verifier challenge vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum PointSource {
    OuterRows,
    OuterCycles,
    Slots,
    RouterCycles,
    RamAddress,
    ReadCycles,
    ValueCycles,
    BytecodeAddress,
    ReduceCycles,
    /// Points used by public terms but absent from the opening map.
    OuterInput,
    OutputCheckInput,
}

impl PointSource {
    pub(crate) const ALL: [Self; 11] = [
        Self::OuterRows,
        Self::OuterCycles,
        Self::Slots,
        Self::RouterCycles,
        Self::RamAddress,
        Self::ReadCycles,
        Self::ValueCycles,
        Self::BytecodeAddress,
        Self::ReduceCycles,
        Self::OuterInput,
        Self::OutputCheckInput,
    ];
}

/// One coordinate of a verifier opening point, with its index in the named challenge vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Coordinate {
    pub(crate) source: PointSource,
    pub(crate) index: usize,
    pub(crate) complemented: bool,
}

/// The per-source ranges in the direct sum of all tag words. A coordinate has one basis bit
/// across the words, which prevents the XOR of distinct coordinates from aliasing a single tag.
/// Each word reserves bit zero for addition of one and sets a marker to distinguish a projected
/// tag from a zero coordinate.
struct PointTags {
    starts: [usize; PointSource::ALL.len() + 1],
}

impl PointTags {
    const MARKER: u128 = 1 << (u128::BITS - 1);
    const BITS_PER_PASS: usize = u128::BITS as usize - 2;

    /// Assigns consecutive disjoint ranges, in one pass over the sources.
    fn new(lengths: [usize; PointSource::ALL.len()]) -> Self {
        let mut starts = [0; PointSource::ALL.len() + 1];
        let mut end = 0;
        for (start, length) in starts.iter_mut().skip(1).zip(lengths) {
            end += length;
            *start = end;
        }
        Self { starts }
    }

    /// The number of field words in a full tag, from one range endpoint.
    fn passes(&self) -> usize {
        self.starts[PointSource::ALL.len()].div_ceil(Self::BITS_PER_PASS)
    }

    /// Projects a coordinate's basis bit into one word in constant time.
    fn raw(ordinal: usize, pass: usize) -> u128 {
        let bit = if ordinal / Self::BITS_PER_PASS == pass {
            1 << (1 + ordinal % Self::BITS_PER_PASS)
        } else {
            0
        };
        Self::MARKER | bit
    }

    /// Issues a source's projected tags in time linear in its length.
    fn point(&self, source: PointSource, pass: usize) -> Vec<F128> {
        let source = source as usize;
        (self.starts[source]..self.starts[source + 1])
            .map(|ordinal| F128::from_raw(Self::raw(ordinal, pass)))
            .collect()
    }

    /// Accepts exactly one issued basis bit with the same complement bit in every pass.
    /// Costs one scan of the passes and a binary search over the sources.
    fn decode(&self, mut words: impl ExactSizeIterator<Item = u128>) -> Option<Coordinate> {
        if words.len() != self.passes() {
            return None;
        }
        let first = words.next()?;
        let low_bit = first & 1;
        let mut ordinal = None;
        for (pass, word) in std::iter::once(first).chain(words).enumerate() {
            if word & (Self::MARKER | 1) != (Self::MARKER | low_bit) {
                return None;
            }
            let payload = word & !(Self::MARKER | 1);
            if payload != 0 {
                if ordinal.is_some() || !payload.is_power_of_two() {
                    return None;
                }
                ordinal = Some(pass * Self::BITS_PER_PASS + payload.trailing_zeros() as usize - 1);
            }
        }
        let ordinal = ordinal?;
        let source = self.starts.partition_point(|&start| start <= ordinal) - 1;
        Some(Coordinate {
            source: *PointSource::ALL.get(source)?,
            index: ordinal - self.starts[source],
            complemented: low_bit != 0,
        })
    }
}

#[derive(Default)]
pub(crate) struct OpeningMap<P = Coordinate> {
    pub(crate) points: BTreeMap<OpeningId, Vec<P>>,
    pub(crate) wire: Vec<(RelationId, BTreeSet<OpeningId>)>,
    aliases: Vec<(OpeningId, OpeningId)>,
}

/// A field of an output claims struct: its values form and the matching points form.
trait Cell {
    /// The field in the points form.
    type Point;

    /// Appends `(value, point)` for each opening of the field, borrowing the coordinates.
    fn pair<'a>(
        &self,
        point: &'a Self::Point,
        out: &mut Vec<(F128, &'a [F128])>,
    ) -> Result<(), String>;
}

impl Cell for F128 {
    type Point = Vec<F128>;

    /// Takes one slice view and makes one amortized constant-time push.
    fn pair<'a>(
        &self,
        point: &'a Vec<F128>,
        out: &mut Vec<(F128, &'a [F128])>,
    ) -> Result<(), String> {
        out.push((*self, point.as_slice()));
        Ok(())
    }
}

/// A family field. Its points form holds one point per opening, or one point shared by every
/// opening of the family: `BitsReduction` and `BytecodeReadAddress` return `columns:
/// vec![point]` from `derive_opening_points` and open every column at that point.
impl Cell for Vec<F128> {
    type Point = Vec<Vec<F128>>;

    /// Checks the lengths in constant time and appends one pair per value in amortized linear time.
    fn pair<'a>(
        &self,
        points: &'a Vec<Vec<F128>>,
        out: &mut Vec<(F128, &'a [F128])>,
    ) -> Result<(), String> {
        if let [shared] = points.as_slice() {
            out.extend(self.iter().map(|v| (*v, shared.as_slice())));
            return Ok(());
        }
        if self.len() != points.len() {
            return Err(format!("{} values but {} points", self.len(), points.len()));
        }
        out.extend(self.iter().zip(points).map(|(v, p)| (*v, p.as_slice())));
        Ok(())
    }
}

impl Cell for Option<F128> {
    type Point = Option<Vec<F128>>;

    /// Checks presence in constant time and makes at most one amortized constant-time push.
    fn pair<'a>(
        &self,
        point: &'a Option<Vec<F128>>,
        out: &mut Vec<(F128, &'a [F128])>,
    ) -> Result<(), String> {
        match (self, point) {
            (Some(value), Some(point)) => out.push((*value, point.as_slice())),
            (None, None) => {}
            (Some(_), None) | (None, Some(_)) => {
                return Err("the value and the point disagree on presence".to_owned())
            }
        }
        Ok(())
    }
}

/// Uses unique resolver values to pair each ID with the point in the matching claims field.
macro_rules! member_points {
    ($out:ident, $member:expr, $relation:ident, $batch:expr, [$($field:ident),+ $(,)?]) => {{
        let member: &$relation<F128> = $member;
        let relation = stringify!($relation);
        let point = member
            .instance_point($batch)
            .map_err(debug_error(concat!(stringify!($relation), "::instance_point")))?;
        let points = member
            .derive_opening_points(point, &Default::default())
            .map_err(debug_error(concat!(stringify!($relation), "::derive_opening_points")))?;
        let wire = member.wire_output_openings();
        let aliases = <$relation<F128> as ConcreteSumcheck<F128>>::aliased_output_openings();
        let mut resolver = Resolver::new(member.symbolic(), &wire, &aliases);
        let values = <SumcheckOutputClaims<F128, $relation<F128>> as OutputClaims<
            F128,
            OpeningId,
        >>::from_opening_values(|id| resolver.answer(id))
        .map_err(debug_error(concat!(stringify!($relation), "::from_opening_values")))?;
        let mut pairs = Vec::new();
        $(
            Cell::pair(&values.$field, &points.$field, &mut pairs)
                .map_err(|error| format!("{relation}.{}: {error}", stringify!($field)))?;
        )+
        resolver.record(&mut $out, relation, &pairs, &values.canonical_order())?;
        $out.wire.push((member.id(), wire));
        $out.aliases.extend(aliases);
        points
    }};
}

struct Resolver {
    expected: BTreeSet<OpeningId>,
    answered: Vec<OpeningId>,
}

impl Resolver {
    /// Collects the symbolic outputs and adds each wire output and alias with a set insertion.
    fn new<S>(symbolic: &S, wire: &BTreeSet<OpeningId>, aliases: &[(OpeningId, OpeningId)]) -> Self
    where
        S: SymbolicSumcheck<
            OpeningId = OpeningId,
            DerivedId = DerivedId,
            ChallengeId = ChallengeId,
        >,
    {
        let mut expected = symbolic.expected_output_openings::<F128>();
        expected.extend(wire);
        expected.extend(aliases.iter().map(|(alias, _)| *alias));
        Self {
            expected,
            answered: Vec::new(),
        }
    }

    /// An output ID's resolver value, computed in constant time.
    fn code(index: usize) -> F128 {
        F128::from_raw(index as u128 + 1)
    }

    /// Checks the expected ID set and scans the IDs resolved so far before assigning a new code.
    fn answer(&mut self, id: &OpeningId) -> Option<F128> {
        if !self.expected.contains(id) {
            return None;
        }
        if let Some(index) = self.answered.iter().position(|o| o == id) {
            return Some(Self::code(index));
        }
        self.answered.push(*id);
        Some(Self::code(self.answered.len() - 1))
    }

    /// Checks that the claims cover every registered, expression and alias output, and that
    /// the listed fields and the canonical order both carry exactly the resolved IDs. For `n`
    /// outputs, the ID sets take `O(n log n)` and the field search takes `O(n²)`, plus point copies.
    fn record(
        &self,
        out: &mut OpeningMap<F128>,
        relation: &str,
        pairs: &[(F128, &[F128])],
        canonical: &[OpeningId],
    ) -> Result<(), String> {
        let answered: BTreeSet<_> = self.answered.iter().copied().collect();
        if self.expected != answered {
            let missing = self.expected.difference(&answered).collect::<Vec<_>>();
            return Err(format!("{relation}: the output claims lack {missing:?}"));
        }
        if pairs.len() != answered.len()
            || canonical.len() != answered.len()
            || canonical.iter().copied().collect::<BTreeSet<_>>() != answered
        {
            return Err(format!(
                "{relation}: the listed fields or canonical_order differ from from_opening_values"
            ));
        }
        for (index, id) in self.answered.iter().enumerate() {
            let mut found = pairs
                .iter()
                .filter(|(value, _)| *value == Self::code(index));
            let (Some((_, point)), None) = (found.next(), found.next()) else {
                return Err(format!(
                    "{relation}: {id:?} is not carried by exactly one field"
                ));
            };
            record_point(out, *id, point)?;
        }
        Ok(())
    }
}

/// Copies one point in time linear in its length and inserts it with a logarithmic map lookup.
fn record_point(out: &mut OpeningMap<F128>, id: OpeningId, point: &[F128]) -> Result<(), String> {
    if out.points.insert(id, point.to_vec()).is_some() {
        return Err(format!("{id:?} is produced twice"));
    }
    Ok(())
}

fn debug_error<E: Debug>(context: &'static str) -> impl Fn(E) -> String {
    move |error| format!("{context}: {error:?}")
}

/// Builds the fixed empty public I/O in constant time. The layout uses fixed-size arithmetic
/// and there are no input or output words to pack.
fn public_io() -> Result<PublicIoMemory, String> {
    let memory_layout = MemoryLayout::try_new(&MemoryConfig {
        max_input_size: 0,
        max_output_size: 0,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 0,
        heap_size: 0,
        program_size: Some(8),
    })
    .map_err(debug_error("MemoryLayout::try_new"))?;
    PublicIoMemory::new(&JoltDevice {
        memory_layout,
        ..JoltDevice::default()
    })
    .map_err(debug_error("PublicIoMemory::new"))
}

/// Runs the base-path point derivations with one projection of the tags. Calls each batch
/// constructor and each member's point derivation once, including the cost of building the
/// lane routes and collecting the member's symbolic outputs. Besides those calls, it spends
/// linear time in the tag and point coordinates it emits and copies. For a member with `n`
/// outputs, resolving the IDs and matching the fields adds `O(n²)` ID comparisons, and
/// inserting them into the map adds `O(n log(N + 1))` for `N` total openings in the projection.
fn opening_projection(
    t: usize,
    layout: &Layout,
    tags: &PointTags,
    pass: usize,
) -> Result<OpeningMap<F128>, String> {
    let mut out = OpeningMap::default();
    let outer_rows = tags.point(PointSource::OuterRows, pass);
    let outer_cycles = tags.point(PointSource::OuterCycles, pass);
    let outer_point = [outer_rows.as_slice(), &outer_cycles].concat();
    let outer = SpartanOuter::new(t, tags.point(PointSource::OuterInput, pass))
        .map_err(debug_error("SpartanOuter::new"))?;
    let _ = member_points!(out, &outer, SpartanOuter, &outer_point, [az, bz, cz]);

    let routes = RouteTensors::lane(layout, false).map_err(debug_error("RouteTensors::lane"))?;
    let short = RouterShortLane::new(outer_rows, outer_cycles.clone(), Arc::new(routes), layout)
        .map_err(debug_error("RouterShortLane::new"))?;
    let slots = tags.point(PointSource::Slots, pass);
    let _ = member_points!(
        out,
        &short,
        RouterShortLane,
        &slots,
        [variant, shift, memory, compare, branch]
    );

    let cycles = RouterCyclesBatchSumchecks::new(layout, outer_cycles, slots.clone())
        .map_err(debug_error("RouterCyclesBatchSumchecks::new"))?;
    let router_cycles = tags.point(PointSource::RouterCycles, pass);
    let _ = member_points!(
        out,
        &cycles.variant,
        RouterCycleVariant,
        &router_cycles,
        [
            rs1_value,
            rs2_value,
            rd_pre_value,
            imm,
            fall_through_pc,
            pc_plus_imm,
            pc,
            next_pc,
            variant_bits,
            variant,
            capture,
            advice,
        ]
    );
    let _ = member_points!(
        out,
        &cycles.shift,
        RouterCycleShift,
        &router_cycles,
        [rs2_value, shift_kind, pos_ra_0, pos_ra_1]
    );
    let _ = member_points!(
        out,
        &cycles.memory,
        RouterCycleMemory,
        &router_cycles,
        [ram_read_value, rd_pre_value, inc, access_kind, pos_ra_0]
    );
    let _ = member_points!(
        out,
        &cycles.compare,
        RouterCycleCompare,
        &router_cycles,
        [rs1_value, rs2_value, imm, key_kind, pos_ra_0, pos_ra_1]
    );
    let _ = member_points!(
        out,
        &cycles.branch,
        RouterCycleBranch,
        &router_cycles,
        [fall_through_pc, pc_plus_imm, branch, should_branch, exit]
    );

    let r_bit = slots[..LANE_ROW_VARIABLES].to_vec();
    let read = MemoryReadBatchSumchecks::new(
        layout,
        r_bit.clone(),
        router_cycles.clone(),
        public_io()?,
        tags.point(PointSource::OutputCheckInput, pass),
    )
    .map_err(debug_error("MemoryReadBatchSumchecks::new"))?;
    let read_cycles = tags.point(PointSource::ReadCycles, pass);
    let ram_address = tags.point(PointSource::RamAddress, pass);
    let read_point = [ram_address.as_slice(), &read_cycles].concat();
    let registers_read_checking = member_points!(
        out,
        &read.registers_read_checking,
        RegistersReadChecking,
        &read_point,
        [rs1_ra, rs2_ra, rd_wa, registers_val]
    );
    let ram_read_checking = member_points!(
        out,
        &read.ram_read_checking,
        RamReadChecking,
        &read_point,
        [ram_ra, ram_val]
    );
    let output_check = read
        .ram_output_check
        .as_ref()
        .ok_or("memory.read has no ramOutputCheck")?;
    let ram_output_check =
        member_points!(out, output_check, RamOutputCheck, &read_point, [ram_final]);
    let zero = F128::zero();
    let read_output = Output {
        log_K_ram: layout.log_K_ram(),
        claims: MemoryReadBatchOutputClaims::from_wire(&ReadCheckingValues {
            rs1_ra: zero,
            rs2_ra: zero,
            rd_wa: zero,
            registers_val: zero,
            ram_ra: zero,
            ram_val: zero,
            ram_final: None,
            pair: None,
            ports: Default::default(),
        }),
        points: MemoryReadBatchOutputPoints {
            registers_read_checking,
            ram_read_checking,
            ram_output_check: Some(ram_output_check),
        },
        ports: Default::default(),
        protection_weight: zero,
    };
    // The uncommitted image uses the same point as the public RAM boundary.
    let image_point = read_output
        .final_point()
        .map_err(debug_error("Output::final_point"))?;
    record_point(&mut out, image_opening(), image_point)?;

    let a_reg = read_output
        .a_reg(layout.configuration())
        .map_err(debug_error("Output::a_reg"))?;
    let a_ram = read_output.a_ram().map_err(debug_error("Output::a_ram"))?;
    let r_4 = read_output.r_4().map_err(debug_error("Output::r_4"))?;
    let registers_value = RegistersValEvaluation::new(
        layout.configuration(),
        a_reg.to_vec(),
        r_bit.clone(),
        r_4.to_vec(),
    )
    .map_err(debug_error("RegistersValEvaluation::new"))?;
    let ram_value = RamValEvaluation::new(a_ram.to_vec(), r_bit, r_4.to_vec(), zero)
        .map_err(debug_error("RamValEvaluation::new"))?
        .with_protection_weight(zero);
    let value_cycles = tags.point(PointSource::ValueCycles, pass);
    let _ = member_points!(
        out,
        &registers_value,
        RegistersValEvaluation,
        &value_cycles,
        [rd_wa, store, inc]
    );
    let _ = member_points!(
        out,
        &ram_value,
        RamValEvaluation,
        &value_cycles,
        [ram_ra, store, inc, port_wa]
    );

    let bytecode = MemoryBytecodeBatchSumchecks::for_geometry(t, layout)
        .map_err(debug_error("MemoryBytecodeBatchSumchecks::for_geometry"))?;
    let bytecode_address = tags.point(PointSource::BytecodeAddress, pass);
    let _ = member_points!(
        out,
        &bytecode.bytecode_read_address,
        BytecodeReadAddress,
        &bytecode_address,
        [address_claim, columns]
    );

    let bytecode_read_cycle = BytecodeReadCycle::new(
        layout,
        [zero; 5],
        bytecode_address.clone(),
        router_cycles.clone(),
        r_4.to_vec(),
        value_cycles.clone(),
    )
    .map_err(debug_error("BytecodeReadCycle::new"))?;
    let ram_ra_product =
        RamRaProduct::new(layout, a_ram.to_vec(), r_4.to_vec(), value_cycles.clone())
            .map_err(debug_error("RamRaProduct::new"))?;
    let chunk_mirror = ChunkMirror::new(
        layout,
        &bytecode_address,
        a_ram,
        &slots,
        router_cycles.clone(),
    )
    .map_err(debug_error("ChunkMirror::new"))?;
    let bits_reduction = BitsReduction::new(layout, router_cycles, value_cycles, slots)
        .map_err(debug_error("BitsReduction::new"))?;
    let reduce_cycles = tags.point(PointSource::ReduceCycles, pass);
    let _ = member_points!(
        out,
        &bytecode_read_cycle,
        BytecodeReadCycle,
        &reduce_cycles,
        [chunks, ram_address]
    );
    let _ = member_points!(out, &ram_ra_product, RamRaProduct, &reduce_cycles, [chunks]);
    let _ = member_points!(
        out,
        &bits_reduction,
        BitsReduction,
        &reduce_cycles,
        [columns]
    );
    let _ = member_points!(
        out,
        &chunk_mirror,
        ChunkMirror,
        &reduce_cycles,
        [chunks, flips]
    );
    Ok(out)
}

/// The opening points and wire registrations of the base-path members at trace exponent `t`
/// and committed layout `layout`. Each point uses the member's own binding window.
/// Beyond deriving the projections, the merge costs one lookup per opening per pass and
/// `O(P + log S)` per coordinate for `P` passes and `S` sources.
pub(crate) fn opening_points(t: usize, layout: &Layout) -> Result<OpeningMap, String> {
    let tags = PointTags::new(PointSource::ALL.map(|source| match source {
        PointSource::OuterRows => LANE_ROW_VARIABLES,
        PointSource::Slots => SHORT_VARIABLES,
        PointSource::RamAddress | PointSource::OutputCheckInput => layout.log_K_ram(),
        PointSource::BytecodeAddress => layout.log_K_bytecode(),
        PointSource::OuterInput => LANE_ROW_VARIABLES + t,
        PointSource::OuterCycles
        | PointSource::RouterCycles
        | PointSource::ReadCycles
        | PointSource::ValueCycles
        | PointSource::ReduceCycles => t,
    }));
    let projections = (0..tags.passes())
        .map(|pass| opening_projection(t, layout, &tags, pass))
        .collect::<Result<Vec<_>, _>>()?;
    let (first, rest) = projections
        .split_first()
        .ok_or("no opening point projections")?;
    for projection in rest {
        if projection.wire != first.wire
            || projection.aliases != first.aliases
            || projection.points.keys().ne(first.points.keys())
        {
            return Err("the opening inventory depends on the projection".to_owned());
        }
    }
    let mut points = BTreeMap::new();
    for (id, point) in &first.points {
        let mut projected = vec![point];
        for projection in rest {
            let matching = &projection.points[id];
            if matching.len() != point.len() {
                return Err(format!(
                    "{id:?}: the point length depends on the projection"
                ));
            }
            projected.push(matching);
        }
        let coordinates = (0..point.len())
            .map(|i| {
                tags.decode(projected.iter().map(|p| p[i].to_raw()))
                    .ok_or_else(|| format!("{id:?}: untagged coordinate at index {i}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let _ = points.insert(*id, coordinates);
    }
    for (alias, source) in &first.aliases {
        let point = points
            .get(source)
            .ok_or_else(|| format!("{source:?}: missing alias source"))?;
        if points.get(alias) != Some(point) {
            return Err(format!(
                "{alias:?} and {source:?} have different opening points"
            ));
        }
    }
    Ok(OpeningMap {
        points,
        wire: first.wire.clone(),
        aliases: first.aliases.clone(),
    })
}

/// Constructs a fixed opening ID in constant time.
fn image_opening() -> OpeningId {
    OpeningId::virtual_polynomial(
        VirtualPolynomial::RamInitialImage,
        RelationId::ImageInitEval,
    )
}

/// The point lengths of the sample's openings. After deriving the points, the function reads
/// each length once and builds the dimension map in at most `O(n log n)` for `n` openings.
pub(crate) fn opening_dimensions(t: usize, layout: &Layout) -> Result<Dimensions, String> {
    Ok(opening_points(t, layout)?
        .points
        .into_iter()
        .map(|(id, point)| (id, point.len()))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::{Coordinate, PointSource, PointTags};

    // keep: (b) only issued coordinates and their complements decode across projections.
    #[test]
    fn rejects_unissued_and_mixed_tags() {
        let ordinal = PointTags::BITS_PER_PASS;
        let mut lengths = [0; PointSource::ALL.len()];
        lengths[PointSource::OuterRows as usize] = ordinal;
        lengths[PointSource::OuterCycles as usize] = 1;
        let tags = PointTags::new(lengths);
        let words = |i| (0..tags.passes()).map(move |pass| PointTags::raw(i, pass));
        assert_eq!(
            tags.decode(words(ordinal).map(|raw| raw ^ 1)),
            Some(Coordinate {
                source: PointSource::OuterCycles,
                index: 0,
                complemented: true,
            })
        );
        assert!(tags.decode(words(0).take(1)).is_none());
        assert!(tags.decode(words(ordinal + 1)).is_none());
        let mixed = words(0).zip(words(1)).zip(words(ordinal));
        assert!(tags.decode(mixed.map(|((a, b), c)| a ^ b ^ c)).is_none());
    }
}
