//! Device regions and launch bounds for a checked WHIR commitment.

use std::sync::{Arc, Mutex};

use binary_jolt_arith::BitsRow;
use binary_jolt_pcs::backend::{CheckedCommitShape, OracleBinding};
use binary_jolt_pcs::query::LevelZeroQueryCapacity;
use binary_jolt_verifier::commitment::StaticGeometry;
use binary_jolt_verifier::whir::sample::sample_coordinates;
use jolt_field::{Field, F128};

use super::fold::{FoldBanks, OpenLayout};
use super::levels::{encode_launches, sample_parts, EncodeAt, OpeningPlan};
use super::{
    backend, refuse, ArenaLaunch, Bank, Failure, FoldedWhirError, StaticCache, StaticKey,
    AUX_CODEWORD, AUX_GROUPS, AUX_OPEN, AUX_TREE, CODEWORD, COMMIT_SAMPLES, DIGEST_BYTES, GROUPS,
    LANES, MAX_POSITION_BITS, OOD_SAMPLES, OPEN, ROWS, STATIC_CODEWORD, STATIC_GROUPS, STATIC_OPEN,
    STATIC_ROWS, STATIC_TREE, TREE,
};
use crate::device::budget::OPEN as OPEN_STAGE;
use crate::device::encoding::limbs;
use crate::device::plan::{WhirReadbackOracle, SCRATCH_PARTIALS};
use crate::device::whir::layout::OracleLayout;
use crate::device::ArenaPlan;

/// Whether `plan` holds `shape`'s WHIR regions.
pub fn admits(plan: &ArenaPlan, shape: &CheckedCommitShape) -> bool {
    WhirArena::new(plan, shape).is_ok()
}

/// Whether the trace's level-zero codeword remains live through opening.
pub fn trace_retains_codeword(plan: &ArenaPlan) -> bool {
    plan.regions()
        .iter()
        .any(|(region, _)| region.name == CODEWORD && region.last >= OPEN_STAGE)
}

/// The arena offset at which the plan admits `rows` committed rows.
pub(crate) fn rows_offset(plan: &ArenaPlan, rows: usize) -> Option<u64> {
    let needed = bytes(rows, size_of::<BitsRow>() as u64).ok()?;
    let variable = admits_trace_size(plan, rows);
    plan.regions()
        .iter()
        .find(|(region, _)| {
            region.name == ROWS && (region.bytes == needed || (variable && region.bytes > needed))
        })
        .map(|&(_, offset)| offset)
}

fn admits_trace_size(plan: &ArenaPlan, rows: usize) -> bool {
    rows.is_power_of_two()
        && (plan.allows_smaller_trace() || plan.trace_log_rows.contains(&(rows.ilog2() as usize)))
}

pub(in crate::device) fn commit_sample_bytes(shape: &CheckedCommitShape) -> Option<u64> {
    if shape.plan().commit_samples() == 0 {
        return Some(0);
    }
    let len = 2_u64.checked_shl(shape.plan().geometry().log_rows.try_into().ok()?)?;
    let unbounded = Span {
        offset: 0,
        bytes: u64::MAX,
    };
    let ([_, _, answers], _) = sample_parts(unbounded, len).ok()?;
    answers.checked_add(OOD_SAMPLES as u64 * 16)
}

/// A byte range of the arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Span {
    pub(super) offset: u64,
    pub(super) bytes: u64,
}

impl Span {
    pub(super) fn end(self) -> u64 {
        self.offset + self.bytes
    }

    pub(super) fn holds(self, offset: u64, bytes: u64) -> bool {
        offset >= self.offset
            && offset
                .checked_add(bytes)
                .is_some_and(|end| end <= self.end())
    }
}

#[derive(Clone, Debug)]
pub(super) struct StaticLayout {
    pub(super) geometry: StaticGeometry,
    pub(super) arena: WhirArena,
    pub(super) bases: Vec<u64>,
    pub(super) binding: OracleBinding,
    pub(super) cache: Arc<Mutex<Option<StaticCache>>>,
    pub(super) expected: Option<StaticKey>,
}

impl OpeningPlan {
    pub(in crate::device) fn open_bytes(
        &self,
        shape: &CheckedCommitShape,
    ) -> Result<u64, FoldedWhirError> {
        Ok(OpenLayout::new(shape, 0, self)?.bytes)
    }
}

/// The WHIR regions of an admitted plan, checked against one commit shape.
#[derive(Clone, Debug)]
pub(super) struct WhirArena {
    pub(super) opening: Arc<OpeningPlan>,
    pub(super) static_layout: Option<Box<StaticLayout>>,
    pub(super) entrance: Option<[Span; 2]>,
    pub(super) rows: Span,
    pub(super) codeword: Span,
    pub(super) retain_codeword: bool,
    pub(super) commit_samples: Option<Span>,
    pub(super) tree: Span,
    pub(super) groups: Span,
    /// The three parts of the "WHIR open" region.
    pub(super) open_indices: Span,
    pub(super) open_steps: Span,
    pub(super) open_digests: Span,
    pub(super) open_grind: Span,
    pub(super) banks: FoldBanks,
    pub(super) scratch: Span,
    pub(super) layout: OracleLayout,
    pub(super) row_count: usize,
    pub(super) capacity: LevelZeroQueryCapacity,
    pub(super) readback_oracle: Option<WhirReadbackOracle>,
    pub(super) steps: Vec<u64>,
    pub(super) leaf_words: u64,
}

struct LevelZeroStorage {
    retain_codeword: bool,
    commit_samples: Option<Span>,
    readback_oracle: Option<WhirReadbackOracle>,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct WhirRegions {
    pub(super) rows: Span,
    pub(super) codeword: Span,
    pub(super) tree: Span,
    pub(super) groups: Span,
    pub(super) open: Span,
    pub(super) scratch: Span,
}

pub(super) fn bytes(count: usize, width: u64) -> Result<u64, FoldedWhirError> {
    u64::try_from(count)
        .ok()
        .and_then(|count| count.checked_mul(width))
        .ok_or(FoldedWhirError::Geometry)
}

impl WhirArena {
    pub(super) fn checked_entrance(
        &self,
        binding: Option<&OracleBinding>,
        log: u32,
    ) -> Result<[Span; 2], Failure> {
        if !self
            .static_layout
            .as_ref()
            .is_some_and(|layout| binding.is_some_and(|b| b.is(&layout.binding)))
        {
            return refuse(FoldedWhirError::Binding);
        }
        self.entrance
            .filter(|pair| pair.iter().all(|span| span.bytes == 16_u64 << log))
            .ok_or_else(|| backend(FoldedWhirError::Geometry))
    }

    pub(super) fn new(
        plan: &ArenaPlan,
        shape: &CheckedCommitShape,
    ) -> Result<Self, FoldedWhirError> {
        Self::with_rows(plan, shape, None)
    }

    pub(super) fn with_rows(
        plan: &ArenaPlan,
        shape: &CheckedCommitShape,
        auxiliary_rows: Option<Span>,
    ) -> Result<Self, FoldedWhirError> {
        let commit = shape.plan();
        let auxiliary = auxiliary_rows.is_some();
        let (lanes, leaf_bytes) = (commit.lanes(), commit.leaf_bytes());
        if !lanes.is_power_of_two()
            || lanes > LANES
            || (!auxiliary && lanes != LANES)
            || leaf_bytes != lanes * size_of::<F128>()
        {
            return Err(FoldedWhirError::Layout { lanes, leaf_bytes });
        }
        let row_count = Self::row_count(shape)?;
        let exact = !auxiliary && !admits_trace_size(plan, row_count);
        let region = |name: &'static str, needed: u64, exact: bool| {
            let found = plan
                .regions()
                .iter()
                .find(|(region, _)| region.name == name)
                .map(|&(region, offset)| Span {
                    offset,
                    bytes: region.bytes,
                });
            match found {
                Some(span) if span.bytes == needed || (!exact && span.bytes > needed) => Ok(Span {
                    offset: span.offset,
                    bytes: needed,
                }),
                _ => Err(FoldedWhirError::Region {
                    name,
                    planned: found.map_or(0, |span| span.bytes),
                    needed,
                }),
            }
        };
        let rows = match auxiliary_rows {
            Some(rows) => rows,
            None => region(ROWS, bytes(row_count, 32)?, exact)?,
        };
        let [codeword_name, tree_name, groups_name, open_name] = if auxiliary {
            [AUX_CODEWORD, AUX_TREE, AUX_GROUPS, AUX_OPEN]
        } else {
            [CODEWORD, TREE, GROUPS, OPEN]
        };
        let codeword = region(codeword_name, bytes(shape.codeword_len(), 16)?, exact)?;
        let retain_codeword = auxiliary || trace_retains_codeword(plan);
        let commit_samples = if retain_codeword && !auxiliary && commit.commit_samples() != 0 {
            let needed = commit_sample_bytes(shape).ok_or(FoldedWhirError::Geometry)?;
            Some(region(COMMIT_SAMPLES, needed, exact)?)
        } else {
            None
        };
        let tree = region(tree_name, bytes(shape.node_count(), DIGEST_BYTES)?, exact)?;
        let placement = |shape: &CheckedCommitShape, oracle| {
            plan.whir_openings
                .iter()
                .find(|opening| opening.matches(shape))
                .filter(|opening| {
                    plan.whir_readback_range(oracle).len() as u64 >= opening.replies()
                })
                .cloned()
                .ok_or(FoldedWhirError::Geometry)
        };
        let oracle = if auxiliary {
            WhirReadbackOracle::Auxiliary
        } else {
            WhirReadbackOracle::Trace
        };
        let opening = placement(shape, oracle)?;
        let groups = region(groups_name, opening.groups(), exact)?;
        let parts = OpenLayout::new(shape, 0, &opening)?;
        let open = region(open_name, parts.bytes, false)?;
        let scratch = if auxiliary {
            open
        } else {
            Span {
                offset: 0,
                bytes: SCRATCH_PARTIALS * 16,
            }
        };
        let mut arena = Self::with_regions(
            shape,
            WhirRegions {
                rows,
                codeword,
                tree,
                groups,
                open,
                scratch,
            },
            opening,
            LevelZeroStorage {
                retain_codeword,
                commit_samples,
                readback_oracle: Some(oracle),
            },
        )?;
        if let Some(statics) = arena.opening.static_shape(shape)? {
            let geometry = commit.static_geometry().ok_or(FoldedWhirError::Geometry)?;
            let opening = placement(&statics, WhirReadbackOracle::Static)?;
            let open = region(
                STATIC_OPEN,
                OpenLayout::new(&statics, 0, &opening)?.bytes,
                false,
            )?;
            let regions = WhirRegions {
                rows: region(STATIC_ROWS, bytes(Self::row_count(&statics)?, 32)?, false)?,
                codeword: region(STATIC_CODEWORD, bytes(statics.codeword_len(), 16)?, false)?,
                tree: region(
                    STATIC_TREE,
                    bytes(statics.node_count(), DIGEST_BYTES)?,
                    false,
                )?,
                groups: region(STATIC_GROUPS, opening.groups(), false)?,
                open,
                scratch: open,
            };
            let held = Self::with_regions(
                &statics,
                regions,
                opening,
                LevelZeroStorage {
                    retain_codeword: true,
                    commit_samples: None,
                    readback_oracle: Some(WhirReadbackOracle::Static),
                },
            )?;
            let bases = held
                .layout
                .base_limbs(
                    &statics
                        .layer_bases()
                        .map_err(|_| FoldedWhirError::Geometry)?,
                )
                .map_err(|_| FoldedWhirError::Geometry)?;
            arena.static_layout = Some(Box::new(StaticLayout {
                geometry,
                arena: held,
                bases,
                binding: statics.opening_binding(),
                cache: Arc::default(),
                expected: None,
            }));
        }
        Ok(arena)
    }

    pub(super) fn row_count(shape: &CheckedCommitShape) -> Result<usize, FoldedWhirError> {
        u32::try_from(shape.plan().geometry().log_rows)
            .ok()
            .and_then(|log| 1_usize.checked_shl(log))
            .ok_or(FoldedWhirError::Geometry)
    }

    pub(super) fn placed(
        shape: &CheckedCommitShape,
        regions: WhirRegions,
        opening: Arc<OpeningPlan>,
    ) -> Result<Self, FoldedWhirError> {
        Self::with_regions(
            shape,
            regions,
            opening,
            LevelZeroStorage {
                // Dedicated continuation and advice slots keep their level-0
                // codeword intact and place commit sample scratch in `scratch`.
                retain_codeword: true,
                commit_samples: None,
                readback_oracle: None,
            },
        )
    }

    fn with_regions(
        shape: &CheckedCommitShape,
        regions: WhirRegions,
        opening: Arc<OpeningPlan>,
        storage: LevelZeroStorage,
    ) -> Result<Self, FoldedWhirError> {
        let LevelZeroStorage {
            retain_codeword,
            commit_samples,
            readback_oracle,
        } = storage;
        let WhirRegions {
            rows,
            codeword,
            tree,
            groups,
            open,
            scratch,
        } = regions;
        let commit = shape.plan();
        let layout = OracleLayout::new(commit, shape.codeword_len(), shape.node_count())
            .map_err(|_| FoldedWhirError::Geometry)?;
        let row_count = Self::row_count(shape)?;
        let capacity = shape.query_capacity();
        let parts = OpenLayout::new(shape, open.offset, &opening)?;
        if !open.holds(open.offset, parts.bytes) {
            return Err(FoldedWhirError::Outside {
                offset: open.offset,
                bytes: parts.bytes,
            });
        }
        let part = |from: u64, to: u64| Span {
            offset: open.offset + from,
            bytes: to - from,
        };
        let bases = bytes(
            layout.base_words().map_err(|_| FoldedWhirError::Geometry)?,
            8,
        )?;
        if bases > scratch.bytes {
            return Err(FoldedWhirError::Region {
                name: "reduction scratch",
                planned: scratch.bytes,
                needed: bases,
            });
        }
        if retain_codeword && commit_samples.is_none() && commit.commit_samples() != 0 {
            let _ = sample_parts(scratch, 2 * row_count as u64)?;
        }
        let steps = if retain_codeword {
            Vec::new()
        } else {
            coordinate_steps(layout.logs().0)?
        };
        Ok(Self {
            opening,
            static_layout: None,
            entrance: None,
            rows,
            codeword,
            retain_codeword,
            commit_samples,
            tree,
            groups,
            open_indices: part(0, parts.steps),
            open_steps: part(parts.steps, parts.digests),
            open_digests: part(parts.digests, parts.grind),
            open_grind: part(parts.grind, parts.fold_start),
            banks: parts.banks,
            scratch,
            layout,
            row_count,
            capacity,
            readback_oracle,
            steps,
            leaf_words: commit.leaf_bytes() as u64 / 8,
        })
    }

    fn span(&self, bank: Bank) -> Option<Span> {
        Some(match bank {
            Bank::Rows => self.rows,
            Bank::Codeword => self.codeword,
            Bank::CommitSamples => self.commit_samples?,
            Bank::Tree => self.tree,
            Bank::Groups => self.groups,
            Bank::OpenIndices => self.open_indices,
            Bank::OpenSteps => self.open_steps,
            Bank::OpenDigests => self.open_digests,
            Bank::OpenGrind => self.open_grind,
            Bank::OpenTables => self.banks.tables,
            Bank::OpenFold => self.banks.fold,
            Bank::StaticMessage => self.entrance?[0],
            Bank::StaticWeight => self.entrance?[1],
            Bank::OpenAffine => self.banks.affine,
            Bank::Scratch => self.scratch,
        })
    }

    /// Refuses a launch with an argument outside the region assigned to it, or
    /// with overlapping ranges where its kernel needs distinct banks.
    pub(super) fn admit(&self, launches: &[ArenaLaunch]) -> Result<(), FoldedWhirError> {
        self.admit_in(launches, |bank| bank)
    }

    /// [`Self::admit`] with each argument's region assigned through `map`.
    pub(super) fn admit_in(
        &self,
        launches: &[ArenaLaunch],
        map: impl Fn(Bank) -> Bank,
    ) -> Result<(), FoldedWhirError> {
        let message_log = self.layout.logs().0;
        for launch in launches {
            let spans = launch.spans(message_log);
            for &(bank, offset, bytes) in &spans {
                if !self
                    .span(map(bank))
                    .is_some_and(|span| span.holds(offset, bytes))
                {
                    return Err(FoldedWhirError::Outside { offset, bytes });
                }
            }
            if !launch.disjoint() {
                continue;
            }
            let ranges = spans.iter().filter(|span| span.2 != 0);
            for (index, &(_, offset, bytes)) in ranges.clone().enumerate() {
                if ranges
                    .clone()
                    .skip(index + 1)
                    .any(|&(_, other, len)| offset < other + len && other < offset + bytes)
                {
                    return Err(FoldedWhirError::Overlap { offset });
                }
            }
        }
        Ok(())
    }

    /// The transform passes from the resident rows into the codeword, then the tree.
    pub(super) fn encoding(&self) -> Result<Vec<ArenaLaunch>, FoldedWhirError> {
        let at = EncodeAt {
            message: self.rows.offset,
            codeword: self.codeword.offset,
            tree: self.tree.offset,
            bases: self.scratch.offset,
            leaf_words: self.leaf_words,
        };
        encode_launches(&self.layout, &at, self.layout.forward_passes())
    }
}

/// `κ_l` for `l + 1 < position_bits` as limb pairs: `Ŵ_{l+1}(β_{l+1}) = 1`, so
/// `κ_l = 1/(Ŵ_l(β_{l+1})^2 + Ŵ_l(β_{l+1}))` with `β_i = 2^i`.
fn coordinate_steps(position_bits: u32) -> Result<Vec<u64>, FoldedWhirError> {
    if !(1..=MAX_POSITION_BITS).contains(&position_bits) {
        return Err(FoldedWhirError::Geometry);
    }
    let mut words = Vec::new();
    let mut coordinates = [F128::from_raw(0); MAX_POSITION_BITS as usize];
    for level in 1..position_bits as usize {
        let ys = &mut coordinates[..level];
        sample_coordinates(F128::from_raw(1 << level), ys);
        let y = ys[level - 1];
        let step = (y * y + y).inverse().ok_or(FoldedWhirError::Geometry)?;
        words.extend(limbs(step));
    }
    Ok(words)
}
