//! The family member of `reduce.cycles` and the `open.columns` continuation.
//!
//! Reads compile into 64-column banks on individual trace sheets, with public coefficients
//! and factored row equalities. The continuation runs on the `W_C` entries of `Ψ`
//! and `A = Bits(r_6, ·)` and ends at the single trace claim.

use crate::bitz::front::shape;
use crate::error::BinaryJoltProverError;
use crate::recorder::{ClaimRecorder, StreamRecorder};
use crate::stages::hosted::device::{FamilyBankRecipe, FamilyBankSpec, HostedDeviceSpec};
use crate::stages::hosted::HostedProver;
use binary_jolt_arith::{BitsRow, SHEET_COLUMNS};
use binary_jolt_kernels::column_pass::ColumnPassPlan;
use binary_jolt_kernels::BinaryJoltKernelError;
use binary_jolt_transcript::schedule::Output as Wire;
use binary_jolt_verifier::points::{eq_index, equality_table, PointsError};
use binary_jolt_verifier::stages::reduce::cycles::columns::{
    ColumnsClaim, ColumnsProof, COLUMNS_DEGREE,
};
use binary_jolt_verifier::stages::reduce::cycles::family::FamilyMember;
#[cfg(any(test, feature = "test-utils"))]
use binary_jolt_verifier::stages::reduce::cycles::family::TensorClaim;
#[cfg(any(test, feature = "test-utils"))]
use jolt_field::One;
use jolt_field::{Accumulator, F128Accumulator, Zero, F128};
use jolt_kernels::KernelError;
use jolt_poly::UnivariatePoly;
use jolt_prover::ProverError;
use jolt_sumcheck::{ProveRounds, SumcheckError};
use jolt_transcript::{FieldTranscript, ProverTranscript};
use rayon::prelude::*;
use std::sync::{Arc, OnceLock};
use tracing::field::Empty;

mod banks;
mod columns;
mod materialize;
mod read;
mod sources;

use banks::{bank_recipes, device_recipes, BankRecipe, ContractedBank, SiblingCache};
use columns::check_column_inputs;
#[cfg(test)]
use read::CompiledRead;
use read::{group_banks, BankGeometry, ProjectionPrefix, SourceRestriction, SourceSchedule};
use sources::{SourceDiscovery, TileBucketScratch, WordSource};
use std::collections::HashMap;

#[cfg(any(test, feature = "test-utils"))]
fn bit(rows: &[BitsRow], row: usize, column: usize) -> F128 {
    let set = rows
        .get(row)
        .is_some_and(|words| words[column / 64] >> (column % 64) & 1 == 1);
    if set {
        F128::one()
    } else {
        F128::zero()
    }
}

fn sumcheck(error: SumcheckError<F128>) -> BinaryJoltProverError {
    ProverError::from(error).into()
}

fn table_rows(member: &FamilyMember) -> usize {
    1 << (member.log_t() + member.log_committed_sheets())
}

fn check_rows(member: &FamilyMember, rows: &[BitsRow]) -> Result<(), BinaryJoltProverError> {
    if rows.len() != table_rows(member) {
        return Err(BinaryJoltProverError::RowCount {
            bits: rows.len(),
            words: rows.len(),
            expected: table_rows(member),
        });
    }
    Ok(())
}

/// The tensor claim's value `Σ_x ω(x) f(x)` on the committed table, by enumeration.
#[cfg(any(test, feature = "test-utils"))]
pub fn evaluate(claim: &TensorClaim, rows: &[BitsRow]) -> F128 {
    claim
        .reads
        .iter()
        .map(|read| {
            (0..1u64 << read.variables())
                .map(|x| {
                    let (column, row) = read.rect.cell(x);
                    read.lifted_at_cell(column, row) * bit(rows, row as usize, column)
                })
                .sum::<F128>()
        })
        .sum()
}

/// `A(z) = Bits(point, z)` for every committed column `z = sheet·256 + column`.
#[cfg(any(test, feature = "test-utils"))]
pub fn column_values(
    rows: &[BitsRow],
    log_committed_sheets: usize,
    point: &[F128],
) -> Result<Vec<F128>, BinaryJoltProverError> {
    let shift = u32::try_from(point.len()).map_err(|_| PointsError::Dimension {
        expected: usize::BITS as usize - 1,
        actual: point.len(),
    })?;
    let cycles = 1usize.checked_shl(shift).ok_or(PointsError::Dimension {
        expected: usize::BITS as usize - 1,
        actual: point.len(),
    })?;
    let expected = point
        .len()
        .checked_add(log_committed_sheets)
        .and_then(|total| u32::try_from(total).ok())
        .and_then(|total| 1usize.checked_shl(total))
        .ok_or(BinaryJoltProverError::RowCount {
            bits: rows.len(),
            words: rows.len(),
            expected: usize::MAX,
        })?;
    if rows.len() != expected {
        return Err(BinaryJoltProverError::RowCount {
            bits: rows.len(),
            words: rows.len(),
            expected,
        });
    }
    columns_at_point(rows, cycles, point)
}

fn columns_at_point(
    rows: &[BitsRow],
    cycles: usize,
    point: &[F128],
) -> Result<Vec<F128>, BinaryJoltProverError> {
    let plan = ColumnPassPlan::new(cycles, point).map_err(BinaryJoltKernelError::from)?;
    let mut values = Vec::with_capacity(SHEET_COLUMNS * (rows.len() / cycles));
    for sheet_rows in rows.chunks_exact(cycles) {
        values.extend(
            plan.evaluate(sheet_rows)
                .map_err(BinaryJoltKernelError::from)?,
        );
    }
    Ok(values)
}

/// The family member's prover over the committed table, hosted by `reduce.cycles`.
pub struct FamilyProver {
    degrees: Vec<usize>,
    claim: F128,
    state: FamilyState,
    rows: Option<Arc<[BitsRow]>>,
}

type Groups = Vec<(SourceSchedule, Vec<BankRecipe>)>;

struct Drawn {
    member: FamilyMember,
    geometry: BankGeometry,
    recipes: Vec<FamilyBankRecipe>,
    reference: OnceLock<Result<Groups, BinaryJoltProverError>>,
}

impl Drawn {
    fn dense(&self) -> Result<Groups, BinaryJoltProverError> {
        Ok(group_banks(
            bank_recipes(&self.member, self.geometry)?,
            self.member.log_t(),
            false,
        )
        .collect())
    }
}

enum FamilyState {
    Drawn(Box<Drawn>),
    // The device reads resident rows directly. Only CPU rounds need discovery and contraction.
    Deferred(Groups),
    Cpu(FamilyCpu),
    Failed,
}

#[derive(Default)]
struct FamilyCpu {
    banks: Vec<ContractedBank>,
    sources: Vec<SourceRestriction>,
    bound: Vec<F128>,
}

impl FamilyProver {
    /// Restricts the member to the columns its claims reach, with analytic weights.
    pub fn new(member: &FamilyMember, rows: &[BitsRow]) -> Result<Self, BinaryJoltProverError> {
        check_rows(member, rows)?;
        let mut prover = Self::defer(
            member.degrees(),
            member.input_claim(),
            bank_recipes(member, BankGeometry::FoldBoolean)?,
            Arc::from(rows),
        );
        let _ = prover.state.cpu(
            prover.rows.as_deref().ok_or_else(shape)?,
            prover.degrees.len(),
        )?;
        Ok(prover)
    }

    /// Keeps the drawn member and checked reads until the backend chooses a producer.
    pub fn new_shared(
        member: &FamilyMember,
        rows: Arc<[BitsRow]>,
        m_only: bool,
    ) -> Result<Self, BinaryJoltProverError> {
        let _span = tracing::info_span!("mext.reduce_cycles.setup").entered();
        check_rows(member, &rows)?;
        let geometry = if m_only {
            BankGeometry::MOnly
        } else {
            BankGeometry::Device
        };
        let recipes = device_recipes(member, geometry)?;
        Ok(Self {
            degrees: member.degrees(),
            claim: member.input_claim(),
            state: FamilyState::Drawn(Box::new(Drawn {
                member: member.clone(),
                geometry,
                recipes,
                reference: OnceLock::new(),
            })),
            rows: Some(rows),
        })
    }

    /// Keeps the drawn member and device bank recipes without host committed rows.
    /// CPU sumcheck fallback fails closed; the device `reduce.cycles` stage reads
    /// committed rows directly from its resident table.
    pub fn new_resident(
        member: &FamilyMember,
        m_only: bool,
    ) -> Result<Self, BinaryJoltProverError> {
        let _span = tracing::info_span!("mext.reduce_cycles.setup.resident").entered();
        let geometry = if m_only {
            BankGeometry::MOnly
        } else {
            BankGeometry::Device
        };
        let recipes = device_recipes(member, geometry)?;
        Ok(Self {
            degrees: member.degrees(),
            claim: member.input_claim(),
            state: FamilyState::Drawn(Box::new(Drawn {
                member: member.clone(),
                geometry,
                recipes,
                reference: OnceLock::new(),
            })),
            rows: None,
        })
    }

    #[cfg(test)]
    fn from_recipes(
        degrees: Vec<usize>,
        claim: F128,
        recipes: Vec<BankRecipe>,
        rows: Arc<[BitsRow]>,
    ) -> Result<Self, BinaryJoltProverError> {
        let mut prover = Self::defer(degrees, claim, recipes, rows);
        let _ = prover.state.cpu(
            prover.rows.as_deref().ok_or_else(shape)?,
            prover.degrees.len(),
        )?;
        Ok(prover)
    }

    fn defer(
        degrees: Vec<usize>,
        claim: F128,
        recipes: Vec<BankRecipe>,
        rows: Arc<[BitsRow]>,
    ) -> Self {
        let state = FamilyState::Deferred(group_banks(recipes, degrees.len(), false).collect());
        Self {
            degrees,
            claim,
            state,
            rows: Some(rows),
        }
    }
}

impl FamilyState {
    fn cpu(
        &mut self,
        rows: &[BitsRow],
        log_t: usize,
    ) -> Result<&mut FamilyCpu, BinaryJoltProverError> {
        if let Self::Drawn(drawn) = self {
            let groups = match drawn.reference.take() {
                Some(result) => result?,
                None => drawn.dense()?,
            };
            *self = Self::Deferred(groups);
        }
        if let Self::Deferred(groups) = self {
            let groups = std::mem::take(groups);
            *self = Self::Failed;
            *self = Self::Cpu(FamilyCpu::new(groups, rows, log_t)?);
        }
        match self {
            Self::Cpu(cpu) => Ok(cpu),
            _ => Err(sumcheck(SumcheckError::backend(
                KernelError::<F128>::InvariantViolation {
                    reason: "family CPU source preparation failed",
                },
            ))),
        }
    }
}

impl FamilyCpu {
    fn new(
        groups: Vec<(SourceSchedule, Vec<BankRecipe>)>,
        rows: &[BitsRow],
        log_t: usize,
    ) -> Result<Self, BinaryJoltProverError> {
        let _banks = tracing::info_span!(
            "mext.reduce_cycles.setup.banks",
            banks = groups.iter().map(|(_, banks)| banks.len()).sum::<usize>(),
            hull_rows = groups
                .iter()
                .flat_map(|(_, banks)| banks)
                .map(|bank| 1usize << bank.rect.log_rows)
                .sum::<usize>(),
        )
        .entered();
        let mut banks = Vec::new();
        let mut sources = Vec::new();
        for (schedule, recipes) in groups {
            let SourceSchedule {
                key,
                first_collapse,
                max_slots,
                cut,
            } = schedule;
            let source_span = tracing::info_span!(
                "mext.reduce_cycles.source",
                sheet = key.sheet,
                word = key.word,
                cut,
                first_collapse,
                max_slots,
                early_sibling_word_bound = 1usize << cut,
                discovery_words = Empty,
            )
            .entered();
            let sheet_start = key.sheet << log_t;
            let sheet_rows = &rows[sheet_start..sheet_start + (1 << log_t)];
            let mut discovery = SourceDiscovery::default();
            let restriction = SourceRestriction::new(schedule, &recipes, log_t);
            let patterns = discovery.discover_all(sheet_rows, sheet_start, key.word, &recipes);
            let source_index = sources.len();
            let built: Vec<ContractedBank> = recipes
                .into_par_iter()
                .zip(patterns.into_par_iter())
                .map(|(recipe, pattern)| {
                    let source = WordSource {
                        sheet_start,
                        word: key.word,
                        log_t,
                        regions: [pattern],
                    };
                    recipe.finish(rows, source_index, source)
                })
                .collect::<Result<_, _>>()?;
            banks.extend(built);
            let _ = source_span.record("discovery_words", discovery.discovery_words());
            sources.push(restriction);
        }
        Ok(Self {
            banks,
            sources,
            bound: Vec::new(),
        })
    }

    fn bind_sources(&mut self, challenge: F128) {
        let _span =
            tracing::info_span!("mext.reduce_cycles.bind", round = self.bound.len()).entered();
        self.bound.push(challenge);
        self.sources
            .par_iter_mut()
            .for_each(|source| source.bind(challenge));
    }
}

/// The coefficients of `Σ_k (P_0 + t ΔP)(A_0 + t ΔA)` over pairs of the lowest variable.
fn quadratic<'a>(pairs: impl Iterator<Item = (&'a [F128], &'a [F128])>) -> UnivariatePoly<F128> {
    let mut acc = [F128Accumulator::default(); COLUMNS_DEGREE + 1];
    for (left, right) in pairs {
        for (&[p0, p1], &[a0, a1]) in left.as_chunks::<2>().0.iter().zip(right.as_chunks::<2>().0) {
            acc[0].fmadd(p0, a0);
            acc[1].fmadd(p1, a1);
            acc[2].fmadd(p0 + p1, a0 + a1);
        }
    }
    let c0 = acc[0].reduce();
    let at_one = acc[1].reduce();
    let c2 = acc[2].reduce();
    UnivariatePoly::new(vec![c0, c0 + at_one + c2, c2])
}
impl ProveRounds<F128> for FamilyProver {
    fn num_rounds(&self) -> usize {
        self.degrees.len()
    }
    fn prove_round(
        &mut self,
        bind: Option<F128>,
        _round: usize,
        _previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let _span = tracing::info_span!("mext.reduce_cycles.round").entered();
        let rows = self
            .rows
            .as_deref()
            .ok_or_else(|| SumcheckError::backend(shape()))?;
        let log_t = self.degrees.len();
        let cpu = self
            .state
            .cpu(rows, log_t)
            .map_err(SumcheckError::backend)?;
        if let Some(challenge) = bind {
            cpu.bind_sources(challenge);
        }
        let _coefficients = tracing::info_span!("mext.reduce_cycles.coefficients").entered();
        let round = cpu.bound.len();
        let needs_prefix = cpu.sources.iter().any(|source| {
            let schedule = &source.schedule;
            round >= schedule.first_collapse && round <= schedule.cut
        });
        let prefix = needs_prefix
            .then(|| ProjectionPrefix::new(&cpu.bound))
            .transpose()
            .map_err(SumcheckError::backend)?;
        let mut sibling_cache: Option<SiblingCache> = None;
        if let Some(prefix) = &prefix {
            cpu.sources
                .par_iter_mut()
                .filter(|source| source.schedule.cut == round)
                .try_for_each(|source| source.prepare(rows, prefix, log_t))
                .map_err(SumcheckError::backend)?;
            let mut masks: HashMap<(usize, usize), u64> = HashMap::new();
            for bank in &cpu.banks {
                let cut = cpu.sources[bank.source_index].schedule.cut;
                if let Some((source_index, sibling, mask)) = bank.pending_sibling(round, bind, cut)
                {
                    *masks.entry((source_index, sibling)).or_insert(0) |= mask;
                }
            }
            if !masks.is_empty() {
                let requests: Vec<((usize, usize), u64)> = masks.into_iter().collect();
                let entries: Vec<((usize, usize), [F128; 64])> = requests
                    .into_par_iter()
                    .map_init(TileBucketScratch::default, |scratch, ((src, sib), mask)| {
                        let values = cpu.sources[src].sibling_values_masked(
                            scratch, rows, log_t, prefix, round, sib, mask,
                        )?;
                        Ok::<_, SumcheckError<F128>>(((src, sib), values))
                    })
                    .collect::<Result<_, _>>()?;
                sibling_cache = Some(entries.into_iter().collect());
            }
        }
        let siblings = sibling_cache.as_ref();
        let (coefficients, retired) = cpu
            .banks
            .par_iter_mut()
            .try_fold(
                || ([F128::zero(); COLUMNS_DEGREE + 1], Vec::new()),
                |(mut acc, mut retired), bank| {
                    let part = bank.bind_and_coefficients(
                        bind,
                        rows,
                        &cpu.bound,
                        &cpu.sources[bank.source_index],
                        prefix.as_ref(),
                        siblings,
                        &mut retired,
                    )?;
                    for (dst, src) in acc.iter_mut().zip(part) {
                        *dst += src;
                    }
                    Ok::<_, SumcheckError<F128>>((acc, retired))
                },
            )
            .try_reduce(
                || ([F128::zero(); COLUMNS_DEGREE + 1], Vec::new()),
                |(left, mut l_ret), (right, mut r_ret)| {
                    l_ret.append(&mut r_ret);
                    Ok((std::array::from_fn(|i| left[i] + right[i]), l_ret))
                },
            )?;
        if !retired.is_empty() {
            let retired_cap: usize = retired.iter().map(|i| i.values.capacity()).sum();
            if retired_cap >= 65_536 {
                let _ = std::thread::spawn(move || drop(retired));
            }
        }
        Ok(UnivariatePoly::new(coefficients.to_vec()))
    }

    fn finish_rounds(&mut self, _bind: F128) -> Result<(), SumcheckError<F128>> {
        let _span = tracing::info_span!("mext.reduce_cycles.finish").entered();
        // The closure evaluates the original table at r_6.
        self.state = FamilyState::Cpu(FamilyCpu::default());
        Ok(())
    }
}

/// The packed committed rows (or `None` when device-resident) and read-only bank recipes at batch entry.
pub struct FamilyReductionSpec<'a> {
    pub rows: Option<&'a [BitsRow]>,
    state: &'a FamilyState,
    log_t: usize,
}

fn deferred_bank_views(
    groups: &[(SourceSchedule, Vec<BankRecipe>)],
    log_t: usize,
) -> impl Iterator<Item = FamilyBankSpec<'_>> {
    groups
        .iter()
        .enumerate()
        .flat_map(move |(source, (_, banks))| {
            banks
                .iter()
                .map(move |bank| bank.device_view(source, log_t))
        })
}

/// Compiles the device bank geometry without allocating the committed rows.
#[cfg(feature = "test-utils")]
pub fn with_device_bank_geometry<R>(
    member: &FamilyMember,
    visit: impl FnOnce(Vec<FamilyBankSpec<'_>>) -> R,
) -> Result<R, BinaryJoltProverError> {
    let log_t = member.log_t();
    let recipes = bank_recipes(member, BankGeometry::Device)?;
    let groups = group_banks(recipes, log_t, false).collect::<Vec<_>>();
    Ok(visit(deferred_bank_views(&groups, log_t).collect()))
}

/// Compiles the packed device bank recipes without allocating the committed rows.
pub fn device_bank_recipes(
    member: &FamilyMember,
) -> Result<Vec<FamilyBankRecipe>, BinaryJoltProverError> {
    device_recipes(member, BankGeometry::Device)
}

/// Compiles the reachable M-only banks for a single proof or a continuation cut without committed rows.
pub fn with_advised_m_device_bank_geometry<R>(
    member: &FamilyMember,
    visit: impl FnOnce(Vec<FamilyBankSpec<'_>>) -> R,
) -> Result<R, BinaryJoltProverError> {
    let log_t = member.log_t();
    // Weight cancellation can remove banks at runtime, so keep zero recipes in the plan.
    let groups =
        group_banks(bank_recipes(member, BankGeometry::MOnly)?, log_t, true).collect::<Vec<_>>();
    Ok(visit(deferred_bank_views(&groups, log_t).collect()))
}

impl<'a> FamilyReductionSpec<'a> {
    /// Available only before the first CPU round. The read indices refer to this member.
    pub fn recipes(&self) -> Option<(&'a FamilyMember, &'a [FamilyBankRecipe])> {
        match self.state {
            FamilyState::Drawn(drawn) => Some((&drawn.member, &drawn.recipes)),
            _ => None,
        }
    }

    pub fn banks(&self) -> impl ExactSizeIterator<Item = FamilyBankSpec<'_>> {
        let views: Vec<_> = match self.state {
            FamilyState::Drawn(drawn) => drawn
                .reference
                .get_or_init(|| drawn.dense())
                .iter()
                .flat_map(|groups| deferred_bank_views(groups, self.log_t))
                .collect(),
            FamilyState::Deferred(groups) => deferred_bank_views(groups, self.log_t).collect(),
            FamilyState::Cpu(cpu) => cpu.banks.iter().map(ContractedBank::device_view).collect(),
            FamilyState::Failed => Vec::new(),
        };
        views.into_iter()
    }
}

impl HostedProver for FamilyProver {
    fn absorbs_input(&self) -> bool {
        false
    }

    fn device_spec(&self) -> Option<HostedDeviceSpec<'_>> {
        if matches!(self.state, FamilyState::Failed) {
            return None;
        }
        Some(HostedDeviceSpec::FamilyReduction(FamilyReductionSpec {
            rows: self.rows.as_deref(),
            state: &self.state,
            log_t: self.degrees.len(),
        }))
    }

    fn degrees(&self) -> &[usize] {
        &self.degrees
    }

    fn input_claim(&self) -> F128 {
        self.claim
    }

    /// The member sends nothing: its terminal reads the trace column vector `C`.
    fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
        Ok(Vec::new())
    }
}

/// Proves `open.columns` at the family endpoint `point = r_6`, after `C` is absorbed.
/// `coefficient` is the member's weight `c_F·λ` in its host batch and `residual` the `u`
/// the verifier will derive, `c_F·λ·Σ_z Ω(r_6, z) A(z)` for an honest prover. Mirrors the verifier's transcript order: the tag, every `δ_y`, the input `h`, the
/// batching draw, each round message with its nonce and challenge, then the partials.
pub fn prove_columns<T: FieldTranscript<F128> + ProverTranscript>(
    member: &FamilyMember,
    rows: &[BitsRow],
    point: &[F128],
    columns: &[F128],
    coefficient: F128,
    residual: F128,
    transcript: &mut T,
) -> Result<(ColumnsProof, ColumnsClaim), BinaryJoltProverError> {
    let values = opening_column_values(member, rows, point, columns)?;
    let (rounds, claim) = columns::prove_column_values(
        member,
        point,
        columns,
        values,
        coefficient,
        residual,
        (transcript, ClaimRecorder::default()),
    )?;
    Ok((
        ColumnsProof {
            rounds,
            partials: claim.partials,
        },
        claim,
    ))
}

/// The mixing input is derived. Send only the scheduled rounds and partials.
pub fn prove_columns_stream<T: FieldTranscript<F128> + ProverTranscript>(
    member: &FamilyMember,
    rows: &[BitsRow],
    point: &[F128],
    columns: &[F128],
    coefficient: F128,
    residual: F128,
    (transcript, wire): (&mut T, &mut Wire),
) -> Result<ColumnsClaim, BinaryJoltProverError> {
    let values = opening_column_values(member, rows, point, columns)?;
    prove_column_values_stream(
        member,
        point,
        columns,
        values,
        coefficient,
        residual,
        (transcript, wire),
    )
}

pub fn prove_column_values_stream<T: FieldTranscript<F128> + ProverTranscript>(
    member: &FamilyMember,
    point: &[F128],
    columns: &[F128],
    values: Vec<F128>,
    coefficient: F128,
    residual: F128,
    (transcript, wire): (&mut T, &mut Wire),
) -> Result<ColumnsClaim, BinaryJoltProverError> {
    check_column_inputs(member, point, columns)?;
    let recorder = StreamRecorder::new(wire, "open.columns");
    let (_, claim) = columns::prove_column_values(
        member,
        point,
        columns,
        values,
        coefficient,
        residual,
        (transcript, recorder),
    )?;
    Ok(claim)
}

fn opening_column_values(
    member: &FamilyMember,
    rows: &[BitsRow],
    point: &[F128],
    columns: &[F128],
) -> Result<Vec<F128>, BinaryJoltProverError> {
    check_rows(member, rows)?;
    check_column_inputs(member, point, columns)?;
    let trace_sheets = columns.len() / SHEET_COLUMNS;
    let cycles = rows.len() >> member.log_committed_sheets();
    let mut values = columns.to_vec();
    let extra_rows = &rows[trace_sheets * cycles..];
    if !extra_rows.is_empty() {
        values.extend(columns_at_point(extra_rows, cycles, point)?);
    }
    Ok(values)
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "algebraic checks fail by assertion")]
mod tests;
