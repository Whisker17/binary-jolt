//! Exact placement for the last accepted prefix of one cut.

#[cfg(test)]
use std::error::Error;
use std::time::{Duration, Instant};

#[cfg(test)]
use binary_jolt_arith::integer::placement::RecordPlacement;
#[cfg(test)]
use binary_jolt_verifier::admission::descriptor::JointAdmission;

use super::{
    BitsCommitmentScheme, ChunkCensus, ChunkingError, FamilyDescriptor, JointBudget, Layout,
    Projection, RecordBudget, RecordType, Role, VerifierPreprocessing,
};
use binary_jolt_arith::FamilyKind;

#[derive(Default)]
struct Changes {
    header: bool,
    native: bool,
}

struct Accepted {
    base: Layout,
    counts: ChunkCensus,
    exponents: Vec<u8>,
    native: FamilyDescriptor,
    #[cfg(test)]
    fits: Vec<(Role, JointAdmission)>,
}

#[derive(Default)]
pub(in crate::continuation) struct CutPlacement {
    origin: Option<usize>,
    attempted: bool,
    accepted: Option<Accepted>,
    pending: [u128; 2],
}

#[derive(Default, Clone, Debug)]
pub struct PlacementWork {
    pub full: u64,
    pub full_time: Duration,
    pub fallbacks: u64,
    pub native_refits: u64,
    pub joint_refits: u64,
    pub native_time: Duration,
    pub joint_time: Duration,
}

impl CutPlacement {
    pub(in crate::continuation) fn reset(&mut self, index: usize) {
        self.pending = [0; 2];
        self.accepted = None;
        if self.origin.replace(index) != Some(index) {
            self.attempted = false;
        }
    }

    pub(in crate::continuation) fn touch(&mut self, domain: u8) {
        let i = usize::from(domain);
        self.pending[i / 128] |= 1_u128 << (i % 128);
    }

    pub(in crate::continuation) fn admits<S: BitsCommitmentScheme>(
        &mut self,
        joint: &JointBudget,
        verifier: &VerifierPreprocessing<S>,
        budget: &RecordBudget,
        added: &[u64],
        ram: Option<u8>,
        work: &mut PlacementWork,
    ) -> Result<bool, ChunkingError> {
        let pending = std::mem::take(&mut self.pending);
        let view = budget.project_segment(added)?.reserved();
        let update = self.accepted.as_mut().and_then(|old| {
            if ram.map(usize::from) != Some(old.base.log_K_ram()) {
                return None;
            }
            let changes = old.counts.update(&view, budget, pending)?;
            Some((old, changes))
        });
        let counts = match &update {
            Some((old, _)) => old.counts,
            None => view.census()?,
        };
        if counts.needs_entries() {
            self.accepted = None;
            work.full += 1;
            work.fallbacks += u64::from(self.attempted);
            self.attempted = true;
            return Ok(joint.admitted_ram(verifier, &counts, ram).is_some());
        }
        let retry = if let Some((old, changes)) = update {
            if Self::refit(joint, verifier, old, changes, work).is_none() {
                self.accepted = None;
                ram.and_then(|x| x.checked_add(1))
            } else {
                None
            }
        } else {
            self.accepted = None;
            ram
        };
        if retry.is_some() {
            self.accepted = Self::seed(joint, verifier, retry, &counts, work, &mut self.attempted);
        }
        #[cfg(test)]
        RecordPlacement::with_selection_cache(false, || -> Result<(), ChunkingError> {
            let counts = budget.census_with_segment(added)?;
            let chosen = joint.admitted_ram(verifier, &counts, ram);
            assert_eq!(
                self.accepted.as_ref().map(|state| state.base.log_K_ram()),
                chosen.map(usize::from)
            );
            if let Some(state) = &self.accepted {
                assert!(state.compare(joint, verifier, chosen, &counts).is_ok());
            }
            Ok(())
        })?;
        Ok(self.accepted.is_some())
    }

    fn seed<S: BitsCommitmentScheme>(
        joint: &JointBudget,
        verifier: &VerifierPreprocessing<S>,
        ram: Option<u8>,
        counts: &ChunkCensus,
        work: &mut PlacementWork,
        attempted: &mut bool,
    ) -> Option<Accepted> {
        #[cfg(test)]
        if !joint.permits(counts) {
            return None;
        }
        let mut choices = joint.choices(ram).peekable();
        let _ = choices.peek()?;
        let exponents = counts.exponents(&verifier.program().metadata().families);
        let mut state = choices.find_map(|x| {
            work.full += 1;
            work.fallbacks += u64::from(*attempted);
            *attempted = true;
            let (base, native) = work.native(|| {
                let base = JointBudget::base_layout(verifier, x)?;
                let native = joint.native_on(verifier, &base, &exponents)?;
                Some((base, native))
            })?;
            let mut state = Accepted {
                base,
                counts: *counts,
                exponents: Vec::new(),
                native,
                #[cfg(test)]
                fits: Vec::new(),
            };
            for &role in joint.roles {
                state.check(joint, verifier, role, work)?;
            }
            Some(state)
        })?;
        state.exponents = exponents;
        Some(state)
    }

    fn refit<S: BitsCommitmentScheme>(
        joint: &JointBudget,
        verifier: &VerifierPreprocessing<S>,
        old: &mut Accepted,
        changes: Changes,
        work: &mut PlacementWork,
    ) -> Option<()> {
        #[cfg(test)]
        if !joint.permits(&old.counts) {
            return None;
        }
        let mut refit = changes.header;
        if changes.native {
            let exponents = old
                .counts
                .exponents(&verifier.program().metadata().families);
            if exponents != old.exponents {
                old.native = work.native(|| joint.native_on(verifier, &old.base, &exponents))?;
                old.exponents = exponents;
                refit = true;
            }
        }
        if refit {
            #[cfg(test)]
            old.fits.clear();
            for &role in joint.roles {
                old.check(joint, verifier, role, work)?;
            }
        }
        Some(())
    }
}

impl PlacementWork {
    fn native<T>(&mut self, fit: impl FnOnce() -> T) -> T {
        let start = Instant::now();
        let native = fit();
        self.native_time += start.elapsed();
        self.native_refits += 1;
        native
    }
}

impl ChunkCensus {
    // A change may cover several committed segments and the current partial
    // segment. Read the resulting count exactly once, even for overlapping sets.
    fn update(
        &mut self,
        view: &Projection<'_>,
        budget: &RecordBudget,
        pending: [u128; 2],
    ) -> Option<Changes> {
        let mut changed = Changes::default();
        for (half, mut bits) in pending.into_iter().enumerate() {
            while bits != 0 {
                let d = 128 * half + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let n = view.count(d)?;
                match *budget.domain_types.get(d)? {
                    RecordType::M(op) => {
                        let slot = &mut self.m[op as usize];
                        changed.header |= *slot != n;
                        *slot = n;
                    }
                    RecordType::Bigint(flavour) => {
                        let slot = &mut self.bigint[usize::from(flavour.index())];
                        changed.header |= *slot != n;
                        *slot = n;
                    }
                    RecordType::Keccak(partition) => {
                        let slot = &mut self.calls.keccak[partition.index()];
                        let n = usize::try_from(n).ok()?;
                        let records = FamilyKind::Keccak.spec().records;
                        changed.native |= records.size_byte(*slot) != records.size_byte(n);
                        *slot = n;
                    }
                    // Any nonempty straddle or binary class forces exact placement in admits.
                    ty @ (RecordType::StraddleLoad(_) | RecordType::StraddleStore(_)) => {
                        self.straddles[ty.straddle_index()?] = n;
                    }
                    RecordType::GfMultiply(i) => {
                        self.calls.gf[usize::from(i)] = usize::try_from(n).ok()?;
                    }
                    RecordType::CarrylessMultiply(i) => {
                        self.calls.carryless[usize::from(i)] = usize::try_from(n).ok()?;
                    }
                }
            }
        }
        Some(changed)
    }
}

impl Accepted {
    fn check<S: BitsCommitmentScheme>(
        &mut self,
        joint: &JointBudget,
        verifier: &VerifierPreprocessing<S>,
        role: Role,
        work: &mut PlacementWork,
    ) -> Option<()> {
        let start = Instant::now();
        let result = joint.admits(verifier, &self.native, role, &self.counts.header());
        work.joint_time += start.elapsed();
        work.joint_refits += 1;
        let placement = result?;
        #[cfg(test)]
        self.fits.push((role, placement));
        #[cfg(not(test))]
        drop(placement);
        Some(())
    }

    #[cfg(test)]
    fn compare<S: BitsCommitmentScheme>(
        &self,
        joint: &JointBudget,
        verifier: &VerifierPreprocessing<S>,
        ram: Option<u8>,
        counts: &ChunkCensus,
    ) -> Result<(), ChunkingError> {
        assert_eq!(&self.counts, counts);
        let exponents = counts.exponents(&verifier.program().metadata().families);
        assert_eq!(self.exponents, exponents);
        let native = joint
            .native(verifier, ram, &exponents)
            .ok_or(ChunkingError::Dimension)?;
        assert_eq!(self.native, native);
        for &role in joint.roles {
            let (_, actual) = self
                .fits
                .iter()
                .find(|(r, _)| *r == role)
                .ok_or(ChunkingError::Dimension)?;
            let expected = joint
                .row
                .check_joint_budget(verifier, &native, role, &counts.header())
                .map_err(|_| ChunkingError::Dimension)?;
            assert_eq!(actual.families, expected.families);
            assert_eq!(actual.arithmetic, expected.arithmetic);
        }
        Ok(())
    }
}

// keep: (c) each dirty bit updates exactly the same class as a full projection
#[test]
fn dirty_domains_match_full_projection() -> Result<(), Box<dyn Error>> {
    use binary_jolt_arith::{Addon, BytecodeRow, Configuration, Mode};
    use binary_jolt_verifier::admission::descriptor::rows;

    let row = rows::scoped_eth_block(Configuration::ALL_ON.with(Addon::Xbigint))?;
    let code = [BytecodeRow {
        mode: Some(Mode::Cl(u8::MAX)),
        ..Default::default()
    }];
    let budget = RecordBudget::new(&code, &row, 20)?;
    let width = budget.domain_types.len();
    assert_eq!(width, RecordType::COUNT);
    assert_eq!(budget.start_at(0), Some(width));
    let mut added = vec![0; width + 1];
    let mut counts = ChunkCensus::default();
    for d in 0..width {
        added[d] = d as u64 + 1;
        let view = budget.project_segment(&added)?;
        assert!(counts.update(&view, &budget, [1 << d, 0]).is_some());
        assert_eq!(counts, view.census()?);
    }
    let view = budget.project_segment(&added)?;
    assert!(counts.update(&view, &budget, [1 << width, 0]).is_none());
    Ok(())
}
