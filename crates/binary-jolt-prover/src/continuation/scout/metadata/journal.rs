//! A segment borrows its prospective counts from the source callbacks. The cutter
//! remains at the entry until every intermediate placement has succeeded.

use std::time::Instant;

use binary_jolt_tracer::segment::{Census, StepPrefix, SEGMENT_ROWS};

use crate::continuation::budget::{CutPlacement, Thresholds};

use super::{
    BitsCommitmentProver, Checked, ChunkCutter, ChunkingError, Directory, Effects, Metrics, Trial,
};

const FIRST: u8 = 0x01;
const DOMAIN: u8 = 0x02;
const INTEGER: u8 = 0x04;
const RAM: u8 = 0x08;
const ACCESS: u8 = 0x10;
const CAP: u8 = 0x20;

#[cfg(test)]
#[derive(Clone, Copy, Debug)]
pub(super) struct Probe {
    pub(super) row: u64,
    pub(super) count: u64,
    pub(super) m_total: u64,
    pub(super) highest_word: u64,
    port_extent: u64,
    record_start: u64,
    pub(super) domain: Option<u8>,
    reasons: u8,
    previous_ram: Option<u8>,
    pub(super) ram: Option<u8>,
    pub(super) accepted: bool,
}

#[cfg(test)]
const _: () = assert!(size_of::<Probe>() <= 64);

pub(super) struct Journal {
    touched: u128,
    singles: u64,
    keccak: [u64; 4],
    deltas: [u64; 256],
    thresholds: Option<(usize, Thresholds)>,
    dirty: Vec<u8>,
    placement: CutPlacement,
    start: u64,
    m_added: u64,
    access: u64,
    room: u64,
    ram: Option<u8>,
    first: bool,
    refused: bool,
}

impl Journal {
    pub(super) fn new(keccak: [u64; 4]) -> Self {
        Self {
            touched: 0,
            singles: 0,
            keccak,
            dirty: Vec::with_capacity(256),
            placement: CutPlacement::default(),
            deltas: [0; 256],
            thresholds: None,
            start: 0,
            m_added: 0,
            access: 0,
            room: 0,
            ram: None,
            first: true,
            refused: false,
        }
    }

    pub(super) fn begin<S: BitsCommitmentProver>(
        &mut self,
        cut: &ChunkCutter<'_, S>,
        start: u64,
    ) -> Result<(bool, u64), ChunkingError> {
        for domain in self.dirty.drain(..) {
            self.placement.touch(domain);
            self.deltas[usize::from(domain)] = 0;
        }
        self.start = start;
        self.m_added = 0;
        self.room = cut
            .row_limit()
            .checked_sub(cut.row_count())
            .ok_or(ChunkingError::Dimension)?
            .min(SEGMENT_ROWS) as u64;
        if self
            .thresholds
            .as_ref()
            .is_none_or(|(index, _)| *index != cut.index)
        {
            let caps = cut.caps.as_ref().ok_or(ChunkingError::Dimension)?;
            self.placement.reset(cut.index);
            let policy = caps.caps();
            let budget = cut.record_budget().ok_or(ChunkingError::Dimension)?;
            let every_record = policy.log_bitz_bits.is_some() || policy.family_rows.is_some();
            self.thresholds = Some((cut.index, Thresholds::new(budget, every_record)?));
            self.access = caps.access();
            self.ram = cut.joint.as_ref().and_then(|j| j.after_access(0));
            self.first = cut.joint.as_ref().is_some_and(|j| !j.checked());
        }
        self.refused = cut.failed()
            || !cut.rows.is_empty()
            || cut.horizon.is_some_and(|n| cut.index >= n as usize);
        Ok((self.first, self.access))
    }

    pub(super) fn dirty(&self) -> &[u8] {
        &self.dirty
    }

    // Caps and access advance at every segment. Only a cut or scalar replay
    // needs the duplicate joint histogram, exit cursor and flavour totals.
    pub(super) fn flush<S: BitsCommitmentProver>(
        &mut self,
        trial: &mut Trial<'_, S>,
        directory: &Directory,
        end: usize,
        keccak: [u64; 4],
    ) -> Checked<()> {
        if let Some(joint) = &mut trial.cutter.joint {
            let caps = trial.cutter.caps.as_ref().ok_or(ChunkingError::Dimension)?;
            joint.commit_histogram(caps.nonzero(), std::mem::take(&mut self.touched));
        }
        let delta = super::flavour_delta(keccak, self.keccak)?;
        self.keccak = keccak;
        trial.advance(
            &directory.cursor(end)?,
            delta,
            std::mem::take(&mut self.singles),
        )
    }

    pub(super) fn invalidate(&mut self, keccak: [u64; 4]) {
        self.keccak = keccak;
        self.thresholds = None;
    }

    #[inline(always)]
    pub(super) fn observe<S: BitsCommitmentProver>(
        &mut self,
        cut: &ChunkCutter<'_, S>,
        step: StepPrefix<'_>,
        metrics: &mut Metrics,
    ) {
        // Keep indexing the emitted suffix even when a refused prefix will replay.
        if let Some(domain) = step.domain {
            let slot = usize::from(domain);
            let delta = &mut self.deltas[slot];
            if *delta == 0 {
                self.dirty.push(domain);
            }
            *delta += 1;
            if step.counts.get(slot) != Some(delta) {
                self.refused = true;
            }
            if !self.refused
                && !self.first
                && step.census.highest_word < self.access
                && step.census.rows <= self.room
                && self.start.checked_add(step.census.rows) == Some(step.row)
                && self
                    .thresholds
                    .as_ref()
                    .is_some_and(|(_, t)| t.covers(slot, *delta, &mut self.m_added))
            {
                return;
            }
        }
        if !self.refused {
            self.refused = !self.probe(cut, step, metrics).unwrap_or(false);
        }
    }

    #[inline(never)]
    fn probe<S: BitsCommitmentProver>(
        &mut self,
        cut: &ChunkCutter<'_, S>,
        step: StepPrefix<'_>,
        metrics: &mut Metrics,
    ) -> Result<bool, ChunkingError> {
        let caps = cut.caps.as_ref().ok_or(ChunkingError::Dimension)?;
        if step.census.rows > self.room
            || self.start.checked_add(step.census.rows) != Some(step.row)
        {
            return Ok(false);
        }
        let budget = cut.record_budget().ok_or(ChunkingError::Dimension)?;
        let highest = step.census.highest_word;
        let access = self
            .access
            .max(highest.checked_add(1).ok_or(ChunkingError::Dimension)?);
        let ram = cut.joint.as_ref().and_then(|j| j.after_access(highest));
        let changed = access.checked_next_power_of_two() != self.access.checked_next_power_of_two();
        let growth =
            budget.transition(step.domain.map(usize::from), step.counts, &mut self.m_added)?;
        if let Some(domain) = step.domain {
            let (_, thresholds) = self.thresholds.as_mut().ok_or(ChunkingError::Dimension)?;
            thresholds.refresh(budget, usize::from(domain), &growth);
        }
        let mut reasons = 0;
        for (condition, bit) in [
            (self.first, FIRST),
            (growth.domain_growth, DOMAIN),
            (growth.m_growth, INTEGER),
            (ram != self.ram, RAM),
            (changed, ACCESS),
            (
                caps.requires_probe(budget, step.domain.map(usize::from), growth.count, changed),
                CAP,
            ),
        ] {
            if condition {
                reasons |= bit;
            }
        }
        self.access = access;
        if reasons == 0 {
            return Ok(growth.fits);
        }
        let emission = Instant::now();

        for (n, bit) in metrics
            .reasons
            .iter_mut()
            .zip([FIRST, DOMAIN, INTEGER, RAM, ACCESS, CAP])
        {
            *n += u64::from(reasons & bit != 0);
        }
        let verifier = cut.preprocessing.verifier();
        metrics.transitions += 1;
        let check = (|| {
            let mut accepted = growth.fits
                && (reasons & CAP == 0
                    || caps.admits_segment(
                        verifier,
                        cut.budget.as_ref(),
                        step.census,
                        step.counts,
                        cut.pinned_ram(),
                    )?);
            if accepted && reasons & (FIRST | DOMAIN | INTEGER | RAM) != 0 {
                if let Some(joint) = &cut.joint {
                    let started = Instant::now();
                    let full = metrics.placement.full;
                    for &d in &self.dirty {
                        self.placement.touch(d);
                    }
                    let result = self.placement.admits(
                        joint,
                        verifier,
                        budget,
                        step.counts,
                        ram,
                        &mut metrics.placement,
                    );
                    #[cfg(test)]
                    metrics.placement_rows.push(step.row);
                    metrics.placement_misses += 1;
                    let elapsed = started.elapsed();
                    metrics.placement_time += elapsed;
                    if metrics.placement.full != full {
                        metrics.placement.full_time += elapsed;
                    }
                    accepted = result?;
                }
            }
            Ok::<_, ChunkingError>(accepted)
        })();
        metrics.probe_time += emission.elapsed();
        let accepted = check?;
        #[cfg(test)]
        metrics.probes.push(Probe {
            row: step.row,
            count: growth.count,
            m_total: growth.m_total,
            highest_word: highest,
            port_extent: step.port_extent,
            record_start: step.census.record_start,
            domain: step.domain,
            reasons,
            previous_ram: self.ram,
            ram,
            accepted,
        });
        self.ram = ram;
        self.first = false;
        Ok(accepted)
    }

    pub(super) fn commit<S: BitsCommitmentProver>(
        &mut self,
        cut: &mut ChunkCutter<'_, S>,
        census: &Census,
        counts: &[u64],
        effects: &Effects<&[i64; 65]>,
    ) -> bool {
        let Some((_, thresholds)) = &mut self.thresholds else {
            return false;
        };
        let Some(caps) = &mut cut.caps else {
            return false;
        };
        if self.refused
            || self.first
            || census.rows > self.room
            || counts.len() != thresholds.width()
            || self.dirty.iter().any(|&d| {
                let i = usize::from(d);
                counts.get(i) != Some(&self.deltas[i])
            })
            || census.highest_word >= self.access
            || !caps.valid_segment(census, effects.minimum, effects.touched)
        {
            return false;
        }
        let Some(budget) = cut.budget.as_mut().or(caps.tally.as_mut()) else {
            return false;
        };
        let Some(singles) = self.singles.checked_add(effects.single_words) else {
            return false;
        };
        self.singles = singles;
        budget.commit_overlay(counts, &self.dirty, self.m_added, thresholds);
        caps.accept_probed(census, effects.touched);
        if let Some(joint) = &mut cut.joint {
            self.touched |= effects.touched;
            joint.commit_access(census.highest_word);
        }
        cut.fold_aligned(census.rows as usize, census.highest_word + 1);
        true
    }
}
