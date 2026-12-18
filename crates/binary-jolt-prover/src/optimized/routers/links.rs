//! Port and straddle link members as attachment groups of the router core.
//! Each distinct dense source across a key's links is one deferred bank that
//! the core's tile pass fills next to the router's own words, and each member
//! reads its round messages and endpoints from its group's channel. A core
//! on the device can hand link groups to a host prover.

use crate::plane::DigitWord;
use crate::stages::hosted::device::{AttachedLinkSpec, HostedDeviceSpec};
use crate::stages::hosted::HostedProver;
use crate::stages::router::cycles::links::{
    missing, LinkCell, LinkCells, LinkGroup, LinkOutput, LinkSource,
};
use crate::state::BinaryProofState;
use binary_jolt_arith::straddle::Family;
use binary_jolt_kernels::router::cycle::{
    AttachmentEndpoint, AttachmentGroup, AttachmentTerm, CycleAttachmentChannel, CycleSupport,
    SparseCycleColumn, SparseCycleError,
};
use binary_jolt_kernels::router::lift::WordTile;
use binary_jolt_kernels::router::shape::RouterError;
use jolt_field::{One, Zero, F128};
use jolt_kernels::{ApplyState, KernelError, LifecycleViolation};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, SumcheckError};
use rayon::prelude::*;
use std::sync::{Arc, OnceLock};

/// Where a link member's rounds come from: its group in the optimized host
/// router core, or a host prover over the same group otherwise.
pub(super) enum LinkRounds {
    Core(CycleAttachmentChannel),
}

type Slot = Arc<OnceLock<LinkRounds>>;
type ClaimSlot = Arc<OnceLock<F128>>;

/// The link groups one router core hosts.
pub(crate) struct LinkCycleTerms {
    cells: LinkCells,
    /// The `Advice` indicator that flag groups read.
    advice: CycleSupport,
    links: Vec<(LinkGroup, Slot, ClaimSlot)>,
}

/// Borrows the native cycle-link registration before the router takes it.
pub struct CycleLinkSpec<'a> {
    terms: &'a LinkCycleTerms,
}

impl CycleLinkSpec<'_> {
    pub fn r_bit(&self) -> &[F128] {
        self.terms.r_bit()
    }

    pub fn rounds(&self) -> usize {
        self.terms.rounds()
    }

    pub fn advice(&self) -> &CycleSupport {
        &self.terms.advice
    }

    pub fn groups(&self) -> impl ExactSizeIterator<Item = (usize, &LinkGroup)> {
        self.terms
            .links
            .iter()
            .map(|(group, slot, _)| (Arc::as_ptr(slot).addr(), group))
    }

    pub fn has_host_claims(&self) -> bool {
        self.terms.cells.is_host()
    }

    /// Publishes a device-computed initial sumcheck claim `z_link` for an
    /// attached link registered from a device-only witness.
    pub fn set_device_claim(&self, group_key: usize, claim: F128) -> bool {
        self.terms
            .links
            .iter()
            .find(|(_, slot, _)| Arc::as_ptr(slot).addr() == group_key)
            .is_some_and(|(_, _, cell)| cell.set(claim).is_ok() || cell.get() == Some(&claim))
    }
}

impl<D: DigitWord> BinaryProofState<D> {
    pub fn device_cycle_links(&self) -> Option<CycleLinkSpec<'_>> {
        self.links
            .attached
            .as_ref()
            .map(|terms| CycleLinkSpec { terms })
    }
}

impl LinkCycleTerms {
    /// Rejects an `advice` cycle past the trace.
    pub(crate) fn new(cells: LinkCells, advice: &[usize]) -> Result<Self, SumcheckError<F128>> {
        if advice
            .last()
            .is_some_and(|&cycle| cycle >> cells.rounds != 0)
        {
            return Err(missing("an advice cycle past the trace"));
        }
        let advice = (advice.par_iter())
            .map(|&cycle| (cycle, F128::one()))
            .collect();
        Ok(Self {
            cells,
            advice: CycleSupport::from_entries(advice).map_err(SumcheckError::backend)?,
            links: Vec::new(),
        })
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.links.is_empty()
    }

    pub(crate) fn rounds(&self) -> usize {
        self.cells.rounds
    }

    pub(crate) fn r_bit(&self) -> &[F128] {
        &self.cells.r_bit
    }

    /// Registers `group` and returns its member, whose input claim is the
    /// group's sum read at the weights' support.
    pub(crate) fn host(&mut self, group: LinkGroup) -> Result<AttachedLink, SumcheckError<F128>> {
        let slot = Arc::new(OnceLock::new());
        let claim = Arc::new(OnceLock::new());
        if self.cells.is_host() {
            let _ = claim.set(self.claim(&group)?);
        }
        let link = AttachedLink {
            slot: Arc::clone(&slot),
            claim: Arc::clone(&claim),
            straddle: group.straddle,
            degrees: vec![2; self.cells.rounds],
        };
        self.links.push((group, slot, claim));
        Ok(link)
    }

    /// `Σ_t c_t Σ_j W_t(j) S_t(j)`, one parallel pass over each weight's
    /// entries for all of its terms.
    fn claim(&self, group: &LinkGroup) -> Result<F128, SumcheckError<F128>> {
        let mut claim = F128::zero();
        for (weight, entries) in group.weights.iter().enumerate() {
            let terms = (group.terms.iter())
                .filter(|term| term.weight == weight)
                .map(|term| match term.source {
                    None => Ok((term.coefficient, None)),
                    Some(LinkSource::Advice) => Ok((term.coefficient, Some(None))),
                    Some(source) => (self.cells.cell(source))
                        .map(|cell| (term.coefficient, Some(Some(cell))))
                        .ok_or_else(|| missing("a link source has no trace cell")),
                })
                .collect::<Result<Vec<_>, _>>()?;
            if terms.is_empty() {
                continue;
            }
            claim += entries
                .entries()
                .map(|(cycle, value)| {
                    let source: F128 = (terms.iter())
                        .map(|(coefficient, source)| {
                            *coefficient
                                * match source {
                                    None => F128::one(),
                                    Some(None) => self.advice.at(cycle),
                                    Some(Some(cell)) => cell.at(cycle),
                                }
                        })
                        .sum();
                    value * source
                })
                .sum::<F128>();
        }
        Ok(claim)
    }

    /// The banks and groups past the bridge's `(sources, weights)`: one bank
    /// per distinct source across groups, deferred except the sparse
    /// `Advice`, and each group's own weights.
    pub(super) fn into_banks(
        self,
        (sources, weights): (usize, usize),
    ) -> Result<LinkBanks, SparseCycleError> {
        if !self.cells.is_host() {
            return Err(SparseCycleError::Dimension {
                log_t: self.cells.rounds,
            });
        }
        let rounds = self.cells.rounds;
        let mut interned = Vec::new();
        let mut bank = |source: LinkSource| {
            sources
                + interned
                    .iter()
                    .position(|&other| other == source)
                    .unwrap_or_else(|| {
                        interned.push(source);
                        interned.len() - 1
                    })
        };
        let mut weight_banks = Vec::new();
        let mut groups = Vec::with_capacity(self.links.len());
        let mut channels = Vec::with_capacity(self.links.len());
        for (group, slot, _) in self.links {
            let base = weights + weight_banks.len();
            for weight in group.weights {
                weight_banks.push(SparseCycleColumn::from_support(rounds, weight)?);
            }
            let terms = (group.terms.iter())
                .map(|term| AttachmentTerm {
                    source: term.source.map(&mut bank),
                    weight: base + term.weight,
                    coefficient: term.coefficient,
                })
                .collect();
            let endpoints = (group.outputs.iter())
                .map(|&output| match output {
                    LinkOutput::Weight(weight) => AttachmentEndpoint::Weight(base + weight),
                    LinkOutput::Source(source) => AttachmentEndpoint::Source(bank(source)),
                })
                .collect();
            groups.push(AttachmentGroup { terms, endpoints });
            channels.push(slot);
        }
        let mut advice = Some(self.advice);
        let banks = (interned.iter())
            .map(|source| match source {
                LinkSource::Advice => (advice.take())
                    .map(|advice| SparseCycleColumn::from_support(rounds, advice))
                    .transpose(),
                _ => Ok(None),
            })
            .collect::<Result<_, _>>()?;
        let extras = (interned.into_iter())
            .filter_map(|source| Some((LinkCells::word(source), self.cells.cell(source)?)))
            .map(|(word, cell)| (word, cell, None))
            .collect();
        Ok(LinkBanks {
            sources: banks,
            weights: weight_banks,
            groups,
            channels,
            extras: LinkExtras(extras),
        })
    }
}

pub(super) struct LinkBanks {
    pub(super) sources: Vec<Option<SparseCycleColumn>>,
    pub(super) weights: Vec<SparseCycleColumn>,
    pub(super) groups: Vec<AttachmentGroup>,
    pub(super) channels: Vec<Slot>,
    pub(super) extras: LinkExtras,
}

impl LinkBanks {
    /// Hands each group's channel to its member.
    pub(super) fn connect(
        channels: Vec<Slot>,
        published: impl Iterator<Item = CycleAttachmentChannel>,
    ) -> Result<(), RouterError> {
        for (slot, channel) in channels.into_iter().zip(published) {
            slot.set(LinkRounds::Core(channel))
                .map_err(|_| RouterError::GroupAlreadyConfigured)?;
        }
        Ok(())
    }
}

/// The deferred link sources in bank order: each source's router word, its
/// cell, and the word's slot in the tile once the tile's words are known.
pub(super) struct LinkExtras(Vec<(Option<usize>, LinkCell, Option<usize>)>);

impl LinkExtras {
    pub(super) fn len(&self) -> usize {
        self.0.len()
    }

    /// Resolves each source's router word to its slot among `native_words`.
    pub(super) fn bind_words(&mut self, native_words: &[usize]) {
        for (word, _, slot) in &mut self.0 {
            *slot = word.and_then(|word| native_words.binary_search(&word).ok());
        }
    }

    /// Fills extra `extra` at the tile's cycles, copying the router's lift
    /// of the same word when the tile holds it.
    pub(super) fn fill(&self, extra: usize, start: usize, words: WordTile<'_>, out: &mut [F128]) {
        match &self.0[extra] {
            (_, _, Some(slot)) => out.copy_from_slice(words.word(*slot)),
            (_, cell, None) => {
                for (cycle, out) in (start..).zip(out) {
                    *out = cell.at(cycle);
                }
            }
        }
    }
}

/// A link member whose rounds and endpoints the router core computes.
pub(crate) struct AttachedLink {
    slot: Slot,
    claim: ClaimSlot,
    straddle: Option<Family>,
    degrees: Vec<usize>,
}

impl AttachedLink {
    fn rounds(&mut self) -> Result<&mut LinkRounds, SumcheckError<F128>> {
        Arc::get_mut(&mut self.slot)
            .and_then(OnceLock::get_mut)
            .ok_or_else(|| missing("a link group's router core is not prepared"))
    }
}

impl ProveRounds<F128> for AttachedLink {
    fn num_rounds(&self) -> usize {
        self.degrees.len()
    }

    fn prove_round(
        &mut self,
        _bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        match self.rounds()? {
            LinkRounds::Core(channel) => channel
                .round(round, previous_claim)
                .map_err(SumcheckError::backend),
        }
    }

    fn finish_rounds(&mut self, _bind: F128) -> Result<(), SumcheckError<F128>> {
        match self.rounds()? {
            LinkRounds::Core(_) => Ok(()),
        }
    }
}

impl HostedProver for AttachedLink {
    fn device_spec(&self) -> Option<HostedDeviceSpec<'_>> {
        Some(HostedDeviceSpec::AttachedLink(AttachedLinkSpec {
            group_key: Arc::as_ptr(&self.slot).addr(),
            straddle: self.straddle,
        }))
    }

    fn degrees(&self) -> &[usize] {
        &self.degrees
    }

    fn input_claim(&self) -> F128 {
        self.claim.get().copied().unwrap_or_default()
    }

    fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
        match self.slot.get() {
            Some(LinkRounds::Core(channel)) => Ok(channel
                .endpoints()
                .map_err(SumcheckError::backend)?
                .to_vec()),
            None => Err(missing("a link group's router core is not prepared")),
        }
    }
}

/// Hands a key's link groups to the router core its first member prepares.
pub(crate) struct RegisterCycleLinks(pub LinkCycleTerms);

impl<D: DigitWord> ApplyState<RegisterCycleLinks> for BinaryProofState<D> {
    type Output = Result<(), KernelError<F128>>;

    fn apply_state(&mut self, RegisterCycleLinks(links): RegisterCycleLinks) -> Self::Output {
        if self.links.attached.is_some() {
            return Err(KernelError::Lifecycle {
                resource: "router cycle links",
                violation: LifecycleViolation::AlreadyTaken,
            });
        }
        self.links.attached = Some(links);
        Ok(())
    }
}
