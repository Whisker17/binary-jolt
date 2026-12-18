//! The port-mode RAM gathers of the router prefix. A port provider's
//! views read `M` at the call's word addresses, so a RAM
//! gather adds one table pair per view word on the call-cycle pointers over
//! its old values and, on the RAM-post gather, one over its increments. At
//! the prefix exit those pairs are the member's shares of `c_mem` and of each
//! class's `c_{Δ,c}`, which take them out of the cycle join's `c_trace`.

use super::super::sources::projection::{Projection, Request};
use super::super::sources::{
    gather_tables, prefix_weights, ColumnValues, GatherTables, Pointers, SourceColumn,
};
use super::{error, shape, Run};
use crate::error::BinaryJoltProverError;
use binary_jolt_isa::PortCall;
use binary_jolt_kernels::memory::ports::{RamPortAccess, RamPortEvents};
use binary_jolt_verifier::bitz::bridge::claims::{SourceGather, SourceId};
use binary_jolt_verifier::bitz::bridge::ports::{OffsetGather, PortProvider};
use binary_jolt_verifier::bitz::bridge::weights::active::port_lane;
use binary_jolt_verifier::stages::memory::read::ports::{RamMemoryRead, RamMemoryWord};
use jolt_field::{Zero, F128};
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::ops::Range;
#[cfg(feature = "test-utils")]
use {
    super::super::members::BridgeMember,
    crate::stages::hosted::{exit_fields, HostedProver},
    binary_jolt_verifier::bitz::bridge::weights::WORD_BITS,
    jolt_prover::ProverError,
    jolt_sumcheck::ProveRounds,
    std::cell::RefCell,
};

#[cfg(all(test, feature = "test-utils"))]
mod tests;

#[cfg(feature = "test-utils")]
type MemoryObserver = Box<dyn FnOnce(&RamMemoryRead<F128>, &[F128], &[F128])>;

#[cfg(feature = "test-utils")]
thread_local! {
    static MEMORY_OBSERVER: RefCell<Option<MemoryObserver>> = const {
        RefCell::new(None)
    };
}

/// Observes the first bridge RAM claim emitted during `prove`, at its
/// actual slot point and with the prefix recorder's class deltas.
#[cfg(feature = "test-utils")]
pub fn observe_prefix_memory<R>(
    prove: impl FnOnce() -> R,
    observe: impl FnOnce(&RamMemoryRead<F128>, &[F128], &[F128]) + 'static,
) -> R {
    struct Restore(Option<MemoryObserver>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let _ = MEMORY_OBSERVER.replace(self.0.take());
        }
    }
    let _restore = Restore(MEMORY_OBSERVER.replace(Some(Box::new(observe))));
    prove()
}

/// A provider's port view: its identity, words per port, record bits and live count.
#[derive(Clone, Copy, Debug)]
pub struct PortedProvider {
    pub provider: PortProvider,
    pub words: usize,
    pub log_records: usize,
    pub live: usize,
}

struct Providers(BTreeMap<PortProvider, (usize, PortedProvider)>);

impl Providers {
    fn new(
        classes: impl IntoIterator<Item = PortedProvider>,
    ) -> Result<Self, BinaryJoltProverError> {
        let mut providers = BTreeMap::new();
        for (index, class) in classes.into_iter().enumerate() {
            if providers.insert(class.provider, (index, class)).is_some() {
                return Err(shape());
            }
        }
        Ok(Self(providers))
    }

    fn resolve(
        &self,
        provider: PortProvider,
        offset: usize,
    ) -> Result<(usize, PortedProvider, (usize, usize)), BinaryJoltProverError> {
        let &(index, class) = self.0.get(&provider).ok_or_else(shape)?;
        Ok((
            index,
            class,
            port_lane(offset, class.words).ok_or_else(shape)?,
        ))
    }
}

/// Transpose only requested lanes. Events within a cycle may arrive in any order.
/// A Keccak message port can be absent, but a present port must supply each requested lane.
struct PortReplay<'a> {
    calls: &'a Pointers,
    optional_words: usize,
    present: Vec<bool>,
    lanes: BTreeMap<usize, Vec<Option<&'a RamPortAccess>>>,
}

/// The weight `α_g ω_g(i, r_bit)` of each live record's port word over the
/// RAM gathers `(α_g, gather)`: the words of `c_mem`, which batch
/// `memory.read` folds into its port read weights.
pub fn memory_words<'a>(
    gathers: impl IntoIterator<Item = (F128, &'a OffsetGather)>,
    classes: &[PortedProvider],
    r_bit: &[F128],
) -> Result<Vec<RamMemoryWord<F128>>, BinaryJoltProverError> {
    let providers = Providers::new(classes.iter().copied())?;
    let mut words = Vec::new();
    for (alpha, gather) in gathers {
        for (provider, offset, omega) in gather.port_weights() {
            let (_, class, (port, lane)) = providers.resolve(provider, offset)?;
            let records =
                prefix_weights(omega, class.log_records, r_bit, class.live).map_err(error)?;
            words.extend((records.into_iter().enumerate()).map(|(record, omega)| {
                ((class.provider.family(), record, port, lane), alpha * omega)
            }));
        }
    }
    Ok(words)
}

fn optional_words(provider: PortProvider, port: usize) -> usize {
    match provider {
        PortProvider::Bigint(_) | PortProvider::StraddleLoad | PortProvider::StraddleStore => 0,
        PortProvider::Keccak(partition) => {
            let [required, full] = partition.flavours();
            if PortCall::Keccak(required).ports().nth(port).is_some() {
                0
            } else {
                PortCall::Keccak(full)
                    .ports()
                    .nth(port)
                    .map_or(0, |abi| abi.words)
            }
        }
    }
}

const PORT_CHUNK: usize = 4096;
const PROJECTION_BATCH: usize = 16;

struct Lane {
    port: usize,
    optional: bool,
    old: usize,
    delta: Option<usize>,
}

type PortTables = (GatherTables, Vec<Range<usize>>);

/// Both Keccak gathers share the old words. Only post-state requests need deltas.
pub(in crate::bitz::bridge) fn resident_tables(
    gathers: &[OffsetGather; 2],
    classes: &[(PortedProvider, &Pointers)],
    events: &RamPortEvents,
) -> Result<[PortTables; 2], BinaryJoltProverError> {
    let providers = Providers::new(classes.iter().map(|&(class, _)| class))?;
    let [pre, post] = gathers;
    if pre.source != SourceId::RamPre || post.source != SourceId::RamPost {
        return Err(shape());
    }
    let mut old = [GatherTables::new(), GatherTables::new()];
    let mut deltas = vec![GatherTables::new(); classes.len()];
    if classes.is_empty() {
        return Ok(old.map(|tables| (tables, Vec::new())));
    }
    for gather in gathers {
        if gather
            .port_weights()
            .any(|(provider, _, _)| !providers.0.contains_key(&provider))
        {
            return Err(shape());
        }
    }

    // OffsetGather orders old words by provider, while delta shares follow placement.
    for (&provider, &(index, class)) in &providers.0 {
        let PortProvider::Keccak(partition) = provider else {
            return Err(shape());
        };
        let cycles = classes[index].1.cycle_indices();
        let ports = partition.ports().count();
        let mut slots = vec![None; ports * class.words];
        let mut lanes = Vec::new();
        let mut sources = 0;
        let mut requests = Vec::new();
        for (member, gather) in gathers.iter().enumerate() {
            for (key, offset, omega) in gather.port_weights() {
                if key != provider {
                    continue;
                }
                let (_, _, (port, lane)) = providers.resolve(provider, offset)?;
                let entry = slots.get_mut(offset).ok_or_else(shape)?;
                let slot = *entry.get_or_insert_with(|| {
                    let slot = lanes.len();
                    lanes.push(Lane {
                        port,
                        optional: lane < optional_words(provider, port),
                        old: sources,
                        delta: None,
                    });
                    sources += 1;
                    slot
                });
                requests.push((lanes[slot].old, omega, Some(member)));
                if gather.source == SourceId::RamPost {
                    let delta = sources;
                    sources += 1;
                    lanes[slot].delta = Some(delta);
                    requests.push((delta, omega, None));
                }
            }
        }
        if requests.is_empty() {
            continue;
        }
        let family = provider.family();
        let chunks = cycles
            .par_chunks(PORT_CHUNK)
            .enumerate()
            .map(|(chunk, cycles)| {
                let mut columns = vec![vec![0_u64; cycles.len()]; sources];
                let mut cursor = events.cursor(cycles[0]);
                let mut present = vec![false; ports];
                let mut accesses = vec![None; lanes.len()];
                for (row, &cycle) in cycles.iter().enumerate() {
                    present.fill(false);
                    accesses.fill(None);
                    for word in cursor(cycle) {
                        let id = word.id;
                        if id.family != family || id.record != chunk * PORT_CHUNK + row {
                            continue;
                        }
                        if id.port < ports {
                            present[id.port] = true;
                            if id.lane < class.words {
                                let offset = id.port * class.words + id.lane;
                                if let Some(slot) = slots[offset] {
                                    accesses[slot] = Some(word.access);
                                }
                            }
                        }
                    }
                    for (lane, &access) in lanes.iter().zip(&accesses) {
                        let Some(access) = access else {
                            if lane.optional && !present[lane.port] {
                                continue;
                            }
                            return Err(shape());
                        };
                        columns[lane.old][row] = access.old().ok_or_else(shape)?;
                        if let Some(delta) = lane.delta {
                            columns[delta][row] = access.delta().unwrap_or(0);
                        }
                    }
                }
                Ok(columns)
            })
            .collect::<Result<Vec<_>, BinaryJoltProverError>>()?;
        let batches = requests
            .par_chunks(PROJECTION_BATCH)
            .map(|batch| {
                let local = batch
                    .iter()
                    .enumerate()
                    .map(|(source, &(_, omega, _))| Request {
                        source,
                        shape: pre.source.shape(),
                        omega,
                    })
                    .collect::<Vec<_>>();
                let plan = Projection::new(cycles.len(), &local)?;
                plan.gather(|slot, range, out| {
                    let source = batch[slot].0;
                    let mut start = range.start;
                    while start < range.end {
                        let column = &chunks[start / PORT_CHUNK][source];
                        let local = start % PORT_CHUNK;
                        let count = (range.end - start).min(column.len() - local);
                        let dest = start - range.start;
                        out[dest..dest + count].copy_from_slice(&column[local..local + count]);
                        start += count;
                    }
                    Ok(())
                })
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(error)?;
        let results = batches.into_iter().flatten();
        for ((_, _, member), tables) in requests.into_iter().zip(results) {
            match member {
                Some(member) => old[member].extend(tables),
                None => deltas[index].extend(tables),
            }
        }
    }
    let [pre, mut post] = old;
    let pre_fields = std::iter::once(0..pre.len()).collect();
    let mut post_fields = Vec::with_capacity(1 + deltas.len());
    post_fields.push(0..post.len());
    for delta in deltas {
        let start = post.len();
        post.extend(delta);
        post_fields.push(start..post.len());
    }
    Ok([(pre, pre_fields), (post, post_fields)])
}

/// Appends `gather`'s port tables over `classes`' call pointers and the RAM
/// port `events` to `tables`, and returns the pairs of each exit field:
/// `c_mem`, then on the RAM-post gather each ported class's `c_{Δ,c}`; none
/// without a ported class. Only live records gather; the dummy scalar is
/// already off every endpoint value.
pub(in crate::bitz::bridge) fn port_tables(
    gather: &OffsetGather,
    classes: &[(PortedProvider, &Pointers)],
    events: &RamPortEvents,
    trace: usize,
    tables: &mut GatherTables,
) -> Result<Vec<Range<usize>>, BinaryJoltProverError> {
    if classes.is_empty() {
        return Ok(Vec::new());
    }
    let providers = Providers::new(classes.iter().map(|&(class, _)| class))?;
    let mut replay = BTreeMap::new();
    let mut requests = Vec::new();
    let mut deltas = vec![GatherTables::new(); classes.len()];
    let post = gather.source == SourceId::RamPost;
    let start = tables.len();
    for (provider, offset, omega) in gather.port_weights() {
        let (index, class, (port, lane)) = providers.resolve(provider, offset)?;
        let calls = classes.get(index).ok_or_else(shape)?.1;
        let key = (provider.family(), port);
        let replay = replay.entry(key).or_insert_with(|| PortReplay {
            calls,
            optional_words: optional_words(provider, port),
            present: vec![false; class.live],
            lanes: BTreeMap::new(),
        });
        if replay.lanes.insert(lane, vec![None; class.live]).is_some() {
            return Err(shape());
        }
        requests.push((index, key, lane, omega));
    }
    if !replay.is_empty() {
        for (cycle, words) in events.records() {
            for word in words {
                let id = word.id;
                let Some(port) = replay.get_mut(&(id.family, id.port)) else {
                    continue;
                };
                if id.record >= port.calls.live() || port.calls.cycle(id.record) != cycle {
                    continue;
                }
                *port.present.get_mut(id.record).ok_or_else(shape)? = true;
                if let Some(lane) = port.lanes.get_mut(&id.lane) {
                    *lane.get_mut(id.record).ok_or_else(shape)? = Some(&word.access);
                }
            }
        }
    }
    for (index, key, lane, omega) in requests {
        let port = replay.get_mut(&key).ok_or_else(shape)?;
        let calls = port.calls;
        let accesses = port.lanes.remove(&lane).ok_or_else(shape)?;
        let optional = lane < port.optional_words;
        let (mut old, mut delta) = (Vec::new(), Vec::new());
        for (record, access) in accesses.into_iter().enumerate() {
            let cycle = calls.cycle(record);
            let access = match access {
                Some(access) => access,
                None if optional && !port.present.get(record).copied().ok_or_else(shape)? => {
                    continue
                }
                None => return Err(shape()),
            };
            old.push((cycle, access.old().ok_or_else(shape)?));
            if post {
                delta.push((cycle, access.delta().unwrap_or(0)));
            }
        }
        let pairs = |entries| {
            let source = gather.source;
            let column = SourceColumn {
                source,
                values: ColumnValues::sparse(trace, entries),
            };
            let gather = SourceGather {
                source,
                omega: omega.clone(),
                value: F128::zero(),
            };
            gather_tables(&gather, &column, calls).map_err(error)
        };
        tables.extend(pairs(old)?);
        if post {
            deltas
                .get_mut(index)
                .ok_or_else(shape)?
                .extend(pairs(delta)?);
        }
    }
    let mut fields = Vec::with_capacity(1 + deltas.len());
    fields.push(start..tables.len());
    for delta in deltas.into_iter().filter(|_| post) {
        let start = tables.len();
        tables.extend(delta);
        fields.push(start..tables.len());
    }
    Ok(fields)
}

/// Runs the production port tables through the word-bit rounds and folds their
/// exit shares into `c_mem` and `c_{Δ,c}` at `r_bit`.
#[cfg(feature = "test-utils")]
pub fn port_prefix_exit_fields<'a>(
    gathers: impl IntoIterator<Item = (F128, &'a OffsetGather)>,
    classes: &[(PortedProvider, Vec<usize>)],
    events: &RamPortEvents,
    trace: usize,
    r_bit: &[F128; WORD_BITS],
) -> Result<Vec<F128>, BinaryJoltProverError> {
    if !trace.is_power_of_two() {
        return Err(shape());
    }
    let pointers = (classes.iter())
        .map(|(class, cycles)| {
            if class
                .provider
                .bigint_ordinal()
                .is_some_and(|ordinal| u8::try_from(ordinal).is_err())
                || class.live != cycles.len()
            {
                return Err(shape());
            }
            Ok((
                *class,
                Pointers::sparse(cycles.clone(), trace).map_err(error)?,
            ))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let classes: Vec<_> = pointers
        .iter()
        .map(|(class, calls)| (*class, calls))
        .collect();
    let shares = gathers
        .into_iter()
        .map(|(alpha, gather)| {
            let mut tables = GatherTables::new();
            let fields = port_tables(gather, &classes, events, trace, &mut tables)?;
            let mut member = BridgeMember::gather(tables, gather.value)
                .map_err(error)?
                .with_shares(fields);
            let mut claim = member.input_claim();
            let mut bind = None;
            for (round, &challenge) in r_bit.iter().enumerate() {
                claim = member
                    .prove_round(bind, round, claim)
                    .map_err(ProverError::from)?
                    .evaluate(challenge);
                bind = Some(challenge);
            }
            let share = member.exit_share(r_bit).map_err(ProverError::from)?;
            Ok::<_, BinaryJoltProverError>((alpha, share))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(exit_fields(
        shares.iter().map(|(alpha, share)| (*alpha, share)),
    ))
}

impl Run {
    /// The ported classes in class order, with their call-cycle pointers:
    /// each class's retained bases, so the pointers outlive the host columns
    /// the cycle join takes.
    fn ported_classes(&self) -> Vec<(PortedProvider, &Pointers)> {
        (self.classes.iter())
            .map(|class| {
                let ported = PortedProvider {
                    provider: PortProvider::Bigint(class.ordinal),
                    words: class.words,
                    log_records: class.log_records,
                    live: class.bases.live(),
                };
                (ported, &class.bases)
            })
            .collect()
    }

    /// Appends `gather`'s [`port_tables`] to `tables`.
    pub(super) fn port_tables(
        &self,
        gather: &OffsetGather,
        tables: &mut GatherTables,
    ) -> Result<Vec<Range<usize>>, BinaryJoltProverError> {
        let classes = self.ported_classes();
        let events = &self.host_witness()?.ram_ports;
        port_tables(gather, &classes, events, 1 << self.log_t, tables)
    }

    /// The shared memory target, with word weights for host reads and observers.
    pub(crate) fn memory(
        &self,
        include_words: bool,
    ) -> Result<Option<RamMemoryRead<F128>>, BinaryJoltProverError> {
        let Some(&target) = self.exit_fields.first() else {
            return Ok(None);
        };
        let (pending, _) = self.pending.as_ref().ok_or_else(shape)?;
        #[cfg(feature = "test-utils")]
        let include_words = include_words || MEMORY_OBSERVER.with(|slot| slot.borrow().is_some());
        let words = if include_words {
            let classes: Vec<_> = (self.ported_classes().into_iter())
                .map(|(class, _)| class)
                .collect();
            let gathers = (pending.alphas.iter().copied()).zip(self.registered.gathers());
            memory_words(gathers, &classes, &pending.r_bit)?
        } else {
            Vec::new()
        };
        let memory = RamMemoryRead {
            fold: F128::zero(),
            target,
            words,
        };
        #[cfg(feature = "test-utils")]
        if let Some(observe) = MEMORY_OBSERVER.take() {
            observe(&memory, &pending.r_bit, &self.exit_fields[1..]);
        }
        Ok(Some(memory))
    }
}
