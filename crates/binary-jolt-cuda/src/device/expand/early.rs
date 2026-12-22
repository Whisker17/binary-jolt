use std::ops::Range;
use std::sync::{Arc, Mutex, PoisonError, Weak};

use binary_jolt_arith::BitsRow;
use binary_jolt_prover::plane::{BinaryJoltWitness, NarrowTraceKey, NarrowTraceSource};

use super::host::PrebuildRunner;
use super::stream::{unbound_backing, PrebuildTask};
use super::{
    static_table, ConstantSuffix, CpuWords, ExpandInput, ExpandLayout, Geometry, HostRows, Indices,
    PendingPrebuild, Prebuilt, StreamInputs, BASE_WORDS, MAX_WORDS,
};

struct EarlyTraceTruth(NarrowTraceSource);

impl CpuWords for EarlyTraceTruth {
    fn canonical_rows(&self, _rows: &[BitsRow]) -> bool {
        true
    }

    fn fill(&self, first: usize, out: &mut [[u64; MAX_WORDS]]) -> Result<(), usize> {
        self.0.trace_words_into(first, out)
    }

    fn base_columns(
        &self,
        first: usize,
        len: usize,
    ) -> Option<Result<[&[u64]; BASE_WORDS], usize>> {
        Some(self.0.trace_base_columns(first, len))
    }

    fn replay_inputs(
        &self,
        _rows: HostRows<'_>,
        near: &Range<usize>,
        cycles: &Range<usize>,
        out: &mut Indices,
        delayed: bool,
    ) -> Option<&[u64]> {
        let (digits, packed, incs) = self.0.replay_inputs();
        let digits = digits.get(near.clone())?;
        let incs = incs.get(cycles.clone())?;
        let fields = packed.fields();
        let decode = |field, dst: &mut Vec<u64>| {
            dst.clear();
            dst.extend(digits.iter().map(|&digit| packed.read(field, digit)));
        };
        decode(fields.bytecode_index(), &mut out.bytecode);
        decode(fields.ram_index(), &mut out.ram);
        if delayed {
            decode(fields.position(), &mut out.pos);
        }
        Some(incs)
    }
}

fn constant_suffix_of_trace(source: &NarrowTraceSource, cycles: usize) -> Option<ConstantSuffix> {
    // The two Zicclsm sources look back one and two cycles.
    let start = (source.constant_tail()? + 2).max(4).next_power_of_two();
    (start < cycles).then_some(())?;
    let mut words = [[0; MAX_WORDS]];
    source.trace_words_into(start, &mut words).ok()?;
    Some(ConstantSuffix {
        start,
        index: u32::try_from(source.bytecode_index(start)?).ok()?,
        words: words[0],
    })
}

struct EarlyPrebuildTask {
    layout: ExpandLayout,
    upload_bytes: usize,
    source: NarrowTraceSource,
}

impl PrebuildTask for EarlyPrebuildTask {
    fn run(self, inputs: &StreamInputs, runner: &impl PrebuildRunner) -> Option<Prebuilt> {
        let Self {
            layout,
            upload_bytes,
            source,
        } = self;
        let bytecode = source.bytecode().rows();
        let origin = inputs.origin(source.layout(), bytecode).ok()?;
        let cycles = source.cycle_count();
        let native = source.native_rows();
        let mut geometry = Geometry::new(source.layout(), cycles, native).ok()?;
        geometry.suffix = constant_suffix_of_trace(&source, geometry.cycles);
        let limits = layout.limits(&geometry, bytecode.len(), upload_bytes)?;
        let statics = inputs
            .take_statics()
            .map_or_else(|| static_table(bytecode), Ok)
            .ok()?;
        let truth = EarlyTraceTruth(source);
        let host = HostRows(&[], geometry.cycles);
        let scratch = inputs.take_expand_scratch();
        let input = ExpandInput::build_reusing_with(
            &geometry, host, statics, &truth, limits, scratch, runner,
        )
        .ok()?;
        Some(Prebuilt {
            backing: unbound_backing(),
            native,
            origin,
            geometry,
            limits,
            input,
            staged: None,
        })
    }
}

impl StreamInputs {
    /// Starts background expansion prebuild from a canonical narrow trace's
    /// immutable columns without taking any reference to `witness.bits()`.
    pub(crate) fn start_prebuild_from_trace(
        &self,
        layout: &ExpandLayout,
        source: NarrowTraceSource,
        chunk: usize,
        strict_teardown: bool,
    ) -> Option<PendingPrebuild> {
        let task = EarlyPrebuildTask {
            layout: layout.clone(),
            upload_bytes: layout.upload_bytes(),
            source,
        };
        self.start_pending_with(chunk, strict_teardown, task)
    }
}

/// Request-scoped handoff linking a planned cut to an early expansion prebuild
/// started as soon as `trace.expand` completes, before snapshot commit and
/// witness admission finish.
#[derive(Debug)]
pub(crate) struct EarlyPrebuildSlot {
    chunk: usize,
    inputs: Weak<StreamInputs>,
    layout: ExpandLayout,
    strict_teardown: bool,
    started: Option<(NarrowTraceKey, PendingPrebuild)>,
}

impl EarlyPrebuildSlot {
    pub(crate) fn register(
        slot: &Mutex<Option<Self>>,
        chunk: usize,
        inputs: &Arc<StreamInputs>,
        layout: &ExpandLayout,
        strict_teardown: bool,
    ) {
        let previous = slot
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .replace(Self {
                chunk,
                inputs: Arc::downgrade(inputs),
                layout: layout.clone(),
                strict_teardown,
                started: None,
            });
        drop(previous);
    }

    pub(crate) fn start_from_trace(
        slot: &Mutex<Option<Self>>,
        chunk: usize,
        witness: &BinaryJoltWitness,
        fallback: Option<(&Arc<StreamInputs>, &ExpandLayout, bool)>,
    ) {
        if chunk == 0 {
            return;
        }
        let Some(source) = witness.narrow_trace_source() else {
            return;
        };
        let target = {
            let mut guard = slot.lock().unwrap_or_else(PoisonError::into_inner);
            match guard.as_ref() {
                Some(entry) if entry.chunk == chunk && entry.started.is_none() => entry
                    .inputs
                    .upgrade()
                    .map(|inputs| (inputs, entry.layout.clone(), entry.strict_teardown)),
                Some(_) => None,
                None => fallback.map(|(inputs, layout, strict_teardown)| {
                    *guard = Some(Self {
                        chunk,
                        inputs: Arc::downgrade(inputs),
                        layout: layout.clone(),
                        strict_teardown,
                        started: None,
                    });
                    (Arc::clone(inputs), layout.clone(), strict_teardown)
                }),
            }
        };
        let Some((inputs, layout, strict_teardown)) = target else {
            return;
        };
        let key = source.key();
        let Some(pending) =
            inputs.start_prebuild_from_trace(&layout, source, chunk, strict_teardown)
        else {
            return;
        };
        let discarded = {
            let mut guard = slot.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(entry) = guard.as_mut().filter(|entry| {
                entry.chunk == chunk
                    && entry.started.is_none()
                    && entry.inputs.ptr_eq(&Arc::downgrade(&inputs))
            }) {
                entry.started = Some((key, pending));
                None
            } else {
                Some(pending)
            }
        };
        drop(discarded);
    }

    fn can_take(
        &self,
        chunk: usize,
        inputs: &Weak<StreamInputs>,
        witness: &BinaryJoltWitness,
    ) -> bool {
        if self.chunk != chunk || !self.inputs.ptr_eq(inputs) {
            return false;
        }
        match &self.started {
            None => true,
            Some((key, _)) => key.matches(witness),
        }
    }

    pub(crate) fn adopt(
        slot: &Mutex<Option<Self>>,
        chunk: usize,
        inputs: &Arc<StreamInputs>,
        witness: &BinaryJoltWitness,
    ) -> bool {
        let inputs_weak = Arc::downgrade(inputs);
        let taken = slot
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take_if(|entry| entry.can_take(chunk, &inputs_weak, witness));
        let Some((_, mut pending)) = taken.and_then(|entry| entry.started) else {
            return false;
        };
        pending.bind_backing(Arc::downgrade(witness.bits()));
        inputs.install_pending(pending);
        true
    }

    pub(crate) fn clear(slot: &Mutex<Option<Self>>) {
        let previous = slot.lock().unwrap_or_else(PoisonError::into_inner).take();
        drop(previous);
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "fixture failures fail the test")]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Barrier, Mutex};
    use std::thread;
    use std::time::Duration;

    use binary_jolt_arith::Configuration;
    #[cfg(not(feature = "cuda"))]
    use binary_jolt_prover::continuation::ContinuationSnapshots;
    use binary_jolt_prover::prover::{WarmFaultScope, WarmRequestFault};
    use binary_jolt_prover::test_programs::{program_words_fixture_with_facts, Program};
    use binary_jolt_verifier::program::ProgramMode;
    use binary_jolt_verifier::whir::WhirBits;

    use super::{EarlyPrebuildSlot, PrebuildRunner, PrebuildTask, Prebuilt, StreamInputs};
    use crate::device::expand::{ExpandCapacity, TraceOrigin, MAX_WORDS};
    use crate::device::Shape;
    #[cfg(not(feature = "cuda"))]
    use crate::CudaBackend;

    // keep: (a) early prebuild keeps witness.bits() unique and matches standard ExpandInput
    #[test]
    fn early_prebuild_preserves_bits_uniqueness_and_matches_standard_prebuild() {
        let configuration = Configuration::from_mask(63).unwrap();
        let make = |program: Program| {
            let (_, _, witness, _) = program_words_fixture_with_facts::<WhirBits>(
                program,
                11,
                program.words(),
                3,
                ProgramMode::Committed,
                configuration,
            );
            witness
        };
        let witness = make(Program::ByteCopy);
        let other = make(Program::ByteCopy);
        let capacity = ExpandCapacity {
            zicclsm: configuration.zicclsm(),
            bytecode_rows: witness.bytecode().rows().len(),
            tape: witness.cycle_count(),
            patches: witness.cycle_count() * MAX_WORDS,
        };
        let cycles = witness.cycle_count();
        let sheets = (witness.bits().len() / cycles) as u32;
        let mut shape = Shape::new(cycles.ilog2(), sheets, Vec::new());
        shape.expand(capacity).unwrap();
        let layout = shape.expand_layout().unwrap();
        let code = witness.bytecode().rows();
        let origin = TraceOrigin::new(witness.layout(), code);

        for strict_teardown in [false, true] {
            let inputs = Arc::new(StreamInputs::new(Arc::from(code), &origin));
            let slot = Mutex::new(None);
            let rows = witness.bits();
            let bits_before = (Arc::strong_count(rows), Arc::weak_count(rows));
            EarlyPrebuildSlot::register(&slot, 1, &inputs, layout, strict_teardown);
            EarlyPrebuildSlot::start_from_trace(&slot, 1, &witness, None);
            assert_eq!(
                (Arc::strong_count(rows), Arc::weak_count(rows)),
                bits_before
            );
            assert!(EarlyPrebuildSlot::adopt(&slot, 1, &inputs, &witness));
            let job = if strict_teardown {
                inputs.take_pending_warm(witness.bits()).unwrap()
            } else {
                inputs.take_pending(witness.bits()).unwrap()
            };
            let early = job.finish().unwrap().unwrap();
            inputs.prebuild(layout, layout.upload_bytes(), &witness);
            let standard = inputs.take_prepared(witness.bits()).unwrap();
            assert_eq!(early.input, standard.input);
            assert_eq!(early.geometry, standard.geometry);
            assert_eq!(early.limits, standard.limits);

            // Mismatched witness rejects adoption cleanly without installing pending state.
            EarlyPrebuildSlot::register(&slot, 2, &inputs, layout, strict_teardown);
            EarlyPrebuildSlot::start_from_trace(&slot, 2, &witness, None);
            assert!(!EarlyPrebuildSlot::adopt(&slot, 2, &inputs, &other));
            assert!(inputs.take_pending(other.bits()).is_none());
        }
    }

    // keep: (b) teardown clears and joins an aborted early prebuild while an earlier cut stays held
    #[test]
    fn early_prebuild_clear_joins_aborted_job_while_earlier_cut_held() {
        struct DelayedTask {
            started: Arc<Barrier>,
            finished: Arc<AtomicBool>,
            should_panic: bool,
        }

        impl PrebuildTask for DelayedTask {
            fn run(self, _: &StreamInputs, _: &impl PrebuildRunner) -> Option<Prebuilt> {
                let _ = self.started.wait();
                thread::sleep(Duration::from_millis(20));
                self.finished.store(true, Ordering::Release);
                assert!(!self.should_panic, "simulated early prebuild panic");
                None
            }
        }

        let configuration = Configuration::from_mask(63).unwrap();
        let (_, _, witness, _) = program_words_fixture_with_facts::<WhirBits>(
            Program::ByteCopy,
            11,
            Program::ByteCopy.words(),
            3,
            ProgramMode::Committed,
            configuration,
        );
        let capacity = ExpandCapacity {
            zicclsm: configuration.zicclsm(),
            bytecode_rows: witness.bytecode().rows().len(),
            tape: witness.cycle_count(),
            patches: witness.cycle_count() * MAX_WORDS,
        };
        let cycles = witness.cycle_count();
        let sheets = (witness.bits().len() / cycles) as u32;
        let mut shape = Shape::new(cycles.ilog2(), sheets, Vec::new());
        shape.expand(capacity).unwrap();
        let layout = shape.expand_layout().unwrap();
        let code = witness.bytecode().rows();
        let origin = TraceOrigin::new(witness.layout(), code);
        let key = witness.narrow_trace_source().unwrap().key();

        for (strict_teardown, should_panic) in [(false, false), (true, false), (true, true)] {
            let fault = Arc::new(WarmRequestFault::default());
            let _scope = WarmFaultScope::enter(Arc::clone(&fault));
            let stale = Arc::new(StreamInputs::new(Arc::from(code), &origin));
            let inputs = Arc::new(StreamInputs::new(Arc::from(code), &origin));
            let session_slot = Arc::new(Mutex::new(None));
            let cut0_early = Arc::downgrade(&session_slot);
            let started = Arc::new(Barrier::new(2));
            let finished = Arc::new(AtomicBool::new(false));
            let task = DelayedTask {
                started: Arc::clone(&started),
                finished: Arc::clone(&finished),
                should_panic,
            };
            let pending = inputs.start_pending_with(1, strict_teardown, task).unwrap();
            *session_slot.lock().unwrap() = Some(EarlyPrebuildSlot {
                chunk: 1,
                inputs: Arc::downgrade(&inputs),
                layout: layout.clone(),
                strict_teardown,
                started: Some((key.clone(), pending)),
            });
            let _ = started.wait();
            drop(inputs);

            let adopted = EarlyPrebuildSlot::adopt(&session_slot, 1, &stale, &witness);
            assert!(!adopted);
            assert!(session_slot.lock().unwrap().is_some());
            assert!(stale.take_pending(witness.bits()).is_none());

            EarlyPrebuildSlot::clear(&session_slot);
            assert!(session_slot.lock().unwrap().is_none());
            assert!(finished.load(Ordering::Acquire));
            assert_eq!(fault.is_faulted(), strict_teardown && should_panic);
            if strict_teardown && should_panic {
                assert_eq!(
                    fault.take_error().as_deref(),
                    Some("expansion prebuild worker panicked")
                );
            }
            drop(session_slot);
            assert!(cut0_early.upgrade().is_none());
            drop(cut0_early);
        }

        #[cfg(not(feature = "cuda"))]
        {
            let inputs = Arc::new(StreamInputs::new(Arc::from(code), &origin));
            let scratch = inputs.shared_scratch();
            let mut oracle_shape = Shape::new(10, 1, Vec::new());
            oracle_shape.continuation_snapshots(8, 3).unwrap();
            let backend = CudaBackend::emulated(&oracle_shape).unwrap();
            let session = backend.session(&oracle_shape).unwrap();
            let cut0_early = session.early_prebuild_slot();
            let slot = cut0_early.upgrade().unwrap();
            EarlyPrebuildSlot::register(&slot, 1, &inputs, layout, false);
            drop(slot);
            session.on_trace_expanded(1, &witness);
            drop(inputs);
            drop(session);
            assert!(cut0_early.upgrade().is_none());
            assert_eq!(Arc::strong_count(&scratch), 1);
            drop(cut0_early);
        }
    }

    // keep: (b) owner miss retires an unstarted registration; foreign plan miss leaves it intact
    #[test]
    fn early_prebuild_unstarted_registration_retires_only_on_owner_miss() {
        let configuration = Configuration::from_mask(63).unwrap();
        let (_, _, witness, _) = program_words_fixture_with_facts::<WhirBits>(
            Program::ByteCopy,
            11,
            Program::ByteCopy.words(),
            3,
            ProgramMode::Committed,
            configuration,
        );
        let capacity = ExpandCapacity {
            zicclsm: configuration.zicclsm(),
            bytecode_rows: witness.bytecode().rows().len(),
            tape: witness.cycle_count(),
            patches: witness.cycle_count() * MAX_WORDS,
        };
        let cycles = witness.cycle_count();
        let sheets = (witness.bits().len() / cycles) as u32;
        let mut shape = Shape::new(cycles.ilog2(), sheets, Vec::new());
        shape.expand(capacity).unwrap();
        let layout = shape.expand_layout().unwrap();
        let code = witness.bytecode().rows();
        let origin = TraceOrigin::new(witness.layout(), code);
        let owner = Arc::new(StreamInputs::new(Arc::from(code), &origin));
        let foreign = Arc::new(StreamInputs::new(Arc::from(code), &origin));
        let slot = Mutex::new(None);

        EarlyPrebuildSlot::register(&slot, 1, &owner, layout, true);

        let foreign_adopted = EarlyPrebuildSlot::adopt(&slot, 1, &foreign, &witness);
        assert!(!foreign_adopted);
        assert!(slot.lock().unwrap().is_some());

        let owner_adopted = EarlyPrebuildSlot::adopt(&slot, 1, &owner, &witness);
        assert!(!owner_adopted);
        assert!(slot.lock().unwrap().is_none());

        EarlyPrebuildSlot::start_from_trace(&slot, 1, &witness, None);
        assert!(slot.lock().unwrap().is_none());
    }
}
