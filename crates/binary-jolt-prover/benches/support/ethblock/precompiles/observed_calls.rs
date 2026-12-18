//! Caller attribution from the admitted guest's source cycles and memory transitions.

use binary_jolt_isa::{Stride, INSTRUCTION_BYTES};
use std::{cell::RefCell, fs, num::NonZeroUsize};

use binary_jolt_arith::Configuration;
use binary_jolt_isa::{BigintFlavour, PortCall, PortCounts, PortCycle, SourceTraceRow};
use binary_jolt_trace::{
    preprocess_with_configuration, trace_source_into, FactEmissionError, IncrementalError,
    IncrementalMemoryCallAdapter, MemoryCallBatch,
};
use binary_jolt_tracer::{SourceChunk, SourceChunkSink, SourceSinkError};
use common::jolt_device::MemoryLayout;
use jolt_program::execution::{ExecutionDimensions, TraceInputs, TraceOutput};
use object::Error as ObjectError;
use serde::{Deserialize, Serialize};
use serde_json::{json, Error as JsonError};
use sha2::{Digest, Sha256};

use super::{block_memory, BenchError, RA, SOURCE_BATCH};

mod abi;
mod arithmetic;
mod cuts;
mod memory;

use abi::{Abi, CallKind, Entry, ImageSites, Input, ReleaseRanges};
use arithmetic::{Arithmetic, FieldOps, Modexp};
use cuts::{Census, Intersection};
use memory::Memory;

const SP: usize = 2;
const S2: usize = 18;
const S5: usize = 21;
const S7: usize = 23;
const FIRST_BIGINT_CLASS: usize = 13;
const RELEASE_ELF_SHA256: &str = "c040eb49567e0d4d4f444303e1dd8b97b343e75d1e1fd92f4001962701e04298";

#[derive(Debug, thiserror::Error)]
enum CallerError {
    #[error("ELF or embedded code range does not match the audited caller ABI")]
    Image,
    #[error(transparent)]
    Object(#[from] ObjectError),
    #[error("caller position does not fit the census's consecutive adapted intervals")]
    Cuts,
    #[error("Xbigint populations disagree with census cut {0}")]
    BigintPopulation(usize),
    #[error("caller executed from an unrecognized dispatcher at pc {0:#x}")]
    Dispatch(u64),
    #[error("caller before the transaction loop at pc {0:#x}")]
    Transaction(u64),
    #[error("caller memory at {0:#x} is outside the guest's mapped address range")]
    Memory(u64),
    #[error("unexpected REVM result layout tag or gas value {0:#x}")]
    ResultLayout(u64),
    #[error("MODEXP operand geometry exceeds the observer's integer representation")]
    Modexp,
    #[error("unclosed observed call or arithmetic scope")]
    Unclosed,
    #[error("source trace does not match the census or the ELF terminal")]
    Trace,
    #[error(
        "independent execution disagrees with observed {kind:?} caller at transaction {tx}, call {call}, address {address:#x}"
    )]
    Independent {
        kind: CallKind,
        tx: usize,
        call: usize,
        address: u64,
    },
}

fn digest(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

#[derive(Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
struct Identity {
    tx: usize,
    call: usize,
    address: u64,
    kind: CallKind,
    forwarded_gas: u64,
    input_sha256: String,
    outcome: String,
    gas_used: u64,
    return_len: usize,
    return_sha256: String,
}

#[derive(Serialize)]
struct Record {
    #[serde(flatten)]
    identity: Identity,
    interval: [usize; 2],
    source_interval: [usize; 2],
    inclusive_cycles: usize,
    exclusive_cycles: usize,
    exclusive_field_cycles: usize,
    bigint_classes: [u64; BigintFlavour::COUNT],
    source: &'static str,
    cuts: Vec<Intersection>,
    #[serde(skip_serializing_if = "Option::is_none")]
    field_ops: Option<FieldOps>,
    #[serde(skip_serializing_if = "Option::is_none")]
    modexp: Option<Modexp>,
}

struct ActiveCall {
    kind: CallKind,
    address: u64,
    tx: usize,
    ordinal: usize,
    start: usize,
    source_start: usize,
    input: Input,
    work: Work,
}

#[derive(Default)]
struct Work {
    exclusive_cycles: usize,
    exclusive_field_cycles: usize,
    class_counts: [u64; BigintFlavour::COUNT],
    fields: FieldOps,
}

enum Span {
    Call(Box<ActiveCall>),
    Field(Arithmetic),
}

struct Frame {
    return_pc: u64,
    entry_sp: u64,
    span: Span,
}

#[derive(Default)]
struct ShadowStack(Vec<Frame>);

impl ShadowStack {
    fn enter(&mut self, span: Span, return_pc: u64, entry_sp: u64) {
        self.0.push(Frame {
            return_pc,
            entry_sp,
            span,
        });
    }

    fn leave(&mut self, pc: u64, sp: u64) -> Option<Span> {
        let _ = self
            .0
            .last()
            .filter(|frame| frame.return_pc == pc && frame.entry_sp == sp)?;
        self.0.pop().map(|frame| frame.span)
    }

    fn active_call(&mut self) -> Option<(&mut ActiveCall, Option<Arithmetic>)> {
        let mut field = None;
        for frame in self.0.iter_mut().rev() {
            match &mut frame.span {
                Span::Call(call) => return Some((call, field)),
                Span::Field(arithmetic) => {
                    let _ = field.get_or_insert(*arithmetic);
                }
            }
        }
        None
    }

    fn observe(&mut self, bigint: Option<BigintFlavour>, inline: Option<Arithmetic>) {
        if let Some((call, field)) = self.active_call() {
            call.work.exclusive_cycles += 1;
            if let Some(index) = bigint.map(|flavour| usize::from(flavour.index())) {
                call.work.class_counts[index] += 1;
            }
            let field = inline.or(field);
            if bigint.is_some()
                || field.is_some_and(|kind| {
                    !matches!(
                        kind,
                        Arithmetic::GroupScalar
                            | Arithmetic::Validation
                            | Arithmetic::Hash
                            | Arithmetic::ModexpExponentiation
                    )
                })
            {
                call.work.exclusive_field_cycles += 1;
            }
            if let Some(field) = field {
                if let Some(modexp) = &mut call.input.modexp {
                    modexp.observe(field);
                }
            }
        }
    }
}

struct Observer<'a> {
    case_id: &'a str,
    census: Option<&'a Census>,
    abi: Abi,
    memory: Memory<'a>,
    registers: [u64; 32],
    stack: ShadowStack,
    records: Vec<Record>,
    cuts: Vec<[u64; BigintFlavour::COUNT]>,
    transactions: usize,
    senders: usize,
    precompiles: usize,
    authorizations: usize,
    in_block: bool,
    emitted: usize,
    adapted: usize,
    next_pc: u64,
}

impl Observer<'_> {
    fn observe_entry(&mut self, entry: Entry, pc: u64) -> Result<(), CallerError> {
        let [a0, a1, a2, a3, a4] = self.registers[10..15]
            .try_into()
            .map_err(|_| CallerError::Trace)?;
        let return_pc = self.registers[usize::from(RA)];
        let stack_pointer = self.registers[SP];
        let (kind, address, return_pc, registers) = match entry {
            Entry::Transaction => {
                if !self.in_block {
                    return Err(CallerError::Transaction(pc));
                }
                self.transactions += 1;
                self.precompiles = 0;
                self.authorizations = 0;
                return Ok(());
            }
            Entry::ValidateBlock => {
                self.in_block = true;
                return Ok(());
            }
            Entry::Arithmetic(arithmetic) => {
                if let Some((call, _)) = self.stack.active_call() {
                    call.work.fields.enter(arithmetic);
                    self.stack
                        .enter(Span::Field(arithmetic), return_pc, stack_pointer);
                }
                return Ok(());
            }
            Entry::Target(kind, address) => (
                kind,
                address,
                return_pc,
                [a0, a1, a2, a3, a4, self.registers[S7]],
            ),
            Entry::Authorization { exit } => {
                let result = self.registers[S5]
                    .checked_sub(1)
                    .ok_or(CallerError::Trace)?;
                (
                    CallKind::Authorization,
                    0,
                    exit,
                    [result, self.registers[S2], 0, 0, 0, 0],
                )
            }
        };
        let (tx, ordinal) = match kind {
            CallKind::Sender => {
                if return_pc != self.abi.sender_return {
                    return Ok(());
                }
                let tx = self.senders;
                self.senders += 1;
                (tx, 0)
            }
            CallKind::Precompile | CallKind::Authorization => {
                let tx = self
                    .transactions
                    .checked_sub(1)
                    .ok_or(CallerError::Transaction(pc))?;
                let count = if kind == CallKind::Precompile {
                    if self.abi.dispatch.checked_add(INSTRUCTION_BYTES) != Some(return_pc) {
                        return Err(CallerError::Dispatch(pc));
                    }
                    &mut self.precompiles
                } else {
                    &mut self.authorizations
                };
                let ordinal = *count;
                *count += 1;
                (tx, ordinal)
            }
        };
        let input = Input::capture(kind, address, registers, &self.memory)?;
        self.stack.enter(
            Span::Call(Box::new(ActiveCall {
                kind,
                address,
                tx,
                ordinal,
                start: self.adapted,
                source_start: self.emitted,
                input,
                work: Work::default(),
            })),
            return_pc,
            stack_pointer,
        );
        Ok(())
    }

    fn leave_scopes(&mut self, pc: u64) -> Result<(), CallerError> {
        while let Some(span) = self.stack.leave(pc, self.registers[SP]) {
            if let Span::Call(call) = span {
                let ActiveCall {
                    kind,
                    address,
                    tx,
                    ordinal,
                    start,
                    source_start,
                    input,
                    work,
                } = *call;
                let interval = [start, self.adapted];
                let identity = input.finish(kind, tx, ordinal, address, &self.memory)?;
                self.records.push(Record {
                    identity,
                    interval,
                    source_interval: [source_start, self.emitted],
                    inclusive_cycles: self.emitted - source_start,
                    exclusive_cycles: work.exclusive_cycles,
                    exclusive_field_cycles: work.exclusive_field_cycles,
                    bigint_classes: work.class_counts,
                    source: if self.census.is_some() {
                        "release"
                    } else {
                        "diagnostic"
                    },
                    cuts: self
                        .census
                        .map_or(Ok(Vec::new()), |census| census.intersections(interval))?,
                    field_ops: (kind == CallKind::Precompile && (0x0a..=0x11).contains(&address))
                        .then_some(work.fields),
                    modexp: input.modexp,
                });
            }
        }
        Ok(())
    }

    fn observe_row(&mut self, row: &SourceTraceRow) -> Result<(), CallerError> {
        let pc = row.pc();
        if pc != self.next_pc {
            return Err(CallerError::Trace);
        }
        if !self.stack.0.is_empty() {
            self.leave_scopes(pc)?;
        }
        if let Some(entry) = self.abi.entries.get(&pc).copied() {
            self.observe_entry(entry, pc)?;
        }
        if pc == self.abi.dispatch
            && !matches!(
                self.abi.entries.get(&row.next_pc()),
                Some(Entry::Target(CallKind::Precompile, _))
            )
        {
            return Err(CallerError::Dispatch(row.next_pc()));
        }
        if let Some(write) = row.registers().rd.filter(|write| write.register != 0) {
            let slot = self
                .registers
                .get_mut(usize::from(write.register))
                .ok_or(CallerError::Trace)?;
            *slot = write.post_value;
        }
        self.next_pc = row.next_pc();
        Ok(())
    }
}

struct Sink<'a, 'b, F> {
    observer: &'a mut Observer<'b>,
    adapter: IncrementalMemoryCallAdapter<'b, F, CallerError>,
    groups: &'a RefCell<Vec<usize>>,
}

impl<F> SourceChunkSink for Sink<'_, '_, F>
where
    F: FnMut(MemoryCallBatch<'_>) -> Result<(), FactEmissionError<CallerError>>,
{
    type Output = ();
    type Error = IncrementalError<CallerError>;

    fn push(&mut self, chunk: SourceChunk) -> Result<(), Self::Error> {
        self.push_with_ports(chunk, Vec::new(), PortCounts::default())
    }

    fn push_with_ports(
        &mut self,
        chunk: SourceChunk,
        mut ports: Vec<PortCycle>,
        _: PortCounts,
    ) -> Result<(), Self::Error> {
        let observer = &mut *self.observer;
        let source_error = IncrementalError::Consumer;
        if observer.emitted != chunk.first_cycle {
            return Err(source_error(CallerError::Trace));
        }
        self.groups.borrow_mut().clear();
        self.adapter.push_with_ports(&chunk, &mut ports)?;
        let groups = self.groups.borrow();
        if groups.len() != chunk.rows.len() {
            return Err(source_error(CallerError::Trace));
        }
        let mut second = chunk.second_words.iter().peekable();
        let mut ports = ports.iter().peekable();
        for (row, &width) in chunk.rows.iter().zip(groups.iter()) {
            observer.observe_row(row).map_err(source_error)?;
            let adapted_end = observer
                .adapted
                .checked_add(width)
                .ok_or(CallerError::Trace)
                .map_err(source_error)?;
            let second_word = second.next_if(|word| word.row == observer.emitted as u64);
            let port = ports.next_if(|port| (observer.adapted..adapted_end).contains(&port.cycle));
            let bigint = port.and_then(|port| match port.call {
                PortCall::Bigint(flavour) => Some(flavour),
                PortCall::Keccak(_) => None,
            });
            if let (Some(flavour), Some(census)) = (bigint, observer.census) {
                let cut = census.position(observer.adapted).map_err(source_error)?;
                observer.cuts[cut][usize::from(flavour.index())] += 1;
            }
            let inline = observer
                .abi
                .ranges
                .as_ref()
                .and_then(|ranges| ranges.at(row.pc()));
            observer.stack.observe(bigint, inline);
            observer
                .memory
                .observe(row, second_word, port)
                .map_err(source_error)?;
            observer.emitted = observer
                .emitted
                .checked_add(1)
                .ok_or(CallerError::Trace)
                .map_err(source_error)?;
            observer.adapted = adapted_end;
        }
        if second.next().is_some() || ports.next().is_some() {
            return Err(source_error(CallerError::Trace));
        }
        Ok(())
    }

    fn finish(self, dimensions: ExecutionDimensions) -> Result<(), Self::Error> {
        let _ = self.adapter.finish()?;
        self.observer
            .leave_scopes(self.observer.next_pc)
            .map_err(IncrementalError::Consumer)?;
        if dimensions.trace_length != self.observer.emitted {
            return Err(IncrementalError::Consumer(CallerError::Trace));
        }
        Ok(())
    }
}

fn reconcile(
    mut observed: Vec<&Identity>,
    mut expected: Vec<Identity>,
    refused: bool,
) -> Result<(), CallerError> {
    observed.sort_unstable();
    expected.sort_unstable();
    if refused {
        let mut expected = expected.iter();
        for identity in observed {
            if !expected.any(|other| other == identity) {
                return Err(CallerError::Independent {
                    kind: identity.kind,
                    tx: identity.tx,
                    call: identity.call,
                    address: identity.address,
                });
            }
        }
        return Ok(());
    }
    if let Some(identity) = observed
        .iter()
        .copied()
        .zip(&expected)
        .find_map(|(observed, expected)| (observed != expected).then_some(observed))
        .or_else(|| observed.get(expected.len()).copied())
        .or_else(|| expected.get(observed.len()))
    {
        return Err(CallerError::Independent {
            kind: identity.kind,
            tx: identity.tx,
            call: identity.call,
            address: identity.address,
        });
    }
    Ok(())
}

#[expect(
    clippy::print_stdout,
    reason = "the caller observer returns a machine-readable receipt"
)]
pub(crate) fn run() -> Result<(), BenchError> {
    let arguments: Vec<_> = std::env::args().skip(2).collect();
    let (elf, input, expected, case_id, census, independent, diagnostic, ranges) =
        match arguments.as_slice() {
            [elf, input, expected, case_id, census, independent, flag, ranges]
                if flag == "--release-ranges" =>
            {
                let census: Census = serde_json::from_slice(&fs::read(census)?)?;
                census.validate()?;
                let ranges: ReleaseRanges = serde_json::from_slice(&fs::read(ranges)?)?;
                (
                    elf,
                    input,
                    expected,
                    case_id,
                    Some(census),
                    independent,
                    None,
                    Some(ranges),
                )
            }
            [elf, input, expected, case_id, flag, independent, sites] if flag == "--diagnostic" => {
                let sites: ImageSites = serde_json::from_slice(&fs::read(sites)?)?;
                (
                    elf,
                    input,
                    expected,
                    case_id,
                    None,
                    independent,
                    Some(sites),
                    None,
                )
            }
            _ => {
                return Err(concat!(
                    "usage: --ethblock-observed-calls ELF INPUT EXPECTED_OUTPUT CASE_ID ",
                    "CENSUS_JSON INDEPENDENT_CALLS_JSON --release-ranges RANGES_JSON, or ",
                    "--diagnostic INDEPENDENT_CALLS_JSON IMAGE_SITES_JSON after CASE_ID"
                )
                .into())
            }
        };
    let independent: Vec<Identity> = serde_json::from_slice(&fs::read(independent)?)?;
    let elf = fs::read(elf)?;
    let framed = postcard::to_stdvec(&fs::read(input)?)?;
    let abi = Abi::resolve(&elf, diagnostic, ranges)?;
    let refused = census.as_ref().is_some_and(|census| census.refused);
    let (memory, _) = block_memory(&elf)?;
    let configuration = Configuration::from_mask(63).ok_or(CallerError::Image)?;
    let program = preprocess_with_configuration(&elf, memory, abi.mode, configuration)?;
    let layout = MemoryLayout::try_new(&program.memory_config)?;
    let mut observer = Observer {
        case_id,
        census: census.as_ref(),
        abi,
        memory: Memory::new(&program.image, &framed, &layout),
        registers: [0; 32],
        stack: ShadowStack::default(),
        records: Vec::new(),
        cuts: vec![
            [0; BigintFlavour::COUNT];
            census.as_ref().map_or(0, |census| census.cuts.len())
        ],
        transactions: 0,
        senders: 0,
        precompiles: 0,
        authorizations: 0,
        in_block: false,
        emitted: 0,
        adapted: 0,
        next_pc: program.entry_pc,
    };
    let groups = RefCell::new(Vec::new());
    let adapter = IncrementalMemoryCallAdapter::new(
        &program.bytecode,
        &program.image,
        layout.clone(),
        program.entry_pc,
        |batch: MemoryCallBatch<'_>| {
            for group in batch
                .facts
                .split_inclusive(|fact| Stride::FULL.is_text_pc(fact.next_pc))
            {
                if group
                    .last()
                    .is_none_or(|fact| !Stride::FULL.is_text_pc(fact.next_pc))
                {
                    return Err(FactEmissionError::Destination(CallerError::Trace));
                }
                groups.borrow_mut().push(group.len());
            }
            Ok(())
        },
    )?;
    let result = trace_source_into(
        elf,
        TraceInputs::new(
            Vec::new(),
            framed.clone(),
            Vec::new(),
            program.memory_config,
        ),
        observer.abi.mode,
        &program.bytecode,
        NonZeroUsize::new(SOURCE_BATCH).ok_or(CallerError::Trace)?,
        Sink {
            observer: &mut observer,
            adapter,
            groups: &groups,
        },
    );
    let (output, panic, trace_complete, typed_error) = match result {
        Ok(TraceOutput { device, .. }) => (device.outputs, device.panic, true, None),
        Err(SourceSinkError::Trace(error)) if refused => {
            observer.leave_scopes(observer.next_pc)?;
            (Vec::new(), false, false, Some(format!("{error:?}")))
        }
        Err(error) => return Err(error.into()),
    };
    let expected = fs::read(expected)?;
    if (!refused
        && (observer.next_pc != observer.abi.success_pc
            || panic
            || expected.len() != 72
            || output.len() != 80
            || output.get(..72) != Some(expected.as_slice())
            || output.get(72..) != Some(&[0; 8])))
        || (refused && !panic && typed_error.is_none())
        || census.as_ref().is_some_and(|census| {
            observer.emitted != census.totals.dynamic_instructions
                || observer.adapted != census.totals.adapted_live_rows
        })
    {
        return Err(CallerError::Trace.into());
    }
    if !refused && (!observer.stack.0.is_empty() || observer.senders != observer.transactions) {
        return Err(CallerError::Unclosed.into());
    }
    if let Some(census) = &census {
        census.reconcile(&observer.cuts)?;
    }
    observer
        .records
        .sort_unstable_by_key(|record| record.interval[0]);
    reconcile(
        observer
            .records
            .iter()
            .map(|record| &record.identity)
            .collect(),
        independent,
        refused,
    )?;
    let exclusive_total = observer
        .records
        .iter()
        .map(|record| record.exclusive_cycles)
        .sum::<usize>();
    let (inclusive_top_level, _) = observer
        .records
        .iter()
        .fold((0, 0), |(count, end), record| {
            let [start, next] = record.source_interval;
            (count + next.saturating_sub(start.max(end)), end.max(next))
        });
    if exclusive_total != inclusive_top_level {
        return Err(CallerError::Unclosed.into());
    }
    let records = observer
        .records
        .iter()
        .map(|record| {
            let mut json = serde_json::to_value(record)?;
            json["case_id"] = json!(observer.case_id);
            Ok(json)
        })
        .collect::<Result<Vec<_>, JsonError>>()?;
    println!(
        "{}",
        json!({
            "records":records, "case_id":observer.case_id,
            "cut_bigint_classes":observer.cuts,
            "complete_release_ranges":observer.abi.ranges.as_ref().map(|ranges| &ranges.complete),
            "summary":{
                "dynamic_instructions":observer.emitted,
                "inclusive_top_level":inclusive_top_level, "exclusive_total":exclusive_total, "reconciled":true,
            },
            "terminal":{"next_pc":observer.next_pc,"panic":panic,"trace_complete":trace_complete},
            "output_hex":hex::encode(output),"emitted_cycles":observer.emitted,"refused":refused,
            "typed_error":typed_error,
        })
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    // keep: (c) each nested cycle goes to exactly one active caller.
    #[test]
    fn observed_calls_attribute_nested_spans_exclusively() -> Result<(), &'static str> {
        use super::{ActiveCall, Arithmetic, CallKind, Input, ShadowStack, Span, Work};

        let call = || {
            Span::Call(Box::new(ActiveCall {
                kind: CallKind::Precompile,
                address: 5,
                tx: 0,
                ordinal: 0,
                start: 0,
                source_start: 0,
                input: Input::default(),
                work: Work::default(),
            }))
        };
        let mut stack = ShadowStack::default();
        stack.enter(call(), 0x10, 0x300);
        stack.enter(Span::Field(Arithmetic::GroupScalar), 0x14, 0x290);
        stack.observe(None, None);
        stack.enter(Span::Field(Arithmetic::Mul), 0x20, 0x280);
        stack.observe(None, None);
        stack.enter(call(), 0x30, 0x200);
        stack.observe(None, None);
        let Some(Span::Call(inner)) = stack.leave(0x30, 0x200) else {
            return Err("missing nested frame");
        };
        assert_eq!(inner.work.exclusive_cycles, 1);
        assert_eq!(inner.work.exclusive_field_cycles, 0);
        stack.observe(None, None);
        assert!(matches!(
            stack.leave(0x20, 0x280),
            Some(Span::Field(Arithmetic::Mul))
        ));
        stack.observe(None, None);
        assert!(matches!(
            stack.leave(0x14, 0x290),
            Some(Span::Field(Arithmetic::GroupScalar))
        ));
        let Some(Span::Call(outer)) = stack.leave(0x10, 0x300) else {
            return Err("missing outer frame");
        };
        assert_eq!(outer.work.exclusive_cycles, 4);
        assert_eq!(outer.work.exclusive_field_cycles, 2);
        Ok(())
    }
}
