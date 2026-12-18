mod memory;
mod occupancy;

use binary_jolt_arith::family::capacity::{
    CapacityError, RecordEntries, RecordEntry, RecordType, SlotSpans,
};
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_arith::TraceExponent;
use binary_jolt_arith::{
    straddle::StraddleCycle, variant::AccessKind, Bytecode, BytecodeRow, CycleFacts, MemoryCall,
    Mode,
};
use binary_jolt_isa::Stride;
use binary_jolt_isa::{PortCall, PortCycle};
use binary_jolt_prover::continuation::{AdmissionCutter, AdmittedCut, ChunkingError};
use binary_jolt_trace::MemoryCallBatch;
use binary_jolt_tracer::SourceChunk;
use binary_jolt_verifier::{
    admission::descriptor::{
        DomainError, RecordKey, RecordLimits, RegistrationDescriptor, GF128_SLOT, INTEGER_SLOT,
        ZBC_SLOT, ZICCLSM_SLOT,
    },
    bitz::plan::IntegerClass,
    statement::Statement,
    whir::WhirBits,
};
use jolt_program::ProgramError;
use memory::{word_address, Memory};
use object::Error as ObjectError;
use occupancy::{bigint_classes, bigint_key, declared, key, static_counts, Families, KECCAK_CALLS};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, VecDeque},
    io::Error as IoError,
    num::TryFromIntError,
    ops::Range,
};
use thiserror::Error;

#[derive(Debug, Error)]
pub(super) enum CensusError {
    #[error("block census geometry: {0}")]
    Geometry(&'static str),
    #[error("cut {cut:?} splits the atomic record {record:?}")]
    SplitRecord {
        cut: Range<usize>,
        record: Range<usize>,
    },
    #[error("block census address outside the aligned guest aperture: {0:#x}")]
    Address(u64),
    #[error("block census cannot resolve ELF symbol {0}")]
    MissingSymbol(&'static str),
    #[error("block census did not observe an allocator cursor write")]
    MissingCursor,
    #[error("block census observed an allocator cursor outside its arena: {0:#x}")]
    ArenaCursor(u64),
    #[error("Xbigint class catalogue differs from the ten active classes of the initial run")]
    BigintCatalogue,
    #[error("block census found an unknown record domain {0:?}")]
    RecordDomain(RecordKey),
    #[error(transparent)]
    Capacity(#[from] CapacityError),
    #[error(transparent)]
    Cutter(#[from] ChunkingError),
    #[error(transparent)]
    Domain(#[from] DomainError),
    #[error(transparent)]
    Io(#[from] IoError),
    #[error(transparent)]
    Elf(#[from] ObjectError),
    #[error(transparent)]
    Program(#[from] ProgramError),
    #[error(transparent)]
    Integer(#[from] TryFromIntError),
}

// No event after a retained boundary belongs to a cut until the cutter advances.
enum Observation {
    Record(RecordKey),
    Keccak(usize),
    Straddle(usize, u8),
    Words(usize, usize),
    Boundary(usize, u64),
}

pub(super) struct BlockCensus<'a> {
    bytecode: &'a Bytecode,
    memory: Memory,
    log_t: u8,
    row_cap: usize,
    max_ram_words: u64,
    limits: RecordLimits,
    cut: Populations,
    cuts: Vec<Value>,
    static_ops: Value,
    emitted_cycles: usize,
    supplied: usize,
    pending: VecDeque<Observation>,
    class_slots: u64,
    p1_domain_bits: u64,
    adapted_rows: usize,
    adapted_instructions: usize,
    cut_start: usize,
    cut_source_start: usize,
    pc_start: u64,
    source_next_pc: u64,
    adapted_next_pc: u64,
}

#[derive(Default)]
struct Populations {
    domains: BTreeMap<RecordKey, usize>,
    families: Families,
    keccak: [usize; KECCAK_CALLS.len()],
    straddles: BTreeMap<(usize, u8), usize>,
}

impl Populations {
    fn raw(&self, source_interval: Range<usize>) -> Value {
        let record_domains: Vec<_> = self.domains.iter().map(|(key, &records)| {
            json!({"component_slot": key.component_slot, "class_id": key.class_id, "records": records})
        }).collect();
        let straddle_pairs: Vec<_> = self.straddles.iter().map(|(&(opcode_id, offset), &records)| {
            json!({"opcode_id": opcode_id, "offset": offset, "records": records})
        }).collect();
        json!({
            "record_domains": record_domains, "keccak_calls": self.keccak,
            "straddle_pairs": straddle_pairs, "source_interval": [source_interval.start, source_interval.end],
        })
    }

    fn record(&mut self, key: RecordKey) -> Result<(), CensusError> {
        let count = self.domains.entry(key).or_default();
        *count = add(*count, 1)?;
        self.families.observe(key, 1)
    }

    fn count(&self, key: RecordKey) -> usize {
        self.domains.get(&key).copied().unwrap_or_default()
    }
}

impl<'a> BlockCensus<'a> {
    pub(super) fn new(
        elf: &[u8],
        bytecode: &'a Bytecode,
        statement: &Statement,
        entry_pc: u64,
        trace: TraceExponent,
        row: &RegistrationDescriptor,
    ) -> Result<Self, CensusError> {
        occupancy::check_catalogue()?;
        let configuration = bytecode.configuration();
        if configuration != row.fields().configuration || configuration.mask() != 63 {
            return Err(CensusError::Geometry(
                "block census requires the scoped configuration",
            ));
        }
        let log_t = trace.get();
        let ram_sizes = row.fields().sizes.ram_bits;
        let max_ram_words = (63_u32.checked_sub(ram_sizes.leading_zeros()))
            .and_then(|bits| 1_u64.checked_shl(bits))
            .ok_or(CensusError::Geometry("no RAM exponent"))?;
        let memory = Memory::new(elf, statement.device.memory_layout.clone())?;
        Ok(Self {
            bytecode,
            memory,
            log_t,
            row_cap: trace.cycles(),
            max_ram_words,
            limits: row.record_limits(log_t)?,
            cut: Populations::default(),
            cuts: Vec::new(),
            static_ops: static_counts(elf, configuration)?,
            emitted_cycles: 0,
            supplied: 0,
            pending: VecDeque::new(),
            class_slots: 0,
            p1_domain_bits: 0,
            adapted_rows: 0,
            adapted_instructions: 0,
            cut_start: 0,
            cut_source_start: 0,
            pc_start: entry_pc,
            source_next_pc: entry_pc,
            adapted_next_pc: entry_pc,
        })
    }

    pub(super) fn observe_source(
        &mut self,
        chunk: &SourceChunk,
        ports: &[PortCycle],
    ) -> Result<(), CensusError> {
        if chunk.first_cycle != self.emitted_cycles
            || chunk
                .rows
                .first()
                .is_some_and(|row| row.pc() != self.source_next_pc)
        {
            return Err(CensusError::Geometry(
                "source batches do not cover the trace",
            ));
        }
        self.memory.source(chunk, ports)?;
        self.emitted_cycles = add(self.emitted_cycles, chunk.rows.len())?;
        if let Some(last) = chunk.rows.last() {
            self.source_next_pc = last.next_pc();
        }
        Ok(())
    }

    pub(super) fn terminal_next_pc(&self) -> u64 {
        self.source_next_pc
    }

    pub(super) fn observe_batch(
        &mut self,
        batch: MemoryCallBatch<'_>,
        cutter: &mut AdmissionCutter<'_, WhirBits>,
    ) -> Result<(), CensusError> {
        let mut ports = batch.ports.iter().peekable();
        let mut straddles = batch.straddles.iter().peekable();
        cutter.queue_ports(batch.ports, batch.straddles)?;
        for facts in batch
            .facts
            .split_inclusive(|fact| Stride::FULL.is_text_pc(fact.next_pc))
        {
            let last = facts
                .last()
                .ok_or(CensusError::Geometry("empty instruction expansion"))?;
            let end = add(self.supplied, facts.len())?;
            let group = self.supplied..end;
            if !Stride::FULL.is_text_pc(last.next_pc) {
                return Err(CensusError::Geometry(
                    "adapter split an instruction expansion",
                ));
            }
            let port = ports.next_if(|port| port.cycle < end);
            let straddle = straddles.next_if(|straddle| straddle.cycle < end);
            if ports.peek().is_some_and(|port| port.cycle < end)
                || straddles
                    .peek()
                    .is_some_and(|straddle| straddle.cycle < end)
                || port.is_some() && straddle.is_some()
            {
                return Err(CensusError::Geometry(
                    "multiple port records in one instruction",
                ));
            }
            for &fact in facts {
                let mut closed = cutter.push(fact)?;
                while let Some(cut) = closed {
                    let cut_end = add(self.cut_start, cut.rows)?;
                    self.commit_through(cut_end)?;
                    let basis = if cut_end == group.start {
                        self.limit(&cut, facts, port, straddle)?
                    } else {
                        None
                    };
                    self.close(cut, false, basis)?;
                    closed = cutter.drain()?;
                }
            }
            self.commit_through(cutter.candidate_end().unwrap_or(group.start))?;
            self.observe_group(facts, &group, port, straddle)?;
            self.pending
                .push_back(Observation::Boundary(end, last.next_pc));
            self.supplied = end;
        }
        if ports.next().is_some() || straddles.next().is_some() {
            return Err(CensusError::Geometry("adapted sidecar outside its batch"));
        }
        Ok(())
    }

    fn commit_through(&mut self, end: usize) -> Result<(), CensusError> {
        if end < self.adapted_rows || end > self.supplied {
            return Err(CensusError::Geometry("out-of-order admitted boundary"));
        }
        while self.adapted_rows < end {
            match self
                .pending
                .pop_front()
                .ok_or(CensusError::Geometry("missing observed boundary"))?
            {
                Observation::Record(key) => self.cut.record(key)?,
                Observation::Keccak(i) => {
                    let count = self
                        .cut
                        .keccak
                        .get_mut(i)
                        .ok_or(CensusError::Geometry("Keccak call kind"))?;
                    *count = add(*count, 1)?;
                }
                Observation::Straddle(kind, offset) => {
                    let count = self.cut.straddles.entry((kind, offset)).or_default();
                    *count = add(*count, 1)?;
                }
                Observation::Words(first, count) => {
                    for word in first..add(first, count)? {
                        let _ = self.memory.cut_words.mark(word)?;
                    }
                }
                Observation::Boundary(next, pc) => {
                    if next > end {
                        return Err(CensusError::Geometry(
                            "admitted boundary splits an instruction",
                        ));
                    }
                    self.adapted_rows = next;
                    self.adapted_next_pc = pc;
                    self.adapted_instructions = add(self.adapted_instructions, 1)?;
                }
            }
        }
        Ok(())
    }

    fn row(&self, fact: &CycleFacts) -> Result<&'a BytecodeRow, CensusError> {
        self.bytecode
            .rows()
            .get(usize::try_from(fact.bytecode_index)?)
            .ok_or(CensusError::Geometry("adapted bytecode index"))
    }

    fn observe_group(
        &mut self,
        facts: &[CycleFacts],
        group: &Range<usize>,
        port: Option<&PortCycle>,
        straddle: Option<&StraddleCycle>,
    ) -> Result<(), CensusError> {
        for (offset, fact) in facts.iter().enumerate() {
            let row = self.row(fact)?;
            let cycle = add(group.start, offset)?;
            if let Some(record) = row_record(row)? {
                self.pending.push_back(Observation::Record(record));
            }
            if port.is_some_and(|port| port.cycle == cycle)
                != matches!(
                    row.call,
                    Some(MemoryCall::Bigint(_) | MemoryCall::Keccak(_))
                )
            {
                return Err(CensusError::Geometry("port call and adapted row disagree"));
            }
            if row.variant.is_some_and(|v| v.access().is_some())
                && straddle.is_none_or(|event| event.cycle != cycle)
            {
                self.pending
                    .push_back(Observation::Words(usize::try_from(fact.ram_word_index)?, 1));
            }
        }
        if let Some(port) = port {
            let local = rebase_port(port, self.cut_start..group.end)?
                .ok_or(CensusError::Geometry("port outside admitted cut"))?;
            if add(self.cut_start, local)? < group.start {
                return Err(CensusError::Geometry("adapted port order"));
            }
            let offset = port
                .cycle
                .checked_sub(group.start)
                .ok_or(CensusError::Geometry("port row position"))?;
            let fact = facts
                .get(offset)
                .ok_or(CensusError::Geometry("port row position"))?;
            let row = self.row(fact)?;
            match (port.call, row.call) {
                (PortCall::Keccak(kind), Some(MemoryCall::Keccak(flavour))) if kind == flavour => {
                    self.pending.push_back(Observation::Keccak(kind.index()));
                }
                (PortCall::Bigint(kind), Some(MemoryCall::Bigint(flavour))) if kind == flavour => {}
                _ => return Err(CensusError::Geometry("adapted port flavour")),
            }
            for words in &port.ports {
                self.pending.push_back(Observation::Words(
                    self.memory.word_index(words.first_address)?,
                    words.pre_words.len(),
                ));
            }
        }
        if let Some(straddle) = straddle {
            let span = straddle.cycle..add(straddle.cycle, 1)?;
            if clip_record(span, self.cut_start..group.end)?.is_none()
                || straddle.cycle < group.start
                || straddle.words.pre_words.len() != 2
            {
                return Err(CensusError::Geometry("adapted straddle geometry"));
            }
            self.pending
                .push_back(Observation::Record(straddle_key(straddle)?));
            self.pending.push_back(Observation::Straddle(
                straddle.pair.kind.index(),
                straddle.pair.offset,
            ));
            self.pending.push_back(Observation::Words(
                self.memory.word_index(straddle.words.first_address)?,
                2,
            ));
        }
        Ok(())
    }

    fn limit(
        &self,
        cut: &AdmittedCut,
        facts: &[CycleFacts],
        port: Option<&PortCycle>,
        straddle: Option<&StraddleCycle>,
    ) -> Result<Option<Value>, CensusError> {
        let mut exceeded = Vec::new();
        let rows = add(cut.rows, facts.len())?;
        if rows > self.row_cap {
            exceeded.push(json!({"kind": "rows", "cap": self.row_cap, "attempted": rows}));
        }
        let mut words = cut.accessed_ram_words();
        let sidecar = port
            .into_iter()
            .flat_map(|port| &port.ports)
            .chain(straddle.into_iter().map(|event| &event.words));
        for lane in sidecar {
            let last = lane
                .pre_words
                .len()
                .checked_sub(1)
                .ok_or(CensusError::Geometry("empty RAM port"))?;
            let address = word_address(lane.first_address, last)?;
            words = words.max(u64::try_from(add(self.memory.word_index(address)?, 1)?)?);
        }
        let mut next = Populations::default();
        for fact in facts {
            words = words.max(
                fact.ram_word_index
                    .checked_add(1)
                    .ok_or(CensusError::Geometry("adapted RAM extent"))?,
            );
            if let Some(record) = row_record(self.row(fact)?)? {
                next.record(record)?;
            }
        }
        if let Some(event) = straddle {
            next.record(straddle_key(event)?)?;
        }
        if words > self.max_ram_words {
            exceeded
                .push(json!({"kind": "ram_extent", "cap": self.max_ram_words, "attempted": words}));
        }
        let limits = &self.limits;
        for (record, cap) in limits.partitioned_domains() {
            let attempted = add(self.cut.count(record), next.count(record))?;
            if u64::try_from(attempted)? > cap {
                exceeded.push(json!({
                    "kind": "record", "component_slot": record.component_slot,
                    "class_id": record.class_id, "cap": cap, "attempted": attempted,
                }));
            }
        }
        let m_records = add(self.cut.families.m, next.families.m)?;
        if u64::try_from(m_records)? > limits.m_records {
            exceeded
                .push(json!({"kind": "m_total", "cap": limits.m_records, "attempted": m_records}));
        }
        if exceeded.len() == 1 {
            Ok(exceeded.pop())
        } else {
            Ok(None)
        }
    }

    fn close(
        &mut self,
        cut: AdmittedCut,
        terminal: bool,
        limit: Option<Value>,
    ) -> Result<(), CensusError> {
        let end = add(self.cut_start, cut.rows)?;
        if end != self.adapted_rows {
            return Err(CensusError::Geometry(
                "admitted cut differs from the observed interval",
            ));
        }
        let log_ram = cut
            .log_K_ram()
            .ok_or(CensusError::Geometry("missing joint RAM exponent"))?;
        let ram_extent = cut.accessed_ram_words();
        let role = match (self.cuts.is_empty(), terminal) {
            (true, false) => "first",
            (false, false) => "middle",
            (false, true) => "last",
            (true, true) => "single",
        };
        let limit_basis = if terminal {
            "terminal"
        } else if limit.is_some() {
            "derived"
        } else {
            "unobserved"
        };
        let limit = if terminal {
            Some(json!({"kind": "terminal"}))
        } else {
            limit
        };
        let straddles = self
            .cut
            .straddles
            .iter()
            .map(|(&(kind, offset), &records)| {
                let opcode = AccessKind::ALL
                    .get(kind)
                    .ok_or(CensusError::Geometry("unknown straddle opcode"))?;
                Ok(json!({
                    "opcode": format!("{opcode:?}"), "width": opcode.width(), "offset": offset,
                    "records": records, "words": add(records, records)?,
                }))
            })
            .collect::<Result<Vec<_>, CensusError>>()?;
        let keccak: Value = KECCAK_CALLS
            .into_iter()
            .zip(self.cut.keccak)
            .map(|(kind, count)| (format!("{kind:?}"), json!(count)))
            .collect();
        let (exponents, wire_census_exponents) = self
            .cut
            .families
            .exponents(self.bytecode.configuration(), self.cut.keccak)?;
        let mut counts = [0u32; RecordType::COUNT];
        for (&key, &count) in &self.cut.domains {
            let ty = key.record_type().ok_or(CensusError::RecordDomain(key))?;
            counts[usize::from(ty.id())] = u32::try_from(count)?;
        }
        let mut capacities = [0; RecordType::COUNT];
        let declaration = cut
            .declared_profile()
            .ok_or(CensusError::Geometry("missing profile declaration"))?;
        for (ty, capacity) in declaration.iter() {
            capacities[usize::from(ty.id())] = capacity;
        }
        if counts
            .iter()
            .zip(capacities)
            .any(|(&count, cap)| count > cap)
        {
            return Err(CensusError::Geometry(
                "observed records exceed the declared profile",
            ));
        }
        let entries = declaration
            .iter()
            .map(|(ty, b)| {
                RecordEntry::new(
                    ty,
                    b,
                    ty.has_count().then_some(counts[usize::from(ty.id())]),
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let spans = SlotSpans::new(&RecordEntries::new(entries)?);
        let class_slots = spans.assigned_slots();
        let p1_domain_bits = spans.log_bits().map_or(0, |log| 1u64 << log);
        self.class_slots += class_slots;
        self.p1_domain_bits += p1_domain_bits;
        cut.successor?;
        let touched_words = self.memory.close_cut(terminal)?;
        self.cuts.push(json!({
            "capacities": capacities.as_slice(), "class_slots":class_slots, "p1_domain_bits":p1_domain_bits,
            "ordinal": self.cuts.len(), "counts": counts.as_slice(), "role": role, "scoped_role": "base",
            "interval": [self.cut_start, end], "live_rows": cut.rows,
            "log_t": self.log_t, "padded_rows": self.row_cap,
            "pc_start": self.pc_start, "pc_end": self.adapted_next_pc,
            "ram_exponents": {"admission": log_ram},
            "ram_access_extent_words": ram_extent,
            "touched_words": touched_words, "limit": limit, "limit_basis": limit_basis,
            "terminal": terminal, "family_vector": self.cut.families.counts()?,
            "bigint_classes": bigint_classes(|key| self.cut.count(key)),
            "reserved_classes": {"23": 0, "24": 0, "25": 0},
            "straddles": straddles, "keccak_calls": keccak,
            "census_exponents": exponents, "wire_census_exponents": wire_census_exponents,
            "raw_observer": self.cut.raw(self.cut_source_start..self.adapted_instructions),
        }));
        self.cut_start = end;
        self.cut_source_start = self.adapted_instructions;
        self.pc_start = self.adapted_next_pc;
        self.cut = Populations::default();
        Ok(())
    }

    pub(super) fn drain_eof(
        &mut self,
        cutter: &mut AdmissionCutter<'_, WhirBits>,
        cap: u32,
    ) -> Result<(), CensusError> {
        loop {
            let cut = cutter.finish_next()?;
            let end = add(self.cut_start, cut.rows)?;
            self.commit_through(end)?;
            let terminal = cut.is_terminal();
            if terminal != (end == self.supplied) {
                return Err(CensusError::Geometry(
                    "terminal cut differs from supplied rows",
                ));
            }
            self.close(cut, terminal, None)?;
            if terminal {
                break;
            }
        }
        if self.cuts.len() > cap as usize {
            return Err(CensusError::Geometry(
                "scoped census exceeds the continuation cap",
            ));
        }
        if self.adapted_instructions != self.emitted_cycles
            || self.adapted_next_pc != self.source_next_pc
        {
            return Err(CensusError::Geometry("source and adapted coverage differ"));
        }
        Ok(())
    }

    pub(super) fn report(
        &self,
        framed_advice_bytes: usize,
        refused: bool,
    ) -> Result<Value, CensusError> {
        // A refusal may precede the guest's first stack or allocator write.
        let memory = match self.memory.json(framed_advice_bytes, self.cuts.len()) {
            Ok(memory) => memory,
            Err(error) if refused => json!({
                "unavailable": error.to_string(), "chunks": {"used": self.cuts.len()},
            }),
            Err(error) => return Err(error),
        };
        let padded_rows = self
            .row_cap
            .checked_mul(self.cuts.len())
            .ok_or(CensusError::Geometry("aggregate padded rows"))?;
        let configuration = self.bytecode.configuration();
        Ok(json!({
            "terminal_next_pc": self.terminal_next_pc(), "emitted_cycles": self.emitted_cycles,
            "census": {
                "refused": refused,
                "declared": declared(configuration), "static_ops": self.static_ops,
                "static_zicclsm_basis": "scalar ELF instructions capable of a straddle",
                "totals": {"class_slots": self.class_slots, "p1_domain_bits": self.p1_domain_bits,
                    "dynamic_instructions": self.cut_source_start, "adapted_live_rows": self.cut_start, "padded_rows": padded_rows},
                "cuts": self.cuts, "coverage": {"exact": !refused, "split_records": 0},
            },
            "memory": memory,
        }))
    }
}

pub(super) fn row_record(row: &BytecodeRow) -> Result<Option<RecordKey>, CensusError> {
    Ok(match (row.call, row.mode) {
        (Some(MemoryCall::Keccak(call)), _) => Some(RecordKey::keccak(KeccakPartition::of(call))),
        (Some(MemoryCall::Bigint(kind)), _) => Some(bigint_key(PortCall::Bigint(kind))?),
        (None, Some(Mode::Mul(opcode))) => {
            Some(key(INTEGER_SLOT, IntegerClass::of_opcode(opcode) as u16))
        }
        (None, Some(Mode::Gf(i))) if Stride::FULL.is_text_pc(row.pc) => {
            Some(key(GF128_SLOT, u16::from(i)))
        }
        (None, Some(Mode::Cl(i))) => Some(key(ZBC_SLOT, u16::from(i))),
        (None, Some(Mode::Gf(_)) | None) => None,
    })
}

pub(super) fn straddle_key(straddle: &StraddleCycle) -> Result<RecordKey, CensusError> {
    let index = RecordType::straddle(straddle.pair)
        .and_then(RecordType::straddle_index)
        .ok_or(CensusError::Geometry("unknown straddle pair"))?;
    Ok(key(ZICCLSM_SLOT, u16::try_from(index)?))
}

fn add(left: usize, right: usize) -> Result<usize, CensusError> {
    left.checked_add(right)
        .ok_or(CensusError::Geometry("observation count overflow"))
}

fn clip_record(
    record: Range<usize>,
    cut: Range<usize>,
) -> Result<Option<Range<usize>>, CensusError> {
    if record.is_empty() || cut.is_empty() {
        return Err(CensusError::Geometry("empty record or cut range"));
    }
    if record.end <= cut.start || record.start >= cut.end {
        return Ok(None);
    }
    if record.start < cut.start || record.end > cut.end {
        return Err(CensusError::SplitRecord { cut, record });
    }
    Ok(Some(record.start - cut.start..record.end - cut.start))
}

fn rebase_port(port: &PortCycle, cut: Range<usize>) -> Result<Option<usize>, CensusError> {
    let span = port.cycle..add(port.cycle, 1)?;
    Ok(clip_record(span, cut)?.map(|range| range.start))
}

#[cfg(test)]
mod tests;
