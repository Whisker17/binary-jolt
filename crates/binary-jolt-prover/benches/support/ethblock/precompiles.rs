//! Inclusive attribution over the portable block guest's streamed source trace.

use super::{block_memory, BenchError, Instruction};
use crate::ethblock_config::SOURCE_BATCH;
use binary_jolt_arith::{integer::MOpcode, Addon, Bytecode, Configuration, CycleFacts, Stride};
use binary_jolt_isa::{
    bigint_from_key, decode_elf_with_mode, BigintFlavour, DecodeMode, PortCall, PortCounts,
    PortCycle, INSTRUCTION_BYTES,
};
use binary_jolt_trace::{preprocess_with_configuration, trace_source_into};
use binary_jolt_tracer::{SourceChunk, SourceChunkSink};
use common::jolt_device::MemoryConfig;
use jolt_program::execution::{ExecutionDimensions, TraceInputs, TraceOutput};
use jolt_riscv::{SourceInstruction, SourceInstructionKind as Kind};
use object::{File as ObjectFile, Object, ObjectSymbol, SymbolKind};
use serde_json::{json, Value};
use std::{collections::BTreeMap, io::Error as IoError, num::NonZeroUsize};

mod ethblock_bigint;
mod ethblock_function_profile;
pub(crate) mod observed_calls;
use ethblock_bigint::{record_domains, BigintCensus};
use ethblock_function_profile::{FunctionProfile, RowOwner};

const RA: u8 = 1;
const T0: u8 = 5;

// Rust v0 module/function suffixes, independent of crate disambiguators.
const TARGETS: &[(&str, &[&str])] = &[
    ("0x01", &["9secp256k120ecrecover_precompile"]),
    ("0x02", &["4hash17sha256_precompile"]),
    ("0x03", &["4hash20ripemd160_precompile"]),
    (
        "0x05",
        &[
            "6modexp16osaka_precompile",
            "6modexp17berlin_precompile",
            "6modexp20byzantium_precompile",
        ],
    ),
    (
        "0x06",
        &["5bn2543add12istanbul_add", "5bn2543add13byzantium_add"],
    ),
    (
        "0x07",
        &["5bn2543mul12istanbul_mul", "5bn2543mul13byzantium_mul"],
    ),
    (
        "0x08",
        &["5bn2544pair13istanbul_pair", "5bn2544pair14byzantium_pair"],
    ),
    ("0x09", &["6blake217blake2_precompile"]),
    ("0x0a", &["20kzg_point_evaluation14kzg_precompile"]),
    ("0x0b", &["9bls12_3816g1_add17g1_add_precompile"]),
    ("0x0c", &["9bls12_3816g1_msm17g1_msm_precompile"]),
    ("0x0d", &["9bls12_3816g2_add17g2_add_precompile"]),
    ("0x0e", &["9bls12_3816g2_msm17g2_msm_precompile"]),
    ("0x0f", &["9bls12_3817pairing18pairing_precompile"]),
    (
        "0x10",
        &["9bls12_38112map_fp_to_g123map_fp_to_g1_precompile"],
    ),
    (
        "0x11",
        &["9bls12_38113map_fp2_to_g224map_fp2_to_g2_precompile"],
    ),
    ("0x100", &["9secp256r127p256verify_osaka_precompile"]),
    (
        "sender_verification",
        // alloy's free function dispatches to this provider impl, the only copy in the Xbigint guest.
        &[
            "6crypto9secp256k135verify_and_compute_signer_unchecked",
            "14CryptoProvider35verify_and_compute_signer_unchecked",
        ],
    ),
    (
        "authorization_recover_signer",
        &["6crypto9secp256k124recover_signer_unchecked"],
    ),
    (
        "authorization_recover_authority",
        &["19SignedAuthorization17recover_authority"],
    ),
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Scope {
    Target(usize),
    Field(&'static str),
    Phase(&'static str),
}

impl Scope {
    fn is_signature(self) -> bool {
        let Self::Target(index) = self else {
            return false;
        };
        matches!(
            TARGETS[index].0,
            "0x01"
                | "sender_verification"
                | "authorization_recover_signer"
                | "authorization_recover_authority"
        )
    }
}

fn classify(name: &str) -> Option<Scope> {
    if ["15revm_precompile", "15alloy_consensus", "13alloy_eip7702"]
        .iter()
        .any(|krate| name.contains(krate))
    {
        if let Some(target) = TARGETS
            .iter()
            .position(|(_, suffixes)| suffixes.iter().any(|suffix| name.ends_with(suffix)))
        {
            return Some(Scope::Target(target));
        }
    }
    if name.contains("4k256") && name.ends_with("16verify_prehashed") {
        return Some(Scope::Phase("k256.verify_prehashed"));
    }
    if name.contains("4k256") && name.ends_with("10arithmetic3mul7lincomb") {
        return Some(Scope::Phase("k256.lincomb"));
    }
    if name == "native_keccak256" {
        return Some(Scope::Phase("native_keccak256"));
    }
    if name.contains("15revm_precompile") && name.ends_with("9secp256k14k2569ecrecover") {
        return Some(Scope::Phase("revm.ecrecover"));
    }
    if let Some(operation) = name.strip_prefix("rustsecp256k1_v0_10_0_") {
        let field = match operation {
            "fe_impl_mul" => "libsecp256k1.base.mul",
            "fe_impl_sqr" => "libsecp256k1.base.square",
            "fe_impl_inv" => "libsecp256k1.base.inverse",
            "fe_impl_inv_var" => "libsecp256k1.base.inverse_var",
            "fe_impl_add" => "libsecp256k1.base.add",
            "fe_impl_add_int" => "libsecp256k1.base.add_int",
            "fe_impl_negate_unchecked" => "libsecp256k1.base.negate",
            "fe_impl_mul_int_unchecked" => "libsecp256k1.base.mul_int",
            "fe_impl_half" => "libsecp256k1.base.half",
            "fe_impl_normalize" => "libsecp256k1.base.normalize",
            "fe_impl_normalize_var" => "libsecp256k1.base.normalize_var",
            "fe_impl_normalize_weak" => "libsecp256k1.base.normalize_weak",
            "fe_impl_normalizes_to_zero" => "libsecp256k1.base.normalizes_to_zero",
            "fe_impl_normalizes_to_zero_var" => "libsecp256k1.base.normalizes_to_zero_var",
            "scalar_mul" => "libsecp256k1.scalar.mul",
            "scalar_inverse" => "libsecp256k1.scalar.inverse",
            "scalar_inverse_var" => "libsecp256k1.scalar.inverse_var",
            "scalar_add" => "libsecp256k1.scalar.add",
            "scalar_negate" => "libsecp256k1.scalar.negate",
            "scalar_mul_shift_var" => "libsecp256k1.scalar.mul_shift_var",
            _ => return None,
        };
        return Some(Scope::Field(field));
    }
    if name.contains("4k25610arithmetic10projective") {
        if name.ends_with("15ProjectivePoint3add") {
            return Some(Scope::Field("k256.projective.add"));
        }
        if name.ends_with("15ProjectivePoint6double") {
            return Some(Scope::Field("k256.projective.double"));
        }
        if name.ends_with("15ProjectivePoint12endomorphism") {
            return Some(Scope::Field("k256.projective.endomorphism"));
        }
    }
    let field = if name.contains("4k25610arithmetic") {
        match () {
            () if name.ends_with("12FieldElement6square") => "k256.base.square",
            () if name.ends_with("12FieldElement6invert") => "k256.base.inverse",
            () if name.ends_with("6Scalar3mul") => "k256.scalar.mul",
            () if name.ends_with("6Scalar6invert") || name.ends_with("6Invert14invert_vartime") => {
                "k256.scalar.inverse"
            }
            () => return None,
        }
    } else if name.contains("4p25610arithmetic") {
        match () {
            () if name.ends_with("10field_impl6fe_mul") => "p256.base.mul_or_square",
            () if name.ends_with("12FieldElement16invert_unchecked")
                || name.ends_with("2ff5Field6invert") =>
            {
                "p256.base.inverse"
            }
            () if name.ends_with("6Scalar8multiply") => "p256.scalar.mul",
            () if name.ends_with("6Invert14invert_vartime") => "p256.scalar.inverse",
            () => return None,
        }
    } else if name.contains("11MontBackend") {
        let operation = if name.contains("10mul_assign") {
            0
        } else if name.contains("15square_in_place") {
            1
        } else if name.contains("7inverse") {
            2
        } else {
            return None;
        };
        let names = match () {
            () if name.contains("9ark_bn2546fields2fq8FqConfig") => {
                ["bn254.base.mul", "bn254.base.square", "bn254.base.inverse"]
            }
            () if name.contains("9ark_bn2546fields2fr8FrConfig") => [
                "bn254.scalar.mul",
                "bn254.scalar.square",
                "bn254.scalar.inverse",
            ],
            () if name.contains("13ark_bls12_3816fields2fq8FqConfig") => [
                "bls12_381.base.mul",
                "bls12_381.base.square",
                "bls12_381.base.inverse",
            ],
            () if name.contains("13ark_bls12_3816fields2fr8FrConfig") => [
                "bls12_381.scalar.mul",
                "bls12_381.scalar.square",
                "bls12_381.scalar.inverse",
            ],
            () => return None,
        };
        names[operation]
    } else {
        return None;
    };
    Some(Scope::Field(field))
}

struct Symbol {
    scope: Scope,
    name: String,
    start: u64,
    end: u64,
}

impl Symbol {
    fn resolve(elf: &[u8], require_targets: bool) -> Result<BTreeMap<u64, Self>, BenchError> {
        let object = ObjectFile::parse(elf)?;
        let mut symbols = BTreeMap::new();
        let mut resolved = [false; TARGETS.len()];
        for symbol in object
            .symbols()
            .filter(|s| s.kind() == SymbolKind::Text && s.is_definition())
        {
            let name = symbol.name()?;
            let Some(scope) = classify(name) else {
                continue;
            };
            let start = symbol.address();
            let end = start
                .checked_add(symbol.size())
                .filter(|&end| end > start)
                .ok_or("invalid attribution symbol range")?;
            if let Scope::Target(target) = scope {
                resolved[target] = true;
            }
            if let Some(previous) = symbols.insert(
                start,
                Self {
                    scope,
                    name: name.to_owned(),
                    start,
                    end,
                },
            ) {
                if previous.scope != scope || previous.end != end {
                    return Err(format!("ambiguous attribution symbol at {start:#x}").into());
                }
            }
        }
        if require_targets {
            for (present, (target, _)) in resolved.into_iter().zip(TARGETS) {
                if !present {
                    return Err(format!("ELF has no attribution entry for {target}").into());
                }
            }
        }
        Ok(symbols)
    }
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct Work {
    cycles: u64,
    source_m: [u64; 3],
    live_m: [u64; 3],
    keccak: u64,
}

impl Work {
    fn since(self, start: Self) -> Self {
        Self {
            cycles: self.cycles - start.cycles,
            source_m: std::array::from_fn(|i| self.source_m[i] - start.source_m[i]),
            live_m: std::array::from_fn(|i| self.live_m[i] - start.live_m[i]),
            keccak: self.keccak - start.keccak,
        }
    }

    fn add(&mut self, other: Self) {
        self.cycles += other.cycles;
        self.keccak += other.keccak;
        for (total, count) in self.source_m.iter_mut().zip(other.source_m) {
            *total += count;
        }
        for (total, count) in self.live_m.iter_mut().zip(other.live_m) {
            *total += count;
        }
    }

    fn report(self) -> Value {
        let m = |[mul, mulhu, other]: [u64; 3]| json!({"MUL": mul, "MULHU": mulhu, "other": other});
        json!({"cycles":self.cycles, "source_m":m(self.source_m),
            "live_m":m(self.live_m), "keccak_permutations":self.keccak})
    }
}

fn m_group(opcode: MOpcode) -> usize {
    match opcode {
        MOpcode::MUL => 0,
        MOpcode::MULHU => 1,
        _ => 2,
    }
}

#[derive(Clone, Copy, Default)]
enum Transfer {
    #[default]
    Other,
    Link(u8),
    Return(u8),
    Jump,
}

#[derive(Default)]
struct RowInfo {
    transfer: Transfer,
    source_m: Option<usize>,
    live_m: Option<usize>,
    entry: Option<Scope>,
    owner: RowOwner,
    bigint: Option<BigintFlavour>,
}

impl RowInfo {
    fn new(
        instruction: &SourceInstruction,
        bytecode: &Bytecode,
        symbols: &BTreeMap<u64, Symbol>,
        profile: Option<&FunctionProfile>,
    ) -> Result<Self, IoError> {
        let row = instruction.row();
        if row.is_compressed || !Stride::FULL.is_text_pc(row.address as u64) {
            return Err(IoError::other(
                "attribution requires aligned RV64 instructions",
            ));
        }
        let transfer = match (instruction.kind(), row.operands.rd, row.operands.rs1) {
            (Kind::JAL | Kind::JALR, Some(reg @ (RA | T0)), _) => Transfer::Link(reg),
            (Kind::JALR, Some(0), Some(reg @ (RA | T0))) if row.operands.imm == 0 => {
                Transfer::Return(reg)
            }
            (Kind::JAL | Kind::JALR, _, _) => Transfer::Jump,
            _ => Transfer::Other,
        };
        let m = Instruction::new(instruction, bytecode)?;
        Ok(Self {
            transfer,
            source_m: m.source_m.map(m_group),
            live_m: m.live_m.map(|(opcode, _)| m_group(opcode)),
            entry: symbols
                .get(&(row.address as u64))
                .map(|symbol| symbol.scope),
            owner: profile.map_or_else(RowOwner::default, |profile| {
                profile.row_owner(row.address as u64)
            }),
            bigint: row.inline.and_then(bigint_from_key),
        })
    }
}

#[derive(Default)]
struct Detail {
    entries: u64,
    outer_entries: u64,
    outer: Work,
}

#[derive(Default)]
struct Call {
    work: Work,
    details: BTreeMap<&'static str, Detail>,
}

#[derive(Default)]
struct ShadowStack {
    frames: Vec<Frame>,
    spans: Vec<Span>,
    completed: [Vec<Call>; TARGETS.len()],
    work: Work,
    inside: Work,
    mismatches: u64,
    incomplete_spans: u64,
    mismatch_examples: Vec<(u64, u64, Option<u64>)>,
    jumped: bool,
    transfer: Transfer,
    profile: Option<FunctionProfile>,
}

struct Frame {
    return_pc: u64,
    link_register: u8,
    span_base: usize,
}

struct Span {
    scope: Scope,
    entry_pc: u64,
    start: Work,
    call: Call,
}

impl ShadowStack {
    fn observe(&mut self, pc: u64, next_pc: u64, info: &RowInfo, keccak: bool) {
        if let Some(scope) = info.entry {
            self.enter(pc, scope);
        }
        if let Some(profile) = &mut self.profile {
            profile.observe(info.owner, self.frames.len(), self.transfer, self.jumped);
        }
        self.work.cycles += 1;
        self.work.keccak += u64::from(keccak);
        if let Some(i) = info.source_m {
            self.work.source_m[i] += 1;
        }
        if let Some(i) = info.live_m {
            self.work.live_m[i] += 1;
        }
        self.transfer = info.transfer;
        self.jumped =
            !matches!(info.transfer, Transfer::Other) || next_pc != pc + INSTRUCTION_BYTES;
        match info.transfer {
            Transfer::Link(link_register) => self.frames.push(Frame {
                return_pc: pc + INSTRUCTION_BYTES,
                link_register,
                span_base: self.spans.len(),
            }),
            Transfer::Return(reg) => self.return_to(pc, next_pc, reg),
            Transfer::Other | Transfer::Jump => {}
        }
    }

    fn enter(&mut self, pc: u64, scope: Scope) {
        if self.work.cycles != 0 && !self.jumped {
            return;
        }
        if !matches!(self.transfer, Transfer::Link(_))
            && self.spans.last().is_some_and(|span| span.entry_pc == pc)
        {
            return;
        }
        if !matches!(scope, Scope::Target(_))
            && !self
                .spans
                .iter()
                .any(|span| matches!(span.scope, Scope::Target(_)))
        {
            return;
        }
        // A tail transfer keeps the caller's inclusive scope on the same frame.
        self.spans.push(Span {
            scope,
            entry_pc: pc,
            start: self.work,
            call: Call::default(),
        });
        if let Some(profile) = self.profile.as_mut().filter(|_| scope.is_signature()) {
            profile.enter_signature();
        }
    }

    fn return_to(&mut self, pc: u64, next_pc: u64, reg: u8) {
        if self
            .frames
            .last()
            .is_some_and(|frame| frame.return_pc == next_pc)
        {
            if let Some(frame) = self.frames.pop() {
                self.close_spans(frame.span_base);
            }
            return;
        }
        let position = self
            .frames
            .iter()
            .rposition(|frame| frame.return_pc == next_pc);
        // x5 is also a scratch register for an ordinary indirect jump.
        if reg == T0
            && position.is_none()
            && self
                .frames
                .last()
                .is_none_or(|frame| frame.link_register != T0)
        {
            self.transfer = Transfer::Jump;
            return;
        }
        self.mismatches += 1;
        if self.mismatch_examples.len() < 8 {
            self.mismatch_examples.push((
                pc,
                next_pc,
                self.frames.last().map(|frame| frame.return_pc),
            ));
        }
        if let Some(position) = position {
            let skipped_base = self.frames[position + 1].span_base;
            self.incomplete_spans += (self.spans.len() - skipped_base) as u64;
            if let Some(profile) = &mut self.profile {
                for span in &self.spans[skipped_base..] {
                    if span.scope.is_signature() {
                        profile.leave_signature();
                    }
                }
            }
            self.spans.truncate(skipped_base);
            let span_base = self.frames[position].span_base;
            self.frames.truncate(position);
            self.close_spans(span_base);
        }
    }

    fn close_spans(&mut self, base: usize) {
        while self.spans.len() > base {
            let Some(mut span) = self.spans.pop() else {
                break;
            };
            if let Some(profile) = self.profile.as_mut().filter(|_| span.scope.is_signature()) {
                profile.leave_signature();
            }
            let work = self.work.since(span.start);
            let parent = self
                .spans
                .iter()
                .rposition(|item| matches!(item.scope, Scope::Target(_)));
            match span.scope {
                Scope::Target(index) => {
                    if parent.is_none() {
                        self.inside.add(work);
                    }
                    span.call.work = work;
                    self.completed[index].push(span.call);
                }
                Scope::Field(name) | Scope::Phase(name) => {
                    if let Some(parent) = parent {
                        let outer = !self.spans[parent + 1..].iter().any(|item| {
                            match (span.scope, item.scope) {
                                (Scope::Field(_), Scope::Field(_)) => true,
                                (Scope::Phase(name), Scope::Phase(other)) => name == other,
                                _ => false,
                            }
                        });
                        let detail = self.spans[parent].call.details.entry(name).or_default();
                        detail.entries += 1;
                        if outer {
                            detail.outer_entries += 1;
                            detail.outer.add(work);
                        }
                    }
                }
            }
        }
    }
}

fn distribution(values: impl Iterator<Item = u64>) -> Value {
    let mut values: Vec<_> = values.collect();
    values.sort_unstable();
    let n = values.len();
    if n == 0 {
        return Value::Null;
    }
    let median = (values[(n - 1) / 2] + values[n / 2]) as f64 / 2.0;
    json!({"min": values[0], "median": median, "max": values[n - 1]})
}

fn target_report(calls: &[Call], total_cycles: u64) -> Value {
    let mut work = Work::default();
    let mut totals = BTreeMap::<_, Detail>::new();
    for call in calls {
        work.add(call.work);
        for (&name, detail) in &call.details {
            let total = totals.entry(name).or_default();
            total.entries += detail.entries;
            total.outer_entries += detail.outer_entries;
            total.outer.add(detail.outer);
        }
    }
    let details: BTreeMap<_, _> = totals
        .into_iter()
        .map(|(name, detail)| {
            let per_call = distribution(
                calls
                    .iter()
                    .map(|call| call.details.get(name).map_or(0, |d| d.entries)),
            );
            let outer_per_call = distribution(
                calls
                    .iter()
                    .map(|call| call.details.get(name).map_or(0, |d| d.outer_entries)),
            );
            (
                name,
                json!({"entries": detail.entries, "entries_per_call":per_call,
            "outer_entries":detail.outer_entries, "outer_entries_per_call":outer_per_call,
            "outer_work":detail.outer.report()}),
            )
        })
        .collect();
    json!({"calls":calls.len(), "inclusive": work.report(),
        "cycles_per_call":distribution(calls.iter().map(|call| call.work.cycles)),
        "source_cycle_share":work.cycles as f64 / total_cycles as f64, "details":details})
}

struct Census {
    stack: ShadowStack,
    instructions: Vec<RowInfo>,
    expanded: usize,
    final_pc: Option<u64>,
    bigint: BigintCensus,
}

impl SourceChunkSink for Census {
    type Output = Self;
    type Error = IoError;

    fn push(&mut self, chunk: SourceChunk) -> Result<(), IoError> {
        self.push_with_ports(chunk, Vec::new(), PortCounts::default())
    }

    fn push_with_ports(
        &mut self,
        chunk: SourceChunk,
        ports: Vec<PortCycle>,
        _: PortCounts,
    ) -> Result<(), IoError> {
        if chunk.first_cycle != self.expanded {
            return Err(IoError::other("nonconsecutive source chunks"));
        }
        let mut calls = ports.into_iter().peekable();
        for (offset, row) in chunk.rows.iter().enumerate() {
            let cycle = chunk.first_cycle + offset;
            let (keccak, bigint) = match calls
                .next_if(|call| call.cycle == cycle)
                .map(|port| port.call)
            {
                Some(PortCall::Keccak(_)) => (true, None),
                Some(PortCall::Bigint(flavour)) => (false, Some(flavour)),
                None => (false, None),
            };
            let info = self
                .instructions
                .get(row.instruction_index() as usize)
                .ok_or_else(|| IoError::other("source instruction index outside ELF"))?;
            if bigint != info.bigint {
                return Err(IoError::other(
                    "bigint call and source instruction disagree",
                ));
            }
            self.stack.observe(row.pc(), row.next_pc(), info, keccak);
            if let Some(flavour) = bigint {
                let target = self.stack.innermost_target();
                self.bigint.record(flavour, cycle, target)?;
            }
        }
        if calls.next().is_some() {
            return Err(IoError::other("memory call has no source instruction"));
        }
        self.expanded += chunk.rows.len();
        if let Some(row) = chunk.rows.last() {
            self.final_pc = Some(row.next_pc());
        }
        Ok(())
    }

    fn finish(self, dimensions: ExecutionDimensions) -> Result<Self, IoError> {
        if self.expanded != dimensions.trace_length
            || self.stack.work.cycles != self.expanded as u64
        {
            return Err(IoError::other(
                "expanded and physical source counts disagree",
            ));
        }
        Ok(self)
    }
}

#[derive(Clone, Copy)]
enum Mode {
    Block,
    FunctionProfile,
    AdditiveProfile,
    AllocatorProfile,
}

#[derive(Debug, PartialEq, Eq)]
struct AllocatorTelemetry {
    peak_bytes: u64,
    capacity_bytes: u64,
    out_of_memory: bool,
}

impl AllocatorTelemetry {
    const PRESENT: u64 = 1 << 63;
    const OUT_OF_MEMORY: u64 = 1 << 62;
    const PEAK_MASK: u64 = u32::MAX as u64;

    fn decode(outputs: &[u8], capacity_bytes: u64) -> Result<Self, &'static str> {
        let phase = outputs
            .last_chunk()
            .copied()
            .map(u64::from_le_bytes)
            .ok_or("allocator telemetry word is missing")?;
        if phase & Self::PRESENT == 0 {
            return Err("allocator telemetry marker is missing");
        }
        if phase & !(Self::PRESENT | Self::OUT_OF_MEMORY | Self::PEAK_MASK) != 0 {
            return Err("allocator telemetry uses reserved bits");
        }
        let peak_bytes = phase & Self::PEAK_MASK;
        if peak_bytes > capacity_bytes {
            return Err("allocator peak exceeds arena capacity");
        }
        Ok(Self {
            peak_bytes,
            capacity_bytes,
            out_of_memory: phase & Self::OUT_OF_MEMORY != 0,
        })
    }

    fn validate(
        outputs: &[u8],
        expected: &[u8],
        memory: MemoryConfig,
        guest_panicked: bool,
        terminal: bool,
    ) -> Result<Self, BenchError> {
        let output_matches =
            outputs.len() as u64 == memory.max_output_size && outputs.starts_with(expected);
        match Self::decode(outputs, memory.heap_size) {
            Ok(telemetry)
                if output_matches && terminal && !guest_panicked && !telemetry.out_of_memory =>
            {
                Ok(telemetry)
            }
            Ok(telemetry) => Err(format!(
                "allocator census failed (output_checked=false, root_hash_gas_match={output_matches}, guest_panicked={guest_panicked}, terminal={terminal}): {}",
                telemetry.report()
            ).into()),
            Err(error) => Err(format!(
                "allocator census failed (output_checked=false, root_hash_gas_match={output_matches}, guest_panicked={guest_panicked}, terminal={terminal}): {error}"
            ).into()),
        }
    }

    fn report(&self) -> Value {
        json!({"peak_bytes":self.peak_bytes, "capacity_bytes":self.capacity_bytes,
            "out_of_memory":self.out_of_memory})
    }
}

#[expect(clippy::print_stdout, reason = "the census emits one JSON result")]
pub(crate) fn run() -> Result<(), BenchError> {
    let mut paths: Vec<_> = std::env::args().skip(2).collect();
    let mode = match paths.last().map(String::as_str) {
        Some("--function-profile") => Mode::FunctionProfile,
        Some("--additive-profile") => Mode::AdditiveProfile,
        Some("--allocator-profile") => Mode::AllocatorProfile,
        _ => Mode::Block,
    };
    let function_profile = !matches!(mode, Mode::Block);
    if function_profile {
        let _ = paths.pop();
    }
    let [elf_path, input_path, output_path]: [String; 3] = paths.try_into().map_err(|_| {
        "usage: --ethblock-precompile-census ELF INPUT EXPECTED_OUTPUT [--function-profile|--additive-profile|--allocator-profile]"
    })?;
    let elf = std::fs::read(&elf_path)?;
    let input = postcard::to_stdvec(&std::fs::read(&input_path)?)?;
    let mut expected = std::fs::read(&output_path)?;
    if expected.len() != 72 {
        return Err("expected root/hash/gas must be exactly 72 bytes".into());
    }
    let configuration = Configuration::RV64I
        .with(Addon::M)
        .with(Addon::Zicclsm)
        .with(Addon::Xkeccak)
        .with(Addon::Xbigint);
    let record_domains = record_domains()?;
    let (memory, _) = block_memory(&elf)?;
    let program =
        preprocess_with_configuration(&elf, memory, DecodeMode::DataHoles, configuration)?;
    let symbols = Symbol::resolve(&elf, !matches!(mode, Mode::AdditiveProfile))?;
    let profile = function_profile
        .then(|| FunctionProfile::resolve(&elf, !matches!(mode, Mode::AdditiveProfile)))
        .transpose()?;
    let instructions =
        decode_elf_with_mode(&elf, &configuration.source_profile(), DecodeMode::DataHoles)?
            .instructions
            .iter()
            .map(|instruction| {
                RowInfo::new(instruction, &program.bytecode, &symbols, profile.as_ref())
            })
            .collect::<Result<_, _>>()?;
    let (public_input, untrusted_input) = if memory.max_untrusted_advice_size != 0 {
        (Vec::new(), input)
    } else {
        (input, Vec::new())
    };
    let TraceOutput { trace, device, .. } = trace_source_into(
        elf,
        TraceInputs::new(
            public_input,
            untrusted_input,
            Vec::new(),
            program.memory_config,
        ),
        DecodeMode::DataHoles,
        &program.bytecode,
        NonZeroUsize::new(SOURCE_BATCH).ok_or("zero source batch")?,
        Census {
            stack: ShadowStack {
                profile,
                ..ShadowStack::default()
            },
            instructions,
            expanded: 0,
            final_pc: None,
            bigint: BigintCensus::default(),
        },
    )?;
    // The guest halts on jolt.success, whose row is not a self-loop.
    let terminal = trace
        .final_pc
        .is_some_and(|pc| CycleFacts::stall(&program.bytecode, pc).is_some());
    let telemetry = if matches!(mode, Mode::AllocatorProfile) {
        Some(AllocatorTelemetry::validate(
            &device.outputs,
            &expected,
            memory,
            device.panic,
            terminal,
        )?)
    } else {
        expected.resize(usize::try_from(memory.max_output_size)?, 0);
        if device.panic || device.outputs != expected || !terminal {
            return Err("block trace output or terminal differs from expected result".into());
        }
        None
    };
    let bigint = trace.bigint.report(trace.expanded, &record_domains);
    let stack = trace.stack;
    let mut resolved = [false; TARGETS.len()];
    for symbol in symbols.values() {
        if let Scope::Target(index) = symbol.scope {
            resolved[index] = true;
        }
    }
    let targets: BTreeMap<_, _> = TARGETS
        .iter()
        .zip(&stack.completed)
        .zip(resolved)
        .map(|(((name, _), calls), present)| {
            let mut report = target_report(calls, stack.work.cycles);
            report["symbol_resolved"] = json!(present);
            (*name, report)
        })
        .collect();
    let symbols: Vec<_> = symbols
        .values()
        .map(|symbol| {
            let group = match symbol.scope {
                Scope::Target(index) => TARGETS[index].0,
                Scope::Field(name) | Scope::Phase(name) => name,
            };
            json!({"group":group, "symbol":symbol.name, "start":symbol.start, "end":symbol.end})
        })
        .collect();
    let mut result = json!({
        "kind":"ethblock_precompile_census", "elf":elf_path, "input":input_path,
        "output_checked":true, "configuration":configuration.to_string(),
        "threads":rayon::current_num_threads(), "source_expanded_cycles":trace.expanded,
        "block":stack.work.report(),
        "inside":stack.inside.report(), "outside":stack.work.since(stack.inside).report(),
        "stack_mismatches":stack.mismatches + stack.spans.len() as u64,
        "mismatch_examples":stack.mismatch_examples,
        "incomplete_spans":stack.incomplete_spans + stack.spans.len() as u64,
        "frames_at_terminal":stack.frames.len(),
        "targets":targets, "bigint":bigint, "symbols":symbols,
    });
    if let Some(profile) = stack.profile {
        result["function_profile"] = profile.finish(stack.work.cycles)?;
    }
    if let Some(telemetry) = telemetry {
        result["allocator_telemetry"] = telemetry.report();
    }
    println!("{result}");
    Ok(())
}

#[cfg(test)]
mod tests;
