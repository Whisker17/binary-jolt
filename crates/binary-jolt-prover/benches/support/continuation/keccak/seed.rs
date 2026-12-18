//! Observe reference cuts or maximal whole-instruction windows without a capacity profile.
use super::{
    block_census::{row_record, straddle_key},
    emit, terminal_word, BenchResult, ChunkBuilder, KeccakRun, MeasuredAdvice, SourceRun, WhirBits,
};
use binary_jolt_arith::{
    family::capacity::RecordType, straddle::StraddleCycle, Bytecode, CycleFacts, WORD_BYTES,
};
use binary_jolt_isa::{PortCycle, PortWords, Stride};
use binary_jolt_pcs::snapshot::Snapshot;
use binary_jolt_trace::MemoryCallBatch;
use binary_jolt_verifier::admission::descriptor::RecordKey;
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{cell::Cell, fs, path::Path};

#[derive(Deserialize)]
struct Identity {
    block: u64,
    trace_bits: u8,
    input_sha256: String,
}

#[derive(Deserialize)]
struct Reference {
    #[serde(flatten)]
    identity: Identity,
    cuts: Vec<Boundary>,
}

#[derive(Deserialize)]
struct Boundary {
    rows: usize,
    ram: u8,
}

struct Seed {
    identity: Identity,
    cuts: Option<Vec<Boundary>>,
    source: String,
}

fn reference(
    bytes: &[u8],
    bits: u8,
    input: &[u8],
    cap: u32,
    window_elf: Option<&[u8]>,
) -> BenchResult<Seed> {
    let source = match window_elf {
        Some(elf) => format!(
            "fixed-window:elf:{}",
            super::super::hex(&Sha256::digest(elf))
        ),
        None => format!("fixed:sha256:{}", super::super::hex(&Sha256::digest(bytes))),
    };
    let digest = super::super::hex(&Sha256::digest(input));
    let mut found = None;
    for line in std::str::from_utf8(bytes)?.lines() {
        let (run, cuts) = if window_elf.is_some() {
            (serde_json::from_str::<Identity>(line)?, None)
        } else {
            let reference: Reference = serde_json::from_str(line)?;
            (reference.identity, Some(reference.cuts))
        };
        if run.trace_bits != bits || run.input_sha256 != digest {
            continue;
        }
        if found.is_some()
            || cuts.as_ref().is_some_and(|cuts| {
                cuts.is_empty()
                    || cuts.len() > cap as usize
                    || cuts.iter().any(|c| {
                        !(1..=1usize << bits).contains(&c.rows) || !(5..=32).contains(&c.ram)
                    })
            })
        {
            return Err("duplicate or invalid fixed reference cuts".into());
        }
        found = Some((run, cuts));
    }
    let (run, cuts) = found.ok_or("no reference for this input SHA-256 and trace size")?;
    Ok(Seed {
        identity: run,
        cuts,
        source,
    })
}

#[derive(Default)]
struct Image {
    nonzero: Vec<u64>,
}

impl Image {
    fn store(&mut self, index: u64, value: u64) -> BenchResult<()> {
        let slot = usize::try_from(index / 64)?;
        let mask = 1 << (index % 64);
        if value == 0 {
            if let Some(word) = self.nonzero.get_mut(slot) {
                *word &= !mask;
            }
        } else {
            if self.nonzero.len() <= slot {
                self.nonzero.resize(slot + 1, 0);
            }
            self.nonzero[slot] |= mask;
        }
        Ok(())
    }

    fn extent(&mut self) -> usize {
        while self.nonzero.last() == Some(&0) {
            let _ = self.nonzero.pop();
        }
        self.nonzero.last().map_or(0, |last| {
            self.nonzero.len() * 64 - last.leading_zeros() as usize
        })
    }
}

struct Edge {
    rows: usize,
    counts: [u32; RecordType::COUNT],
    scalar: Option<u64>,
    port: Option<u64>,
}

impl Default for Edge {
    fn default() -> Self {
        Self {
            rows: 0,
            counts: [0; RecordType::COUNT],
            scalar: None,
            port: None,
        }
    }
}

impl Edge {
    fn record(&mut self, key: RecordKey) -> BenchResult<()> {
        let ty = key.record_type().ok_or("unassigned record key")?;
        self.counts[usize::from(ty.id())] += 1;
        Ok(())
    }

    fn visit(&mut self, image: &mut Image, lowest: u64, words: &PortWords) -> BenchResult<()> {
        let first = words
            .first_address
            .checked_sub(lowest)
            .filter(|a| a.is_multiple_of(WORD_BYTES))
            .ok_or("misaligned port")?
            / WORD_BYTES;
        let last =
            first + u64::try_from(words.pre_words.len().checked_sub(1).ok_or("empty port")?)?;
        self.port = self.port.max(Some(last));
        if let Some(delta) = &words.xor_deltas {
            if delta.len() != words.pre_words.len() {
                return Err("port delta count mismatch".into());
            }
            for (offset, (pre, xor)) in words.pre_words.iter().zip(delta).enumerate() {
                image.store(first + offset as u64, pre ^ xor)?;
            }
        }
        Ok(())
    }
}

struct Capture<'a> {
    bytecode: &'a Bytecode,
    reference: Option<&'a [Boundary]>,
    cap: usize,
    entry_pc: u64,
    image: Image,
    extent: usize,
    snapshot: Option<u8>,
    pc: u64,
    cycle: usize,
    edge: Edge,
    cuts: Vec<Value>,
}

impl<'a> Capture<'a> {
    fn new(
        bytecode: &'a Bytecode,
        reference: Option<&'a [Boundary]>,
        cap: u32,
        entry_pc: u64,
        mut image: Image,
    ) -> Self {
        Self {
            bytecode,
            reference,
            cap: cap as usize,
            entry_pc,
            extent: image.extent(),
            image,
            snapshot: None,
            cycle: 0,
            pc: entry_pc,
            edge: Edge::default(),
            cuts: Vec::new(),
        }
    }

    fn observe(&mut self, batch: MemoryCallBatch<'_>) -> BenchResult<()> {
        let mut ports = batch.ports.iter().peekable();
        let mut straddles = batch.straddles.iter().peekable();
        for fact in batch.facts {
            let row = self
                .bytecode
                .rows()
                .get(fact.bytecode_index as usize)
                .ok_or("bad adapted index")?;
            if let Some(key) = row_record(row)? {
                self.edge.record(key)?;
            }
            let lowest = self.bytecode.lowest_address();
            if let Some(port) = ports.next_if(|p| p.cycle == self.cycle) {
                for words in &port.ports {
                    self.edge.visit(&mut self.image, lowest, words)?;
                }
            } else if let Some(event) = straddles.next_if(|p| p.cycle == self.cycle) {
                self.edge.record(straddle_key(event)?)?;
                self.edge.visit(&mut self.image, lowest, &event.words)?;
            } else if let Some(variant) = row.variant.filter(|v| v.access().is_some()) {
                let word = fact.ram_word_index;
                self.edge.scalar = self.edge.scalar.max(Some(word));
                if variant.is_store() {
                    self.image.store(word, fact.ram_post_value)?;
                }
            }
            self.cycle += 1;
            self.edge.rows += 1;
            self.pc = fact.next_pc;
            if let Some(reference) = self.reference {
                let i = self.cuts.len();
                let cut = reference.get(i).ok_or("reference ends before the trace")?;
                if self.edge.rows == cut.rows {
                    self.close(cut.ram, i + 1 == reference.len())?;
                }
            }
        }
        if ports.next().is_some() || straddles.next().is_some() {
            return Err("unconsumed adapted port".into());
        }
        Ok(())
    }

    fn close(&mut self, ram: u8, terminal: bool) -> BenchResult<()> {
        let i = self.cuts.len();
        if self.edge.rows == 0 || i >= self.cap {
            return Err("empty cut or exceeded capture horizon".into());
        }
        if !terminal && !Stride::FULL.is_text_pc(self.pc) {
            return Err("nonterminal reference splits an instruction".into());
        }
        let role = match (i == 0, terminal) {
            (true, true) => "Single",
            (true, false) => "First",
            (false, true) => "Last",
            (false, false) => "Middle",
        };
        let extent = self.image.extent();
        let outgoing = (!terminal)
            .then(|| Snapshot::word_exponent_for_extent(extent))
            .transpose()?;
        self.cuts.push(json!({
            "index": i, "role": role, "rows": self.edge.rows, "ram": ram,
            "entry_pc": self.entry_pc, "exit_pc": self.pc, "image_extent": self.extent,
            "incoming_snapshot_bits": self.snapshot, "outgoing_snapshot_bits": outgoing,
            "highest_scalar_access": self.edge.scalar, "highest_port_access": self.edge.port,
            "counts": self.edge.counts.as_slice(),
        }));
        self.snapshot = outgoing;
        self.extent = extent;
        self.entry_pc = self.pc;
        self.edge = Edge::default();
        Ok(())
    }
}

const WINDOW_RAM: u8 = 26;

// An adapter batch may end inside an expansion. Delay all memory effects until
// the complete instruction fits on one side of the seam.
#[derive(Default)]
struct Instruction {
    facts: Vec<CycleFacts>,
    ports: Vec<PortCycle>,
    straddles: Vec<StraddleCycle>,
}

impl Instruction {
    fn push(
        &mut self,
        capture: &mut Capture<'_>,
        batch: MemoryCallBatch<'_>,
        limit: usize,
    ) -> BenchResult<()> {
        let mut ports = batch.ports.iter().peekable();
        let mut straddles = batch.straddles.iter().peekable();
        for fact in batch.facts {
            let cycle = capture.cycle + self.facts.len();
            if let Some(port) = ports.next_if(|p| p.cycle == cycle) {
                self.ports.push(port.clone());
            }
            if let Some(event) = straddles.next_if(|p| p.cycle == cycle) {
                self.straddles.push(event.clone());
            }
            self.facts.push(*fact);
            if self.facts.len() > limit {
                return Err("instruction exceeds fixed window".into());
            }
            if !Stride::FULL.is_text_pc(fact.next_pc) {
                continue;
            }
            if capture.edge.rows + self.facts.len() > limit {
                capture.close(WINDOW_RAM, false)?;
            }
            capture.observe(MemoryCallBatch {
                facts: &self.facts,
                ports: &self.ports,
                straddles: &self.straddles,
            })?;
            self.facts.clear();
            self.ports.clear();
            self.straddles.clear();
        }
        if ports.next().is_some() || straddles.next().is_some() {
            return Err("unconsumed adapted port".into());
        }
        Ok(())
    }
}

impl KeccakRun<'_> {
    pub(super) fn capture(
        &self,
        builder: ChunkBuilder<'_, WhirBits>,
        advice: MeasuredAdvice,
        path: &Path,
    ) -> BenchResult<()> {
        let bytes = advice.trace.bytes.len();
        let input: &[u8] = postcard::from_bytes(&advice.trace.bytes)?;
        let Seed {
            identity: run,
            cuts,
            source,
        } = reference(
            &fs::read(path)?,
            self.options.log_T,
            input,
            advice.cap,
            self.options.fixed_window.then_some(&self.elf),
        )?;
        let (initial, public_words) = builder.initial_image();
        let mut image = Image::default();
        for &(index, value) in initial {
            image.store(index, value)?;
        }
        drop(builder);
        let mut instruction = Instruction::default();
        let mut capture = Capture::new(
            self.preprocessing.bytecode(),
            cuts.as_deref(),
            advice.cap,
            self.preprocessing.program().metadata().entry_pc,
            image,
        );
        let initial_image_extent = capture.extent;
        let trace = SourceRun {
            options: self.options,
            preprocessing: self.preprocessing,
            statement: &self.statement,
            config: self.config,
            elf: self.elf.clone(),
        }
        .execute_observed(Some(advice), &Cell::new(0.0), None, |batch| {
            if self.options.fixed_window {
                instruction.push(&mut capture, batch, 1usize << run.trace_bits)
            } else {
                capture.observe(batch)
            }
        })?;
        if self.options.fixed_window {
            if !instruction.facts.is_empty() {
                return Err("trace ended inside an instruction".into());
            }
            capture.close(WINDOW_RAM, true)?;
        }
        if cuts
            .as_ref()
            .is_some_and(|cuts| capture.cuts.len() != cuts.len())
            || capture.cycle != trace.adapted.source_rows
            || terminal_word(&self.elf, capture.pc)? != Some(0x0000_305b)
        {
            return Err("fixed capture does not cover the complete successful execution".into());
        }
        let document = json!({
            "block":run.block,"trace_bits":run.trace_bits,"input_sha256":run.input_sha256,
            "hash_suite":self.options.suite.id(),"cut_source": source,
            "horizon":self.routing.cap,"public_words":public_words,
            "initial_image_extent":initial_image_extent,"advice_bytes":bytes,"cuts":capture.cuts,
        });
        if let Some(dir) = &self.options.directory {
            fs::write(dir.join("capacity-capture.jsonl"), format!("{document}\n"))?;
        }
        emit(document)
    }
}

// keep: (c) clearing the highest word shrinks the outgoing image even across bitmap words
#[test]
fn exact_extent_after_clear() -> BenchResult<()> {
    let mut image = Image::default();
    for (index, value, extent) in [(32, 1, 33), (136, 1, 137), (136, 0, 33), (32, 0, 0)] {
        image.store(index, value)?;
        assert_eq!(image.extent(), extent);
    }
    Ok(())
}

// keep: (b) seed selection binds the unframed input and cannot silently select a duplicate
#[test]
fn fixed_capture_requires_one_matching_reference() -> BenchResult<()> {
    let input = b"block";
    let bytes = postcard::to_stdvec(input.as_slice())?;
    let raw: &[u8] = postcard::from_bytes(&bytes)?;
    let mut run = json!({
        "input_sha256": super::super::hex(&Sha256::digest(input)), "block": 1, "trace_bits": 25,
        "cuts": [{"rows": 3, "ram": 26}]
    });
    let line = run.to_string();
    assert_eq!(
        reference(line.as_bytes(), 25, raw, 1, None)?
            .cuts
            .ok_or("missing cuts")?[0]
            .rows,
        3
    );
    assert!(reference(line.as_bytes(), 25, &bytes, 1, None).is_err());
    assert!(reference(line.as_bytes(), 26, raw, 1, None).is_err());
    assert!(reference(format!("{line}\n{line}").as_bytes(), 25, raw, 1, None).is_err());
    run["cuts"] = Value::Null;
    let manifest = run.to_string();
    let window = reference(manifest.as_bytes(), 25, raw, 1, Some(b"elf"))?;
    assert!(window.cuts.is_none());
    assert!(reference(manifest.as_bytes(), 25, &bytes, 1, Some(b"elf")).is_err());
    Ok(())
}

// keep: (c) a store in a split expansion must not change the preceding snapshot
#[test]
fn window_defers_the_whole_instruction_across_batches() -> BenchResult<()> {
    use binary_jolt_arith::{BytecodeRow, Layout, Variant};
    let store = BytecodeRow {
        variant: Some(Variant::SD),
        ..Default::default()
    };
    let bytecode = Bytecode::with_rows_for_test(vec![store], &Layout::new(2, 8, 0)?);
    let mut capture = Capture::new(&bytecode, None, 2, 0, Image::default());
    let mut instruction = Instruction::default();
    let fact = |next_pc, ram_word_index| CycleFacts {
        next_pc,
        ram_word_index,
        ram_post_value: 1,
        ..Default::default()
    };
    for facts in [&[fact(4, 1), fact(8, 2), fact(9, 128)][..], &[fact(12, 3)]] {
        instruction.push(
            &mut capture,
            MemoryCallBatch {
                facts,
                ports: &[],
                straddles: &[],
            },
            3,
        )?;
    }
    capture.close(WINDOW_RAM, true)?;
    let [first, last] = capture.cuts.as_slice() else {
        return Err("expected two cuts".into());
    };
    assert_eq!(first["rows"], 2);
    assert_eq!(first["exit_pc"], 8);
    assert_eq!(first["highest_scalar_access"], 2);
    assert_eq!(last["entry_pc"], 8);
    assert_eq!(last["incoming_snapshot_bits"], 5);
    assert_eq!(last["image_extent"], 3);
    assert_eq!(last["highest_scalar_access"], 128);
    Ok(())
}
