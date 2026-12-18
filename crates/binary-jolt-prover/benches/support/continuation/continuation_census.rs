use binary_jolt_isa::SourceTraceRow;
use binary_jolt_tracer::{SourceChunk, SourceChunkSink};
use jolt_program::execution::ExecutionDimensions;
use object::{File as ObjectFile, Object, ObjectSymbol, SymbolKind};
use serde_json::{json, Value};
use std::error::Error;

struct Function {
    name: String,
    start: u64,
    end: u64,
    calls: u64,
    cycles: u64,
}

pub(super) struct Census<S> {
    inner: S,
    counts: Option<Counts>,
}

pub(super) struct Counts {
    permutations: Vec<Function>,
    recovery: Vec<Function>,
    active: Option<(usize, u64)>,
    ra: u64,
    cycles: u64,
}

impl<S> Census<S> {
    pub(super) fn new(
        inner: S,
        elf: &[u8],
        enabled: bool,
    ) -> Result<Self, Box<dyn Error + Send + Sync>> {
        Ok(Self {
            inner,
            counts: enabled.then(|| Counts::new(elf)).transpose()?,
        })
    }
}

impl Counts {
    pub(super) fn new(elf: &[u8]) -> Result<Self, Box<dyn Error + Send + Sync>> {
        let object = ObjectFile::parse(elf)?;
        let mut permutations = Vec::new();
        let mut recovery = Vec::new();
        for symbol in object.symbols().filter(|s| s.kind() == SymbolKind::Text) {
            let name = symbol.name()?;
            let permutation = name.contains("6keccak8backends4soft8keccak_p");
            let signature = [
                "verify_and_compute_signer_unchecked",
                "recover_signer_unchecked",
                "SignedAuthorization17recover_authority",
                "secp256k14k2569ecrecover",
            ]
            .iter()
            .any(|needle| name.contains(needle));
            if permutation || signature {
                let function = Function {
                    name: name.to_owned(),
                    start: symbol.address(),
                    end: symbol
                        .address()
                        .checked_add(symbol.size())
                        .ok_or("symbol overflow")?,
                    calls: 0,
                    cycles: 0,
                };
                if permutation {
                    permutations.push(function);
                } else {
                    recovery.push(function);
                }
            }
        }
        if permutations.is_empty() || recovery.is_empty() {
            return Err("symbol census requires software Keccak and recovery symbols".into());
        }
        Ok(Self {
            permutations,
            recovery,
            active: None,
            ra: 0,
            cycles: 0,
        })
    }

    pub(super) fn report(&self) -> Value {
        let functions = |items: &[Function]| {
            items
                .iter()
                .map(|f| {
                    json!({
                        "symbol": f.name, "start": f.start, "end": f.end,
                        "calls": f.calls, "cycles": f.cycles,
                    })
                })
                .collect::<Vec<_>>()
        };
        json!({
            "source_cycles": self.cycles,
            "software_keccak_bodies": functions(&self.permutations),
            "signature_recovery_inclusive": functions(&self.recovery),
            "signature_call_unfinished": self.active.is_some(),
        })
    }
}

impl Counts {
    fn observe(&mut self, chunk: &SourceChunk) {
        for row in &chunk.rows {
            self.observe_row(row);
        }
    }

    pub(super) fn observe_row(&mut self, row: &SourceTraceRow) {
        self.cycles += 1;
        let pc = row.pc();
        for function in &mut self.permutations {
            function.calls += u64::from(pc == function.start);
            function.cycles += u64::from((function.start..function.end).contains(&pc));
        }
        if self.active.is_some_and(|(_, return_pc)| pc == return_pc) {
            self.active = None;
        }
        if self.active.is_none() {
            if let Some(index) = self.recovery.iter().position(|f| f.start == pc) {
                self.active = Some((index, self.ra));
                if let Some(function) = self.recovery.get_mut(index) {
                    function.calls += 1;
                }
            }
        }
        if let Some((index, _)) = self.active {
            if let Some(function) = self.recovery.get_mut(index) {
                function.cycles += 1;
            }
        }
        if let Some(write) = row.registers().rd.filter(|write| write.register == 1) {
            self.ra = write.post_value;
        }
    }
}

impl<S: SourceChunkSink> SourceChunkSink for Census<S> {
    type Output = (S::Output, Value);
    type Error = S::Error;

    fn push(&mut self, chunk: SourceChunk) -> Result<(), Self::Error> {
        if let Some(counts) = &mut self.counts {
            counts.observe(&chunk);
        }
        self.inner.push(chunk)
    }

    fn finish(self, dimensions: ExecutionDimensions) -> Result<Self::Output, Self::Error> {
        let report = self.counts.as_ref().map_or(Value::Null, Counts::report);
        self.inner.finish(dimensions).map(|output| (output, report))
    }
}
