//! Exact per-function row attribution for a Node guest execution.
//!
//! Every executed row is charged to the ELF text symbol containing its PC (exclusive).
//! A shadow call stack, pushed on linking jumps (`jal`/`jalr` with `rd` = `ra` or `t0`,
//! and `c.jalr`) and popped when execution reaches a frame's return address, charges each
//! frame's whole span to its symbol (inclusive). Tail calls (`rd` = `x0`) push no frame,
//! so a tail-called symbol's inclusive rows stay with its caller's frame.
//! Each frame's span is also charged to its caller-callee edge, recursive frames included.

use std::{collections::BTreeMap, fmt::Write as _};

use object::{Error, File, Object, ObjectSection, ObjectSymbol, SectionKind, SymbolKind};

use crate::{recursion_union::Phase, PipelineResult};

struct Frame {
    symbol: usize,
    caller: Option<usize>,
    ret: u64,
    entry_row: usize,
    phase: Option<Phase>,
}

#[derive(Default, Clone, Copy)]
struct Cost {
    exclusive: u64,
    inclusive: u64,
    calls: u64,
}

pub(crate) struct PcProfile {
    symbols: Vec<(u64, u64, String)>,
    text: Vec<(u64, Vec<u8>)>,
    stack: Vec<Frame>,
    on_stack: Vec<u32>,
    costs: BTreeMap<(Option<Phase>, usize), Cost>,
    edges: BTreeMap<(Option<Phase>, Option<usize>, usize), Cost>,
    unresolved: BTreeMap<Option<Phase>, u64>,
    previous: Option<u64>,
    cached: Option<usize>,
    row: usize,
}

impl PcProfile {
    pub(crate) fn new(elf: &[u8]) -> PipelineResult<Self> {
        let file = File::parse(elf)?;
        let mut symbols: Vec<_> = file
            .symbols()
            .filter(|symbol| symbol.kind() == SymbolKind::Text && symbol.size() > 0)
            .filter_map(|symbol| {
                let name = symbol.name().ok()?.to_owned();
                Some((symbol.address(), symbol.address() + symbol.size(), name))
            })
            .collect();
        symbols.sort();
        symbols.dedup_by_key(|(start, _, _)| *start);
        let text = file
            .sections()
            .filter(|section| section.kind() == SectionKind::Text)
            .map(|section| Ok((section.address(), section.data()?.to_vec())))
            .collect::<Result<_, Error>>()?;
        Ok(Self {
            on_stack: vec![0; symbols.len()],
            symbols,
            text,
            stack: Vec::new(),
            costs: BTreeMap::new(),
            edges: BTreeMap::new(),
            unresolved: BTreeMap::new(),
            previous: None,
            cached: None,
            row: 0,
        })
    }

    fn symbol(&mut self, pc: u64) -> Option<usize> {
        if let Some(index) = self.cached {
            let (start, end, _) = &self.symbols[index];
            if (*start..*end).contains(&pc) {
                return Some(index);
            }
        }
        let index = self
            .symbols
            .partition_point(|(start, _, _)| *start <= pc)
            .checked_sub(1)?;
        let found = (pc < self.symbols[index].1).then_some(index);
        self.cached = found;
        found
    }

    fn halfword(&self, pc: u64) -> Option<u16> {
        self.text.iter().find_map(|(base, data)| {
            let offset = usize::try_from(pc.checked_sub(*base)?).ok()?;
            let bytes = data.get(offset..offset + 2)?;
            Some(u16::from_le_bytes([bytes[0], bytes[1]]))
        })
    }

    /// The length of the instruction at `pc` when it is a linking jump.
    fn linking_jump(&self, pc: u64) -> Option<u64> {
        let low = self.halfword(pc)?;
        if low & 3 != 3 {
            let rs1 = (low >> 7) & 31;
            return (low & 0xf07f == 0x9002 && rs1 != 0).then_some(2);
        }
        let word = u32::from(low) | (u32::from(self.halfword(pc + 2)?) << 16);
        let rd = (word >> 7) & 31;
        matches!(word & 0x7f, 0x6f | 0x67)
            .then_some(())
            .filter(|()| rd == 1 || rd == 5)
            .map(|()| 4)
    }

    fn pop(&mut self, row: usize) {
        if let Some(frame) = self.stack.pop() {
            let edge = self
                .edges
                .entry((frame.phase, frame.caller, frame.symbol))
                .or_default();
            edge.inclusive += (row - frame.entry_row) as u64;
            edge.calls += 1;
            self.on_stack[frame.symbol] -= 1;
            if self.on_stack[frame.symbol] == 0 {
                self.costs
                    .entry((frame.phase, frame.symbol))
                    .or_default()
                    .inclusive += (row - frame.entry_row) as u64;
            }
        }
    }

    pub(crate) fn observe(&mut self, row: usize, pc: u64, phase: Option<Phase>) {
        self.row = row + 1;
        if let Some(previous) = self.previous.filter(|previous| *previous != pc) {
            if self.stack.last().is_some_and(|frame| frame.ret == pc) {
                self.pop(row);
            } else if let Some(length) = self.linking_jump(previous) {
                let caller = self.symbol(previous);
                if let Some(symbol) = self.symbol(pc) {
                    self.on_stack[symbol] += 1;
                    self.stack.push(Frame {
                        symbol,
                        caller,
                        ret: previous + length,
                        entry_row: row,
                        phase,
                    });
                    self.costs.entry((phase, symbol)).or_default().calls += 1;
                }
            }
        }
        self.previous = Some(pc);
        match self.symbol(pc) {
            Some(symbol) => self.costs.entry((phase, symbol)).or_default().exclusive += 1,
            None => *self.unresolved.entry(phase).or_default() += 1,
        }
    }

    /// Tab-separated `phase symbol exclusive inclusive calls`, one line per
    /// pair, then `phase caller callee inclusive calls`, one line per edge.
    pub(crate) fn finish(mut self) -> (String, String) {
        while !self.stack.is_empty() {
            self.pop(self.row);
        }
        let mut out = String::from("phase\tsymbol\texclusive\tinclusive\tcalls\n");
        for ((phase, symbol), cost) in &self.costs {
            let _ = writeln!(
                out,
                "{phase:?}\t{}\t{}\t{}\t{}",
                self.symbols[*symbol].2, cost.exclusive, cost.inclusive, cost.calls
            );
        }
        for (phase, rows) in &self.unresolved {
            let _ = writeln!(out, "{phase:?}\t<unresolved>\t{rows}\t0\t0");
        }
        let mut edges = String::from("phase\tcaller\tcallee\tinclusive\tcalls\n");
        for ((phase, caller, callee), cost) in &self.edges {
            let caller = caller.map_or("<root>", |caller| self.symbols[caller].2.as_str());
            let _ = writeln!(
                edges,
                "{phase:?}\t{caller}\t{}\t{}\t{}",
                self.symbols[*callee].2, cost.inclusive, cost.calls
            );
        }
        (out, edges)
    }
}

#[cfg(test)]
mod tests {
    use super::PcProfile;

    // keep: (b) a call after a tail jump is attributed to the symbol making it
    #[test]
    fn call_edge_uses_the_tail_called_symbol() {
        let symbols = [
            (0x100, "entry"),
            (0x108, "wrapper"),
            (0x110, "tail"),
            (0x118, "callee"),
        ]
        .map(|(start, name)| (start, start + 8, name.to_owned()));
        let text = [
            0x0080_00ef_u32, // jal ra, wrapper
            0x0000_0013,     // nop
            0x0080_006f,     // j tail
            0x0000_0013,     // nop
            0x0080_02ef,     // jal t0, callee
            0x0000_8067,     // ret
            0x0002_8067,     // jr t0
        ];
        let mut profile = PcProfile {
            on_stack: vec![0; symbols.len()],
            symbols: symbols.into(),
            text: vec![(0x100, text.into_iter().flat_map(u32::to_le_bytes).collect())],
            stack: Vec::new(),
            costs: Default::default(),
            edges: Default::default(),
            unresolved: Default::default(),
            previous: None,
            cached: None,
            row: 0,
        };
        for (row, pc) in [0x100, 0x108, 0x110, 0x118, 0x114, 0x104]
            .into_iter()
            .enumerate()
        {
            profile.observe(row, pc, None);
        }
        let (_, edges) = profile.finish();
        assert!(edges.lines().any(|line| line == "None\ttail\tcallee\t1\t1"));
    }
}
