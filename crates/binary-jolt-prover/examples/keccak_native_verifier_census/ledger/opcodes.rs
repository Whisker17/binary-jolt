use super::{Count, Operation};
use jolt_riscv::SourceInstructionKind as Kind;
use serde_json::Value;
use std::collections::BTreeMap;

const KECCAK: [&str; 4] = ["keccak_f", "keccak_f_xor", "sha3_256_64", "keccak256_64"];
const XGF128: [&str; 3] = ["fmul128", "fmacc128", "fhorner128"];
const ZBC: [&str; 3] = ["clmul", "clmulh", "clmulr"];
const OPCODES: usize = Kind::ALL.len() + KECCAK.len() + XGF128.len() + ZBC.len();

#[derive(Clone, Copy)]
pub(super) struct Opcode(usize);

pub(super) struct Opcodes {
    names: Vec<&'static str>,
    standard: BTreeMap<&'static str, Opcode>,
}

impl Opcodes {
    pub(super) fn new() -> Self {
        let mut names = Kind::ALL
            .iter()
            .map(|kind| {
                let name = kind.canonical_name();
                name.strip_prefix("rv64.").unwrap_or(name)
            })
            .collect::<Vec<_>>();
        let standard = names
            .iter()
            .enumerate()
            .map(|(index, &name)| (name, Opcode(index)))
            .collect();
        names.extend(KECCAK.into_iter().chain(XGF128).chain(ZBC));
        Self { names, standard }
    }

    pub(super) fn opcode(&self, kind: Kind, operation: Operation) -> Opcode {
        match operation {
            Operation::Keccak(flavour) => Opcode(Kind::ALL.len() + flavour.index()),
            Operation::Pair(op) => {
                Opcode(Kind::ALL.len() + KECCAK.len() + usize::from(op.flavour()))
            }
            Operation::Carryless(op) => {
                Opcode(Kind::ALL.len() + KECCAK.len() + XGF128.len() + usize::from(op.flavour()))
            }
            Operation::WordMultiply | Operation::Other => {
                let name = kind.canonical_name();
                self.standard[name.strip_prefix("rv64.").unwrap_or(name)]
            }
        }
    }
}

pub(super) struct Histogram([Count; OPCODES]);

impl Default for Histogram {
    fn default() -> Self {
        Self([Count::default(); OPCODES])
    }
}

impl Histogram {
    pub(super) fn record(&mut self, opcode: Opcode, count: Count) {
        self.0[opcode.0].add(count);
    }

    pub(super) fn observe(&mut self, opcode: Opcode, origin: bool) {
        self.0[opcode.0].observe(origin);
    }

    pub(super) fn total(&self) -> Count {
        let mut total = Count::default();
        for count in self.0 {
            total.add(count);
        }
        total
    }

    pub(super) fn json(&self, opcodes: &Opcodes) -> BTreeMap<&'static str, Value> {
        opcodes
            .names
            .iter()
            .copied()
            .zip(self.0)
            .filter(|(_, count)| count.rows != 0)
            .map(|(name, count)| (name, count.json()))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::{Histogram, Kind, Opcodes, Operation};
    use jolt_riscv::SourceInlineKey;
    use serde_json::json;

    #[test]
    fn separates_source_opcodes_and_their_expansions() {
        let opcodes = Opcodes::new();
        let mut histogram = Histogram::default();
        for (word, rows) in [
            (0xc000_000b_u32, 2),
            (0xc000_100b, 2),
            (0xc000_200b, 2),
            (0xc200_000b, 26),
            (0xc200_100b, 43),
            (0xc200_200b, 13),
            (0xc200_300b, 13),
        ] {
            let inline = SourceInlineKey {
                opcode: (word & 0x7f) as u8,
                funct3: ((word >> 12) & 7) as u8,
                funct7: (word >> 25) as u8,
            };
            let op = opcodes.opcode(Kind::Inline, Operation::decode(Kind::Inline, Some(inline)));
            for row in 0..rows {
                histogram.observe(op, row == 0);
            }
        }
        for kind in [Kind::LD, Kind::DIVU, Kind::MULHU, Kind::MUL, Kind::REMU] {
            histogram.observe(opcodes.opcode(kind, Operation::decode(kind, None)), true);
        }
        assert_eq!(
            json!(histogram.json(&opcodes)),
            json!({
                "ld": {"instructions": 1, "rows": 1},
                "divu": {"instructions": 1, "rows": 1},
                "mulhu": {"instructions": 1, "rows": 1},
                "mul": {"instructions": 1, "rows": 1},
                "remu": {"instructions": 1, "rows": 1},
                "fmul128": {"instructions": 1, "rows": 2},
                "fmacc128": {"instructions": 1, "rows": 2},
                "fhorner128": {"instructions": 1, "rows": 2},
                "keccak_f": {"instructions": 1, "rows": 26},
                "keccak_f_xor": {"instructions": 1, "rows": 43},
                "sha3_256_64": {"instructions": 1, "rows": 13},
                "keccak256_64": {"instructions": 1, "rows": 13},
            })
        );
    }
}
