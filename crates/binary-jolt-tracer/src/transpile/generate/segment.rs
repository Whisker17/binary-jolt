use binary_jolt_isa::INSTRUCTION_BYTES;
use std::{collections::BTreeMap, fmt::Write};

use binary_jolt_arith::{
    family::capacity::RecordType,
    straddle::{source_kind, Pair},
    AccessKind, KeccakCallExt,
};
use binary_jolt_isa::{BinaryMultiply, KeccakCall, PortCall};
use jolt_riscv::{NormalizedOperands, SourceInstructionKind as Kind};
use tracer::instruction::Instruction;

use super::literal;
use crate::{segment::RecordDomains, transpile::TranspileError};

mod bigint;
mod reachability;

use bigint::write_segment_bigint;
pub(super) use reachability::reachable;

const NO_DOMAIN: u64 = u8::MAX as u64 + 1;

pub(super) struct SegmentCodegen {
    starts: BTreeMap<u64, Option<u8>>,
    straddles: [u8; RecordType::STRADDLE_CLASSES],
}

impl SegmentCodegen {
    pub(super) fn new(domains: &RecordDomains) -> Self {
        Self {
            starts: domains.starts().iter().copied().collect(),
            straddles: domains.straddles(),
        }
    }

    pub(super) fn domain(&self, pc: u64) -> Option<u8> {
        self.starts.get(&pc).copied().flatten()
    }

    // The low half selects the ordinary domain. The high half indexes the
    // crossing table when the effective address spans two words.
    pub(super) fn access_metadata(&self, pc: u64, kind: Kind, rd: u8) -> u64 {
        let access = source_kind(kind, rd).map_or(0, |kind| kind.index() as u64);
        (access << 32) | self.domain(pc).map_or(NO_DOMAIN, u64::from)
    }

    #[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
    pub(super) fn preamble(&self, out: &mut String) {
        writeln!(out, "#define JOLT_SEGMENT\n#define NO_DOMAIN {NO_DOMAIN}").unwrap();
        out.push_str("static const uint16_t straddle_domains[][8] = {\n");
        for kind in AccessKind::ALL {
            write!(out, "[{}]={{", kind.index()).unwrap();
            for offset in 0..8 {
                let domain = RecordType::straddle(Pair { kind, offset })
                    .and_then(RecordType::straddle_index)
                    .map_or(NO_DOMAIN, |index| u64::from(self.straddles[index]));
                write!(out, "{domain},").unwrap();
            }
            out.push_str("},\n");
        }
        out.push_str("};\n");
    }

    #[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
    pub(super) fn count(&self, out: &mut String, pc: u64) {
        if let Some(domain) = self.domain(pc) {
            writeln!(out, "++segment->counts[{domain}];").unwrap();
        }
        out.push_str("++count;\n");
    }

    #[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
    pub(super) fn binary(
        &self,
        out: &mut String,
        binary: BinaryMultiply,
        pc: u64,
        operands: NormalizedOperands,
    ) -> Result<(), TranspileError> {
        let (Some(rd), Some(rs1), Some(rs2)) = (operands.rd, operands.rs1, operands.rs2) else {
            return Err(TranspileError::TraceLog("native segment binary operands"));
        };
        let register = |r| {
            if r == 0 {
                "UINT64_C(0)".to_owned()
            } else {
                format!("r{r}")
            }
        };
        match binary {
            BinaryMultiply::Clmul | BinaryMultiply::Clmulh | BinaryMultiply::Clmulr => {
                if rd != 0 {
                    let shift = match binary {
                        BinaryMultiply::Clmul => 0,
                        BinaryMultiply::Clmulh => 64,
                        _ => 63,
                    };
                    writeln!(
                        out,
                        "r{rd}=(uint64_t)(segment_clmul({},{})>>{shift});",
                        register(rs1),
                        register(rs2),
                    )
                    .unwrap();
                }
                self.count(out, pc);
                writeln!(
                    out,
                    "ip={};goto dispatch;",
                    literal(pc.wrapping_add(INSTRUCTION_BYTES))
                )
                .unwrap();
            }
            BinaryMultiply::Fmul128 | BinaryMultiply::Fmacc128 | BinaryMultiply::Fhorner128 => {
                let (a0, a1, b0, b1) = match binary {
                    BinaryMultiply::Fhorner128 => (rd, rd + 1, rs1, rs1 + 1),
                    _ => (rs1, rs1 + 1, rs2, rs2 + 1),
                };
                writeln!(out, "{{u128 product=segment_gf(r{a0},r{a1},r{b0},r{b1});").unwrap();
                let xor = match binary {
                    BinaryMultiply::Fmacc128 => Some(rd),
                    BinaryMultiply::Fhorner128 => Some(rs2),
                    _ => None,
                };
                if let Some(r) = xor {
                    writeln!(out, "product^=(u128)r{r}|((u128)r{}<<64);", r + 1).unwrap();
                }
                writeln!(
                    out,
                    "r{rd}=(uint64_t)product;r{}=(uint64_t)(product>>64);}}",
                    rd + 1
                )
                .unwrap();
                self.count(out, pc);
                writeln!(
                    out,
                    "ip={};goto dispatch;",
                    literal(pc.wrapping_add(INSTRUCTION_BYTES))
                )
                .unwrap();
            }
        }
        Ok(())
    }
}

#[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
pub(super) fn write_segment_ports<'a>(
    out: &mut String,
    instructions: impl Iterator<Item = &'a Instruction>,
) {
    let calls: BTreeMap<_, _> = instructions
        .filter_map(|instruction| {
            PortCall::from_key(instruction.source_instruction().row().inline?)
        })
        .map(|call| (call.advice_code(), call))
        .collect();
    if calls
        .values()
        .any(|call| matches!(call, PortCall::Keccak(_)))
    {
        out.push_str(include_str!("segment/keccak.h"));
    }
    if calls
        .values()
        .any(|call| matches!(call, PortCall::Bigint(_)))
    {
        write_segment_bigint(out);
    }
    out.push_str(
        "static int segment_fast_port(NodeLog *node,const uint64_t *bases,unsigned call,SegmentPort *port){\n\
         switch(call){\n",
    );
    for (&code, &call) in &calls {
        let ports: Vec<_> = call.ports().collect();
        let writer = ports.iter().position(|port| port.access.writes());
        let Some(writer) = writer else {
            continue;
        };
        writeln!(out, "case {code}:").unwrap();
        for port in &ports {
            let base = port.base_register - PortCall::ROW_OPERANDS.0;
            let offset = port.ram_first_word * 8;
            let store = u8::from(port.access.writes());
            writeln!(
                out,
                "if(bases[{base}]>UINT64_MAX-{offset} || !segment_port_ram(node,bases[{base}]+{offset},{},{store}))return 0;",
                port.words
            )
            .unwrap();
        }
        for (index, port) in ports.iter().enumerate() {
            let base = port.base_register - PortCall::ROW_OPERANDS.0;
            let offset = port.ram_first_word * 8;
            writeln!(
                out,
                "port->input[{index}]=(PortInput){{bases[{base}]+{offset},node->ram+(bases[{base}]+{offset}-BASE_RAM_START)/8,{}}};",
                port.words
            )
            .unwrap();
        }
        writeln!(out, "port->writer={writer};").unwrap();
        match call {
            PortCall::Keccak(flavour) => {
                let (state, message) = match flavour {
                    KeccakCall::KeccakF => (ports[0].words, 0),
                    KeccakCall::KeccakFXor => (ports[0].words, ports[1].words),
                    KeccakCall::Sha3_256_64 | KeccakCall::Keccak256_64 => {
                        (0, ports[0].words + ports[1].words)
                    }
                };
                writeln!(
                    out,
                    "jolt_segment_keccak(port->post,port->input[0].words,port->input[1].words,{state},{message},{},{});",
                    literal(flavour.initialization_constant(8)),
                    literal(flavour.initialization_constant(16)),
                )
                .unwrap();
            }
            PortCall::Bigint(flavour) if flavour.is_inverse() => writeln!(
                out,
                "if(!jolt_segment_invmod(port->post,port->input[0].words,{}))return 0;",
                flavour.prime_slot()
            )
            .unwrap(),
            PortCall::Bigint(flavour) => writeln!(
                out,
                "jolt_segment_mulmod(port->post,port->input[0].words,port->input[1].words,{});",
                flavour.prime_slot()
            )
            .unwrap(),
        }
        out.push_str("return 1;\n");
    }
    out.push_str("default:return 0;\n}\n}\n");
    out.push_str(include_str!("segment/port.c"));
}
