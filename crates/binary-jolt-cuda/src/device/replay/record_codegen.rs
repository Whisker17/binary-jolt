//! Logical record packing lowered from the arithmetic catalog's primitive reads.

use binary_jolt_arith::integer::{BitRead, MOpcode, RecordFlag, RecordWord, SourceBit};
use std::error::Error;
use std::fmt::Write;
use std::fs;
use std::path::Path;

pub(super) fn generate(out: &Path) -> Result<(), Box<dyn Error>> {
    let mut text = String::from(
        "#pragma once\nDEVICE_TRACE_FN unsigned device_trace_record_stride(unsigned opcode) {\n  switch(opcode) {\n",
    );
    for (index, opcode) in MOpcode::ALL.into_iter().enumerate() {
        writeln!(
            text,
            "    case {index}: return {};",
            opcode.class().logical_bits().div_ceil(8)
        )?;
    }
    text.push_str("    default: return 0;\n  }\n}\n");
    text.push_str(
        "DEVICE_TRACE_FN void device_trace_record_pack(unsigned opcode, U rs1, U rs2, U rd, const binary_jolt_m::Record& r, uint8_t* out) {\n  switch(opcode) {\n",
    );
    for (index, opcode) in MOpcode::ALL.into_iter().enumerate() {
        let class = opcode.class();
        let mut bits = vec!["0".to_owned(); class.logical_bits().div_ceil(8) as usize * 8];
        for view in class.views() {
            for bit in 0..view.kind.width(class.width()) {
                let read = view
                    .kind
                    .read(class.width(), bit)
                    .ok_or("logical view has no primitive source read")?;
                let expression =
                    match read {
                        BitRead::Source(source) => source_expression(source),
                        BitRead::Sum(left, right) => {
                            format!("({}^{})", source_expression(left), source_expression(right))
                        }
                        BitRead::Quotient { bit } => format!(
                        "(r.position<{} && {}+r.position<{} ? ((r.advice>>({}+r.position))&1) : 0)",
                        class.width().bits(), bit, class.width().bits(), bit
                    ),
                        BitRead::Gap { bit } => format!(
                            "(r.position<{} && {}<r.position ? ((r.advice>>{})&1) : 0)",
                            class.width().bits(),
                            bit,
                            bit
                        ),
                    };
                let target = bits
                    .get_mut((view.offset + bit) as usize)
                    .ok_or("logical view exceeds its record")?;
                *target = expression;
            }
        }
        writeln!(text, "    case {index}:")?;
        for (byte, bits) in bits.as_chunks::<8>().0.iter().enumerate() {
            let value = bits
                .iter()
                .enumerate()
                .filter(|(_, expression)| expression.as_str() != "0")
                .map(|(bit, expression)| format!("(U({expression})<<{bit})"))
                .collect::<Vec<_>>()
                .join("|");
            writeln!(text, "      out[{byte}]=uint8_t({value});")?;
        }
        text.push_str("      return;\n");
    }
    text.push_str("    default: return;\n  }\n}\n");
    fs::write(out.join("device_trace_records_generated.cuh"), text)?;
    Ok(())
}

fn source_expression(source: SourceBit) -> String {
    match source {
        SourceBit::Word { word, bit } => {
            let word = match word {
                RecordWord::Rs1 => "rs1",
                RecordWord::Rs2 => "rs2",
                RecordWord::Rd => "rd",
                RecordWord::Advice => "r.advice",
            };
            format!("(({word}>>{bit})&1)")
        }
        SourceBit::Flag(flag) => match flag {
            RecordFlag::ZeroDivisor => "r.zero_divisor",
            RecordFlag::Overflow => "r.overflow",
            RecordFlag::KeysDiffer => "r.keys_differ",
        }
        .to_owned(),
    }
}
