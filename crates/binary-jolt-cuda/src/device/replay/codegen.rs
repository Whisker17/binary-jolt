//! Build-time structural generation from the source decoder and arithmetic owners.
use std::collections::BTreeMap;
use std::error::Error;
use std::fmt::Write;
use std::fs;
use std::path::Path;

use binary_jolt_arith::bytecode::variant_code;
use binary_jolt_arith::device_trace::DecodeCase;
use binary_jolt_arith::integer::{m_cuda_source, MOpcode};
use binary_jolt_arith::lanes::LaneLayout;
use binary_jolt_arith::straddle::LEGACY_STRADDLE_ROWS;
use binary_jolt_arith::{Addon, Bytecode, Configuration, Layout, Mode, Variant};
use binary_jolt_isa::decode_instruction;
use jolt_riscv::{
    SourceInstruction, SourceInstructionKind as Kind, EBREAK_WORD, JOLT_SUCCESS_WORD,
};

#[path = "record_codegen.rs"]
mod record_codegen;

pub fn generate(out: &Path) -> Result<(), Box<dyn Error>> {
    record_codegen::generate(out)?;
    fs::write(out.join("device_trace_m_generated.cuh"), m_cuda_source())?;
    let base_decoder = Decoder::new(Configuration::RV64I)?;
    let mut base_header = text_header(&base_decoder, Configuration::RV64I)?;
    write_variant_codes(
        &mut base_header,
        "DEVICE_TRACE_VARIANT_CODES",
        Configuration::RV64I,
    )?;
    fs::write(out.join("device_trace_generated.cuh"), base_header)?;
    let (mut z_header, table_bytes) = zicclsm(
        Configuration::RV64I.with(Addon::Zicclsm),
        "device_trace_zicclsm",
    )?;
    let base_z = Configuration::RV64I.with(Addon::Zicclsm);
    let m_z = base_z.with(Addon::M);
    // Runtime capture steps use the base table's selector and entry functions.
    // M inserts ADVICE after every base selector except SUCCESS's and keeps the
    // ROM unchanged; no capture step is a halt, so no step selects SUCCESS.
    for variant in base_z
        .variants()
        .filter(|&variant| variant != Variant::SUCCESS)
    {
        if base_z.selector(variant) != m_z.selector(variant) {
            return Err("M changes a capture selector".into());
        }
    }
    if base_z.log_register_count() != m_z.log_register_count() {
        return Err("M changes the capture register width".into());
    }
    let m = Configuration::RV64I.with(Addon::M);
    let m_decoder = Decoder::new(m)?;
    let mut header = String::from("namespace device_trace_m_tables {\n");
    header.push_str(&text_header(&m_decoder, m)?);
    header.push_str("#ifdef DEVICE_TRACE_FN\nstruct Tables {\n");
    for name in [
        "EBREAK",
        "SUCCESS",
        "RS1",
        "RS2",
        "RD",
        "IMM",
        "SIGN",
        "WRAP",
        "PCIMM",
        "PCIMM_HIGH",
    ] {
        writeln!(
            header,
            "static constexpr unsigned {name}=DEVICE_TRACE_{name};"
        )?;
    }
    writeln!(
        header,
        "static constexpr unsigned REGBITS={};",
        m.log_register_count()
    )?;
    header.push_str("static DEVICE_TRACE_FN const DeviceTraceMeta& meta(unsigned m) { return DEVICE_TRACE_META[m]; }\nstatic DEVICE_TRACE_FN unsigned lookup(unsigned key) { return DEVICE_TRACE_LOOKUP[key]; }\n};\n");
    header.push_str("#endif\n");
    write_variant_codes(&mut header, "VARIANT_CODES", m)?;
    header.push_str("}\n");
    let (mz_header, mz_bytes) = zicclsm(m.with(Addon::Zicclsm), "device_trace_m_zicclsm")?;
    header.push_str(&mz_header);
    let m_bytes = m_decoder.cases.len() * META_BYTES + m_decoder.lookup.len() + m.variant_count();
    let base_bytes = base_decoder.cases.len() * META_BYTES
        + base_decoder.lookup.len()
        + Configuration::RV64I.variant_count();
    let total_bytes = base_bytes + table_bytes + m_bytes + mz_bytes;
    let mut tables = vec![
        "DEVICE_TRACE_META".to_owned(),
        "DEVICE_TRACE_LOOKUP".to_owned(),
        "DEVICE_TRACE_VARIANT_CODES".to_owned(),
    ];
    for table in [
        "META",
        "LOOKUP",
        "VARIANT_CODES",
        "ROM",
        "ENTRY",
        "STRADDLE_LOAD",
        "STRADDLE_LOAD_X0",
        "STRADDLE_STORE",
    ] {
        tables.push(format!("device_trace_zicclsm::{table}"));
    }
    for prefix in ["device_trace_m_tables::", "device_trace_m_zicclsm::"] {
        let names = if prefix == "device_trace_m_tables::" {
            vec!["DEVICE_TRACE_META", "DEVICE_TRACE_LOOKUP", "VARIANT_CODES"]
        } else {
            vec![
                "META",
                "LOOKUP",
                "VARIANT_CODES",
                "ROM",
                "ENTRY",
                "STRADDLE_LOAD",
                "STRADDLE_LOAD_X0",
                "STRADDLE_STORE",
            ]
        };
        tables.extend(names.into_iter().map(|name| format!("{prefix}{name}")));
    }
    let sizes = tables
        .iter()
        .map(|table| format!("sizeof({table})"))
        .collect::<Vec<_>>()
        .join("+");
    writeln!(
        header,
        "static_assert({sizes}=={total_bytes}, \"resident decoder tables priced by codegen\");"
    )?;
    fs::write(out.join("device_trace_generated_m_tables.cuh"), header)?;
    z_header.push_str("#include \"device_trace_generated_m_tables.cuh\"\n");
    fs::write(out.join("device_trace_generated_zicclsm.cuh"), z_header)?;
    fs::write(
        out.join("device_trace_tables.rs"),
        format!(
            "/// Bytes of the configured decode and capture tables resident in the CUDA module.\n\
             pub(crate) const CONFIGURED_TABLE_BYTES: usize = {};\n\
             #[cfg(test)]\n\
             pub(crate) const ZICCLSM_TABLE_BYTES: usize = {};\n",
            grouped(total_bytes),
            grouped(table_bytes)
        ),
    )?;
    Ok(())
}

/// A decimal literal with `_` between digit groups.
fn grouped(value: usize) -> String {
    let digits = value.to_string();
    let mut out = String::new();
    for (i, digit) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push('_');
        }
        out.push(digit);
    }
    out
}

#[derive(Clone)]
struct GeneratedCase {
    metadata: DecodeCase,
    advice_code: u32,
}

/// Raw-word decode metadata of one configuration: per source kind, the cases for
/// rd != 0 and rd == 0 with the architectural operand presence, and the
/// `opcode|f3<<7|f7<<10` key table into them.
struct Decoder {
    cases: Vec<(Vec<GeneratedCase>, [bool; 3])>,
    lookup: Vec<u8>,
    ebreak: usize,
    success: usize,
}

impl Decoder {
    fn new(configuration: Configuration) -> Result<Self, Box<dyn Error>> {
        let mut cases = Vec::new();
        let mut kinds = BTreeMap::new();
        let mut lookup = vec![255; 1 << 17];
        let profile = configuration.source_profile();
        for key in 0..(1_u32 << 17) {
            let op = key & 127;
            let f3 = (key >> 7) & 7;
            let f7 = key >> 10;
            let word = op | (f3 << 12) | (f7 << 25) | (1 << 15) | (2 << 20) | (3 << 7);
            // SYSTEM legality includes the immediate and all register fields.
            let word = if op == 0x73 {
                op | (f3 << 12) | (f7 << 25)
            } else {
                word
            };
            let Ok(source) = decode_instruction(word, 0, false, &profile) else {
                continue;
            };
            let kind = source.kind();
            let supported = binary_jolt_arith::device_trace::source_kinds()
                .any(|base| base == kind)
                || configuration.m() && Mode::for_source(kind).is_some();
            if !supported {
                continue;
            }
            let index = if let Some(&index) = kinds.get(&format!("{kind:?}")) {
                index
            } else {
                let mut source = source;
                let operands = source.row().operands;
                // SYSTEM distinguishes EBREAK by bit 20, absent in this key. A
                // separate exact-word branch below uses its owner-generated case.
                let mut generated = Vec::new();
                for rd in [3, 0] {
                    source = source.map_row(|mut row| {
                        if row.operands.rd.is_some() {
                            row.operands.rd = Some(rd);
                        }
                        row
                    });
                    generated.push(decode_case(&source, configuration)?);
                }
                let index = u8::try_from(cases.len())?;
                cases.push((
                    generated,
                    [
                        operands.rs1.is_some(),
                        operands.rs2.is_some(),
                        operands.rd.is_some(),
                    ],
                ));
                let _ = kinds.insert(format!("{kind:?}"), index);
                index
            };
            lookup[key as usize] = index;
        }
        // ECALL and EBREAK share a decode key but have distinct canonical selectors.
        let ebreak = decode_instruction(EBREAK_WORD, 0, false, &profile)?;
        let case = DecodeCase::from_source_in(&ebreak, configuration)?.ok_or("EBREAK absent")?;
        let ebreak = cases.len();
        cases.push((
            vec![
                GeneratedCase {
                    metadata: case,
                    advice_code: 0
                };
                2
            ],
            [false; 3],
        ));
        let _ = kinds.insert(format!("{:?}", Kind::EBREAK), ebreak as u8);
        // The key loop assumes nonzero operands on custom opcodes. The kernel
        // dispatches the reserved zero-operand success word separately.
        let success = decode_instruction(JOLT_SUCCESS_WORD, 0, false, &profile)?;
        let case = DecodeCase::from_source_in(&success, configuration)?.ok_or("SUCCESS absent")?;
        let success = cases.len();
        cases.push((
            vec![
                GeneratedCase {
                    metadata: case,
                    advice_code: 0
                };
                2
            ],
            [false; 3],
        ));
        let _ = kinds.insert(format!("{:?}", Kind::JoltSuccess), u8::try_from(success)?);
        if kinds.len()
            != binary_jolt_arith::device_trace::source_kinds().count()
                + usize::from(configuration.m()) * MOpcode::ALL.len()
        {
            return Err("source coverage differs".into());
        }
        Ok(Self {
            cases,
            lookup,
            ebreak,
            success,
        })
    }

    /// The initializer rows of the `Meta` array.
    fn write_meta(&self, text: &mut String) -> Result<(), Box<dyn Error>> {
        for (cases, arch) in &self.cases {
            text.push_str("{{");
            for case in cases {
                write_case(text, &case.metadata, case.advice_code)?;
                text.push(',');
            }
            writeln!(
                text,
                "}},{{{},{},{}}}}},",
                u8::from(arch[0]),
                u8::from(arch[1]),
                u8::from(arch[2])
            )?;
        }
        Ok(())
    }

    /// The initializer rows of the key table.
    fn write_lookup(&self, text: &mut String) -> Result<(), Box<dyn Error>> {
        for chunk in self.lookup.chunks(64) {
            for index in chunk {
                write!(text, "{index},")?;
            }
            text.push('\n');
        }
        Ok(())
    }
}

fn decode_case(
    source: &SourceInstruction,
    configuration: Configuration,
) -> Result<GeneratedCase, Box<dyn Error>> {
    let Some(mode) = Mode::for_source(source.kind()) else {
        return DecodeCase::from_source_in(source, configuration)?
            .map(|metadata| GeneratedCase {
                metadata,
                advice_code: 0,
            })
            .ok_or_else(|| "DeviceTrace metadata absent".into());
    };
    let layout = Layout::new_with_configuration(11, 1, 0, configuration)?;
    let code = Bytecode::preprocess(std::slice::from_ref(source), &layout)?;
    let row = code.rows().first().ok_or("M bytecode row absent")?;
    let registers = [u32::from(row.rs1), u32::from(row.rs2), u32::from(row.rd)];
    let mut face = *row;
    face.rs1 = 0;
    face.rs2 = 0;
    face.rd = 0;
    let mut case = DecodeCase::from_row(&face, configuration, 0, code.pc_base())?
        .ok_or("M metadata absent")?;
    case.registers = registers;
    case.flags |= (mode.code() + 1) << 8;
    Ok(GeneratedCase {
        metadata: case,
        advice_code: row.mode.map_or(0, Mode::code),
    })
}

fn write_case(
    text: &mut String,
    case: &DecodeCase,
    advice_code: u32,
) -> Result<(), Box<dyn Error>> {
    write!(
        text,
        "{{{},{{{},{},{}}},{},{advice_code},{{{}ull,{}ull,{}ull,{}ull}}}}",
        case.variant,
        case.registers[0],
        case.registers[1],
        case.registers[2],
        case.flags,
        case.face[0],
        case.face[1],
        case.face[2],
        case.face[3]
    )?;
    Ok(())
}

/// The catalogue code of each dense selector of `configuration`: the trace stores
/// selectors, and the bytecode view stores codes.
fn write_variant_codes(
    text: &mut String,
    name: &str,
    configuration: Configuration,
) -> Result<(), Box<dyn Error>> {
    write!(text, "DEVICE_TRACE_TABLE unsigned char {name}[] = {{")?;
    for variant in configuration.variants() {
        write!(text, "{},", variant_code(Some(variant)))?;
    }
    text.push_str("};\n");
    Ok(())
}

fn text_header(decoder: &Decoder, configuration: Configuration) -> Result<String, Box<dyn Error>> {
    let mut text =
        String::from("// Generated from source decode, BytecodeRow, Variant, and Codec.\n");
    text.push_str("struct DeviceTraceCase { unsigned variant, regs[3], flags, advice_code; uint64_t face[4]; };\nstruct DeviceTraceMeta { DeviceTraceCase cases[2]; unsigned arch[3]; };\n");
    writeln!(
        text,
        "constexpr unsigned DEVICE_TRACE_EBREAK = {};\nconstexpr unsigned DEVICE_TRACE_SUCCESS = {};",
        decoder.ebreak, decoder.success
    )?;
    text.push_str("DEVICE_TRACE_TABLE DeviceTraceMeta DEVICE_TRACE_META[] = {\n");
    decoder.write_meta(&mut text)?;
    text.push_str("};\n");
    text.push_str("DEVICE_TRACE_TABLE unsigned char DEVICE_TRACE_LOOKUP[] = {\n");
    decoder.write_lookup(&mut text)?;
    text.push_str("};\n");
    let lanes = LaneLayout::new(configuration);
    writeln!(text, "constexpr unsigned DEVICE_TRACE_RS1={}, DEVICE_TRACE_RS2={}, DEVICE_TRACE_RD={}, DEVICE_TRACE_IMM={}, DEVICE_TRACE_SIGN={}, DEVICE_TRACE_WRAP={}, DEVICE_TRACE_PCIMM={}, DEVICE_TRACE_PCIMM_HIGH={};",
        lanes.rs1.start,lanes.rs2.start,lanes.rd.start,lanes.imm_low.start,lanes.sign_nonmem,lanes.mem_upper_wrap,lanes.pc_plus_imm_low.start,lanes.pc_plus_imm_high.start)?;
    Ok(text)
}

/// Header contract notes, emitted verbatim into the zicclsm header.
const ZICCLSM_CONTRACT: &str = "\
// Every name is in namespace device_trace_zicclsm, so this header and
// device_trace_generated.cuh share a translation unit. META and LOOKUP decode
// text words as in the rv64i header; Case::variant is the zicclsm selector and
// faces use the zicclsm lanes. RS2 and RD start the nonzero-name lanes, whose
// hidden names 32, 34 and 36 follow x31.
//
// ROM node k sits at rom_pc0 + 4k + 1. Its Case carries register names (not
// labels) and a face with the register and Exit lanes set and the IMM, SIGN,
// WRAP, PCIMM and PCIMM_HIGH lanes clear: setup fills those from the placed row.
// Case flag bit 5 marks a row whose PCPlusImm a relation reads; on every other
// row setup stores PC there (`Codec::reads_pc_plus_imm`). Roles:
// ROM_RETURN  JALR_X0 rs2=36, node 0: next = (x[rs2] + Imm) & ~1. It has no
//             successor, and `successor` is 0.
// otherwise   next = rom_pc0 + 4*successor + 1. ROM_EXIT is set exactly when
//             successor != k + 1, which is then the row's PCPlusImm.
// ROM_MEMORY  imm is the byte offset before normalization; the canonical Imm is
//             imm - lowest, formed once at setup. relative = x[rs2] + Imm is the
//             address relative to lowest (x34 holds the absolute origin address),
//             word = relative >> 3, pos = relative & 7, and word - origin_word,
//             with origin_word = (origin ea - lowest) >> 3, is 0 or 1 and selects
//             the origin's post-word or the second word's pre-word. Lowest is
//             never subtracted again.
// ROM_STORE   SB: the data is x[rd]'s pre-value; no register is written.
// ROM_WRITES  the row writes x[rd]. Every other row writes no register.
// Non-memory rows have Imm = imm. ADD, AND and OR compute x[rs1] op (x[rs2]^Imm),
// SUB x[rs1] - x[rs2], SLL and SRL shift x[rs2] by (x[rs1]^Imm) & 63, CAPADDR is
// the origin's absolute address and CAPRET its fall-through PC.
// ENTRY[selector][canonical rd] is a straddling access's first node; a store's
// canonical rd is its data register. 0 marks no entry: node 0 is never one.
// STRADDLE_* hold the rows a straddle adds, return included, by log2 width.
";

/// Sizes of the generated `Meta`, `Node` and `ENTRY` element types, which the
/// CUDA source asserts.
const META_BYTES: usize = 128;
const NODE_BYTES: usize = 72;
const ENTRY_BYTES: usize = 2;

/// The zicclsm header and the bytes of its tables.
fn zicclsm(
    configuration: Configuration,
    namespace: &str,
) -> Result<(String, usize), Box<dyn Error>> {
    let decoder = Decoder::new(configuration)?;
    let mut text = format!(
        "// Generated from source decode, BytecodeRow, Variant, Codec, and the capture ROM, for {configuration}.\n"
    );
    text.push_str(ZICCLSM_CONTRACT);
    writeln!(text, "namespace {namespace} {{")?;
    text.push_str("struct Case { unsigned variant, regs[3], flags, advice_code; uint64_t face[4]; };\nstruct Meta { Case cases[2]; unsigned arch[3]; };\n");
    writeln!(text, "constexpr unsigned EBREAK = {};", decoder.ebreak)?;
    writeln!(text, "constexpr unsigned SUCCESS = {};", decoder.success)?;
    text.push_str("DEVICE_TRACE_TABLE Meta META[] = {\n");
    decoder.write_meta(&mut text)?;
    text.push_str("};\nDEVICE_TRACE_TABLE unsigned char LOOKUP[] = {\n");
    decoder.write_lookup(&mut text)?;
    text.push_str("};\n");
    write_variant_codes(&mut text, "VARIANT_CODES", configuration)?;
    let lanes = LaneLayout::new(configuration);
    writeln!(
        text,
        "constexpr unsigned RS1={}, RS2={}, RD={}, IMM={}, SIGN={}, WRAP={}, PCIMM={}, PCIMM_HIGH={}, EXIT={};",
        lanes.rs1.start,
        lanes.rs2.start,
        lanes.rd.start,
        lanes.imm_low.start,
        lanes.sign_nonmem,
        lanes.mem_upper_wrap,
        lanes.pc_plus_imm_low.start,
        lanes.pc_plus_imm_high.start,
        lanes.exit.start
    )?;

    /// Selectors emitted for the device's legacy table ABI, in selector order.
    const VARIANTS: [Variant; 14] = [
        Variant::ADD,
        Variant::SUB,
        Variant::AND,
        Variant::OR,
        Variant::SLL,
        Variant::SRL,
        Variant::LB,
        Variant::LD,
        Variant::LBU,
        Variant::SB,
        Variant::JALR_X0,
        Variant::LOAD1_X0,
        Variant::CAPADDR,
        Variant::CAPRET,
    ];
    let variant_count = configuration.variant_count();
    writeln!(text, "constexpr unsigned VARIANTS={variant_count};")?;
    for variant in VARIANTS {
        let selector = configuration
            .selector(variant)
            .unwrap_or(variant_count + variant.index());
        writeln!(text, "constexpr unsigned VARIANT_{variant:?}={selector};")?;
    }
    text.push_str("enum : unsigned { ROM_MEMORY=1, ROM_STORE=2, ROM_WRITES=4, ROM_EXIT=8, ROM_RETURN=16 };\nstruct Node { Case c; uint64_t imm; unsigned successor, roles; };\n");
    text.push_str("constexpr unsigned ROM_ROWS=0;\nDEVICE_TRACE_TABLE Node ROM[] = {\n{},};\n");
    text.push_str("DEVICE_TRACE_TABLE unsigned short ENTRY[VARIANTS][32] = {\n");
    for _ in 0..variant_count {
        text.push('{');
        for _ in 0..32 {
            text.push_str("0,");
        }
        text.push_str("},\n");
    }
    text.push_str("};\n");
    for (name, rows) in ["LOAD", "LOAD_X0", "STORE"]
        .into_iter()
        .zip(LEGACY_STRADDLE_ROWS)
    {
        writeln!(
            text,
            "DEVICE_TRACE_TABLE unsigned char STRADDLE_{name}[4] = {{{},{},{},{}}};",
            rows[0], rows[1], rows[2], rows[3]
        )?;
    }
    text.push_str("#ifdef DEVICE_TRACE_FN\nstruct Tables {\n");
    for name in [
        "EBREAK",
        "SUCCESS",
        "RS1",
        "RS2",
        "RD",
        "IMM",
        "SIGN",
        "WRAP",
        "PCIMM",
        "PCIMM_HIGH",
        "EXIT",
        "ROM_ROWS",
        "ROM_MEMORY",
        "ROM_WRITES",
    ] {
        writeln!(
            text,
            "static constexpr unsigned {name}={namespace}::{name};"
        )?;
    }
    writeln!(
        text,
        "static constexpr unsigned REGBITS={};",
        configuration.log_register_count()
    )?;
    for variant in VARIANTS {
        writeln!(
            text,
            "static constexpr unsigned VARIANT_{variant:?}={namespace}::VARIANT_{variant:?};"
        )?;
    }
    text.push_str("static DEVICE_TRACE_FN const Meta& meta(unsigned m) { return META[m]; }\nstatic DEVICE_TRACE_FN const Node& node(unsigned k) { return ROM[k]; }\nstatic DEVICE_TRACE_FN unsigned entry(unsigned s,unsigned r) { return ENTRY[s][r]; }\nstatic DEVICE_TRACE_FN unsigned variant_code(unsigned s) { return VARIANT_CODES[s]; }\n");
    text.push_str("static DEVICE_TRACE_FN unsigned lookup(unsigned key) { return LOOKUP[key]; }\n");
    text.push_str("};\n#endif\n}\n");
    let table_bytes = decoder.cases.len() * META_BYTES
        + decoder.lookup.len()
        + variant_count
        + NODE_BYTES
        + variant_count * 32 * ENTRY_BYTES
        + 3 * 4;
    Ok((text, table_bytes))
}
