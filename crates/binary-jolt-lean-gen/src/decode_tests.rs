//! Renders `Tests/Decode/`: seeded `#guard` vectors that check the Lean semantics of the
//! decode table (`Bytecode/Eval.lean`) against Rust's own evaluation.
//!
//! [`DECODE_TEST_FILES`] lists the files. Each draws its sources from its own `ChaCha8Rng`
//! stream, so a file can change without moving the vectors of the others, and
//! `Tests/Decode.lean` imports them all.
//!
//! `Variant.lineFor` is rendered from the four configurations of [`LINE_REPRESENTATIVES`], and
//! `loadFormForTable` and `storeFormForTable` from two of them (with and without Zicclsm).
//! `check_representatives` (run by `render_decode`) checks that every configuration's lines and
//! configured load and store forms are its representative's, so the line and output vectors
//! evaluate only the representatives. `Configuration.lean` checks the Lean `zicclsm` and `ap`
//! flags that pick the representative, and `Metadata/` reads `Variant.lineFor` in every
//! configuration.
//! `Lines/` and `Tables` evaluate configured loads, base stores and straddle forms.
//! `Outputs/` exercises configured stores through `Words::compute`.

use std::{error::Error, fmt::Write as _};

use binary_jolt_arith::decode::SourceParts;
use binary_jolt_arith::{
    eval, load_form_for, shift_form, store_form, store_form_for, straddle_form, AccessKind, Addon,
    BaseWords, BranchCondition, BytecodeRow, Configuration, Form, KeyKind, Layout, Line, Rails,
    ShiftKind, Source, Sources, Variant, Words, BRANCH_FORM,
};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::generated::Render;
use crate::{configuration_value, every_configuration, form, option, word, words, HEADER};

/// The module that imports every decode test file.
pub const DECODE_TESTS_PATH: &str = "BinaryJoltQed/Tests/Decode.lean";

/// Every decode test file, relative to `BinaryJoltQed/`, with its renderer. The line and output
/// files are indexed by [`LINE_REPRESENTATIVES`] and the output files also by [`FAMILIES`].
pub const DECODE_TEST_FILES: [(&str, Render); 25] = [
    (
        "BinaryJoltQed/Tests/Decode/Configuration.lean",
        render_configuration,
    ),
    ("BinaryJoltQed/Tests/Decode/Sources.lean", render_sources),
    (
        "BinaryJoltQed/Tests/Decode/Lines/RV64I.lean",
        render_lines::<0>,
    ),
    (
        "BinaryJoltQed/Tests/Decode/Lines/Xgf128.lean",
        render_lines::<1>,
    ),
    (
        "BinaryJoltQed/Tests/Decode/Lines/Zicclsm.lean",
        render_lines::<2>,
    ),
    (
        "BinaryJoltQed/Tests/Decode/Lines/ZicclsmXgf128.lean",
        render_lines::<3>,
    ),
    (
        "BinaryJoltQed/Tests/Decode/Outputs/RV64I/Access.lean",
        render_outputs::<0, 0>,
    ),
    (
        "BinaryJoltQed/Tests/Decode/Outputs/RV64I/Shift.lean",
        render_outputs::<0, 1>,
    ),
    (
        "BinaryJoltQed/Tests/Decode/Outputs/RV64I/Branch.lean",
        render_outputs::<0, 2>,
    ),
    (
        "BinaryJoltQed/Tests/Decode/Outputs/RV64I/Other.lean",
        render_outputs::<0, 3>,
    ),
    (
        "BinaryJoltQed/Tests/Decode/Outputs/Xgf128/Access.lean",
        render_outputs::<1, 0>,
    ),
    (
        "BinaryJoltQed/Tests/Decode/Outputs/Xgf128/Shift.lean",
        render_outputs::<1, 1>,
    ),
    (
        "BinaryJoltQed/Tests/Decode/Outputs/Xgf128/Branch.lean",
        render_outputs::<1, 2>,
    ),
    (
        "BinaryJoltQed/Tests/Decode/Outputs/Xgf128/Other.lean",
        render_outputs::<1, 3>,
    ),
    (
        "BinaryJoltQed/Tests/Decode/Outputs/Zicclsm/Access.lean",
        render_outputs::<2, 0>,
    ),
    (
        "BinaryJoltQed/Tests/Decode/Outputs/Zicclsm/Shift.lean",
        render_outputs::<2, 1>,
    ),
    (
        "BinaryJoltQed/Tests/Decode/Outputs/Zicclsm/Branch.lean",
        render_outputs::<2, 2>,
    ),
    (
        "BinaryJoltQed/Tests/Decode/Outputs/Zicclsm/Other.lean",
        render_outputs::<2, 3>,
    ),
    (
        "BinaryJoltQed/Tests/Decode/Outputs/ZicclsmXgf128/Access.lean",
        render_outputs::<3, 0>,
    ),
    (
        "BinaryJoltQed/Tests/Decode/Outputs/ZicclsmXgf128/Shift.lean",
        render_outputs::<3, 1>,
    ),
    (
        "BinaryJoltQed/Tests/Decode/Outputs/ZicclsmXgf128/Branch.lean",
        render_outputs::<3, 2>,
    ),
    (
        "BinaryJoltQed/Tests/Decode/Outputs/ZicclsmXgf128/Other.lean",
        render_outputs::<3, 3>,
    ),
    ("BinaryJoltQed/Tests/Decode/Tables.lean", render_tables),
    (
        "BinaryJoltQed/Tests/Decode/Metadata/Base.lean",
        render_metadata::<false>,
    ),
    (
        "BinaryJoltQed/Tests/Decode/Metadata/Xbigint.lean",
        render_metadata::<true>,
    ),
];

/// The four configurations `Variant.lineFor` is rendered from, in its match order: RV64I,
/// Xgf128 (odd-PC expansion without Zicclsm), Zicclsm, and Zicclsm with Xgf128.
pub(crate) const LINE_REPRESENTATIVES: [Configuration; 4] = [
    Configuration::RV64I,
    Configuration::ALL[8],
    Configuration::ALL[2],
    Configuration::ALL[10],
];

/// The names of [`LINE_REPRESENTATIVES`] in file paths and headings.
const REPRESENTATIVE_NAMES: [&str; 4] = ["RV64I", "Xgf128", "Zicclsm", "ZicclsmXgf128"];

/// The variant families the output vectors are split by, read from a variant's base line:
/// memory accesses, then shifts, then branches, then everything else, which includes the
/// invalid row with no variant.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Family {
    Access,
    Shift,
    Branch,
    Other,
}

/// The families in the order of [`DECODE_TEST_FILES`], with their headings.
const FAMILIES: [(Family, &str); 4] = [
    (Family::Access, "memory accesses"),
    (Family::Shift, "shifts"),
    (Family::Branch, "branches"),
    (
        Family::Other,
        "arithmetic, jumps, system calls, extensions and invalid rows",
    ),
];

impl Family {
    fn of(variant: Option<Variant>) -> Self {
        let Some(line) = variant.map(Variant::line) else {
            return Self::Other;
        };
        if line.access.is_some() {
            Self::Access
        } else if line.shift.is_some() {
            Self::Shift
        } else if line.branch.is_some() {
            Self::Branch
        } else {
            Self::Other
        }
    }
}

const VECTOR_SEED: u64 = 0x6a6f_6c74_7276_3634;
/// One vector per variant at each position, so both word boundaries and both ends are hit.
const VECTOR_POSITIONS: [u8; 4] = [0, 31, 32, 63];
/// Source sets on which every positional form is evaluated at every position.
const TABLE_SOURCE_SETS: usize = 2;

/// The `ChaCha8Rng` stream of one test file. Streams: sources 1, tables 4, lines `0x10 + r`,
/// outputs `0x20 + 4r + f` for representative `r` and family `f`.
fn vector_rng(stream: u64) -> ChaCha8Rng {
    let mut rng = ChaCha8Rng::seed_from_u64(VECTOR_SEED);
    rng.set_stream(stream);
    rng
}

/// The representative whose lines `Variant.lineFor` gives `configuration`: it matches on
/// `zicclsm`, then on `ap`, in constant time.
fn line_representative(configuration: Configuration) -> Configuration {
    if configuration.zicclsm() && configuration.ap() {
        Configuration::ALL[10]
    } else if configuration.zicclsm() {
        Configuration::ALL[2]
    } else if configuration.ap() {
        Configuration::ALL[8]
    } else {
        Configuration::RV64I
    }
}

/// Checks that every configuration has its representative's lines and configured load and store
/// forms, which is what rendering `Variant.lineFor`, `loadFormForTable` and `storeFormForTable`
/// from the representatives assumes. Cost: for each of the 64 configurations, 48 line
/// comparisons and $14 \cdot 8$ comparisons of a load and a store form. The line comparison
/// formats both values with `Debug` and scans their strings. The form comparisons construct
/// both forms and scan their terms.
pub(crate) fn check_representatives() -> Result<(), Box<dyn Error>> {
    for configuration in every_configuration() {
        let representative = line_representative(configuration);
        for variant in Variant::ALL {
            if format!("{:?}", variant.line_for(configuration))
                != format!("{:?}", variant.line_for(representative))
            {
                return Err(format!(
                    "{variant:?} has a different line under mask {} than under its representative, mask {}",
                    configuration.mask(),
                    representative.mask()
                )
                .into());
            }
        }
        for kind in AccessKind::ALL {
            for offset in 0..8 {
                if load_form_for(kind, offset, configuration)?.terms()
                    != load_form_for(kind, offset, representative)?.terms()
                    || store_form_for(kind, offset, configuration)?.terms()
                        != store_form_for(kind, offset, representative)?.terms()
                {
                    return Err(format!(
                        "the {kind:?} load or store form at offset {offset} differs under mask {} from its representative, mask {}",
                        configuration.mask(),
                        representative.mask()
                    )
                    .into());
                }
            }
        }
    }
    Ok(())
}

/// One test file: the header, the import of `Bytecode/Eval.lean`, the module docstring and the
/// checks. Formatting takes time linear in the emitted bytes.
fn test_file(title: &str, doc: &str, body: &str) -> String {
    format!("{HEADER}\nimport BinaryJoltQed.Bytecode.Eval\n\n/-!\n# Decode tests: {title}\n\n{doc}\n-/\n\nnamespace BinaryJoltQed.Tests.Decode\n\nopen BinaryJoltQed.Bytecode\n\n{body}\nend BinaryJoltQed.Tests.Decode\n")
}

/// `Tests/Decode.lean`, which imports every decode test file. It renders each file once, scans
/// the rendered bytes to count checks, and emits one import per file.
pub fn render_decode_tests() -> Result<String, Box<dyn Error>> {
    let mut guards = 0;
    for (_, render) in DECODE_TEST_FILES {
        guards += render()?.matches("#guard").count();
    }
    let mut out = String::from(HEADER);
    out.push('\n');
    for (path, _) in DECODE_TEST_FILES {
        let module = path
            .trim_start_matches("BinaryJoltQed/")
            .trim_end_matches(".lean")
            .replace('/', ".");
        let _ = writeln!(out, "import BinaryJoltQed.{module}");
    }
    let _ = write!(
        out,
        "\n/-!\n# Decode tests\n\n\
         {guards} seeded `#guard` tests that check the Lean semantics of the decode table,\n\
         `Bytecode/Eval.lean`, against Rust's evaluation in `binary-jolt-arith`, in the files\n\
         this module imports. `Configuration` checks every mask's flags, catalogue sizes,\n\
         membership in `Configuration::ALL` and access selectors. `Sources` checks the source\n\
         words built from raw row, base and part inputs. `Lines/` checks Rust's evaluation of\n\
         every line form and its shift, configured load, base store and straddle forms in each\n\
         of the four configurations used to render `Variant.lineFor`. `Outputs/` checks the\n\
         complete local output computation, including configured stores, on one-hot positions\n\
         0 through 7 per representative configuration and variant family. `Tables` checks\n\
         shifts at every position and configured loads, base stores and straddle forms at\n\
         every access offset. `Metadata/` checks every\n\
         configuration's line metadata and dense selectors, without and with Xbigint. The\n\
         generator checks that every other configuration has its representative's lines and\n\
         configured load and store forms\n\
         (`crates/binary-jolt-lean-gen/src/decode_tests.rs::check_representatives`). Each value on\n\
         the right of a check is what Rust computed, so a table entry rendered wrongly, or a Lean\n\
         semantics that disagrees with Rust's, fails the build.\n\
         -/\n",
    );
    Ok(out)
}

/// Emits one guard per mask and one per mask and access kind. Each mask guard scans at most
/// 32 enumerated masks and computes the flags and catalogue sizes in constant time. Each
/// selector guard scans at most the access catalogue. Formatting is linear in the emitted bytes.
fn render_configuration() -> Result<String, Box<dyn Error>> {
    let mut out = String::new();
    for configuration in every_configuration() {
        let _ = writeln!(
            out,
            "#guard checkConfiguration {} {} {} {} false {} {} {}",
            configuration_value(configuration),
            configuration.mask(),
            Configuration::ALL.contains(&configuration),
            configuration.ap(),
            configuration.adv(),
            configuration.variant_count(),
            configuration.access_count()
        );
    }
    out.push('\n');
    for configuration in every_configuration() {
        for kind in AccessKind::ALL {
            let _ = writeln!(
                out,
                "#guard checkAccessSelector {} .{kind:?} ({})",
                configuration_value(configuration),
                option(configuration.access_selector(kind), |index| index
                    .to_string())
            );
        }
    }
    Ok(test_file(
        "configurations",
        "Every mask's profile gates, catalogue sizes, membership in `Configuration::ALL` and access\nselectors. The `ap` flag checked here, with the `zicclsm` field, picks the representative whose\nlines `Variant.lineFor` gives a configuration.",
        &out,
    ))
}

/// Builds one fixed-size source vector per test position and spends time linear in the
/// emitted bytes formatting the guards.
fn render_sources() -> Result<String, Box<dyn Error>> {
    let mut rng = vector_rng(1);
    let mut out = String::new();
    for pos in VECTOR_POSITIONS {
        let (row, base, parts, lowest) = source_inputs(&mut rng, pos);
        let s = Sources::from_parts(&row, &base, parts, lowest);
        let _ = writeln!(out, "#guard checkSources\n  {{ exit := {}, mode := none, tag := none, variant := none, pc := {}, imm := {}, fallThroughPc := {}, pcPlusImm := {}, rs1 := 0#8, rs2 := 0#8, rd := 0#8 }}\n  {{ rs1Value := {}, rs2Value := {}, rdWriteValue := {}, rdPreValue := {}, ramReadValue := {}, nextPc := {}, prevAddress := {}, prevFT2 := {} }}\n  {{ inc := {}, ramIndex := {}, pos := {pos}#8, keysDiffer := {}, shouldBranch := {}, jalrLowBit := {} }}\n  {} {}\n", row.exit, word(row.pc), word(row.imm), word(row.fall_through_pc), word(row.pc_plus_imm), word(base.rs1_value), word(base.rs2_value), word(base.rd_write_value), word(base.rd_pre_value), word(base.ram_read_value), word(base.next_pc), word(base.prev_address), word(base.prev_ft2), word(parts.inc), word(parts.ram_index), parts.keys_differ, parts.should_branch, parts.jalr_low_bit, word(lowest), source_words(&s));
    }
    Ok(test_file(
        "sources",
        "Every source word is checked from raw row, base, parts and lowest-address inputs.",
        &out,
    ))
}

/// Every line form and its shift, configured load, base store and straddle forms in representative `R`.
/// Visits each variant and test position once. At each position it builds one fixed-size
/// source vector and evaluates each applicable form in time linear in its terms. Formatting
/// takes time linear in the emitted bytes.
fn render_lines<const R: usize>() -> Result<String, Box<dyn Error>> {
    let (configuration, name) = representative(R)?;
    let mut rng = vector_rng(0x10 + R as u64);
    let mut out = String::new();
    for variant in Variant::ALL {
        let line = variant.line_for(configuration);
        for pos in VECTOR_POSITIONS {
            let s = sources(&mut rng, pos);
            let values = words(forms_of(&line).iter().map(|f| eval(f, &s)));
            let shift = match line.shift {
                Some(sh) => eval(shift_form(sh.kind, pos)?.terms(), &s),
                None => 0,
            };
            let (load, store, straddle) = match line.access.and_then(|a| a.kind) {
                Some(k) => (
                    eval(load_form_for(k, pos & 7, configuration)?.terms(), &s),
                    eval(store_form(k, pos & 7)?.terms(), &s),
                    eval(straddle_form(k, pos & 7)?.terms(), &s),
                ),
                None => (0, 0, 0),
            };
            let _ = writeln!(
                out,
                "#guard check {} {}\n  .{variant:?} {values}\n  {} {} {} {}\n",
                configuration_value(configuration),
                source_words(&s),
                word(shift),
                word(load),
                word(store),
                word(straddle)
            );
        }
    }
    Ok(test_file(
        &format!("lines in {name}"),
        &format!("These guards evaluate every catalogue variant's line forms and its shift, configured load,\nbase store and straddle forms at both ends and both word boundaries in {name}. The generator\nuses this configuration as one of four representatives for `Variant.lineFor` and checks\nthat each configuration matches its representative's lines and configured load and store\nforms. The `Outputs/` guards exercise configured stores."),
        &out,
    ))
}

/// Rust's complete local output computation on one-hot positions, in representative `R`, for
/// the variants of family `F`. Sets up one fixed layout and scans the variants once. For each
/// matching variant it builds 16 inputs, runs one `Words::compute` per input and formats the
/// guards in time linear in their bytes.
fn render_outputs<const R: usize, const F: usize>() -> Result<String, Box<dyn Error>> {
    let (configuration, name) = representative(R)?;
    let &(family, heading) = FAMILIES.get(F).ok_or("output family index out of range")?;
    let mut rng = vector_rng(0x20 + 4 * R as u64 + F as u64);
    let layout = Layout::new_with_configuration(20, 20, 0x1000, configuration)?;
    let mut out = String::new();
    for variant in Variant::ALL
        .into_iter()
        .map(Some)
        .chain([None])
        .filter(|variant| Family::of(*variant) == family)
    {
        for pos in 0..8 {
            for exit in [false, true] {
                let (mut row, base, parts, _) = source_inputs(&mut rng, pos);
                row.variant = variant;
                row.exit = exit;
                let mut bits = [parts.inc, 0, 0, 0];
                layout.write_ram_index(&mut bits, parts.ram_index & ((1 << 20) - 1))?;
                layout.write_pos(&mut bits, pos)?;
                for (bit, flag) in [
                    (layout.keys_differ(), parts.keys_differ),
                    (layout.should_branch(), parts.should_branch),
                    (layout.jalr_low_bit(), parts.jalr_low_bit),
                ] {
                    if let Some(word) = bits.get_mut(bit / 64) {
                        *word |= u64::from(flag) << (bit % 64);
                    }
                }
                let sources = Sources::new(&layout, &row, &base, &bits);
                let values = Words::compute(&layout, &row, &base, &bits);
                let _ = writeln!(
                    out,
                    "#guard checkOutputs {} {exit} ({}) {}\n  {} {} {} {}\n",
                    configuration_value(configuration),
                    option(variant, |v| format!(".{v:?}")),
                    source_words(&sources),
                    word(values.rd_expected),
                    word(values.next_pc_expected),
                    word(values.store_inc),
                    word(values.control_residual)
                );
            }
        }
    }
    Ok(test_file(
        &format!("outputs of {heading} in {name}"),
        &format!("Rust's complete local output computation on one-hot positions, for {heading}, in {name},\nat positions 0 through 7 with Exit off and on."),
        &out,
    ))
}

/// Per source set, evaluates each shift kind at 64 positions and the configured load, base
/// store and straddle forms of each access kind at eight offsets in two configurations. Each
/// evaluation is linear in the form's terms. Formatting takes time linear in the emitted bytes.
fn render_tables() -> Result<String, Box<dyn Error>> {
    let mut rng = vector_rng(4);
    let mut out = String::new();
    for _ in 0..TABLE_SOURCE_SETS {
        let s = sources(&mut rng, 0);
        let sw = source_words(&s);
        for kind in ShiftKind::ALL {
            let values = (0..64u8)
                .map(|pos| Ok(eval(shift_form(kind, pos)?.terms(), &s)))
                .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
            let _ = writeln!(
                out,
                "#guard checkShiftTable {sw}\n  .{kind:?} {}\n",
                words(values.into_iter())
            );
        }
        for configuration in [Configuration::RV64I, Configuration::ALL[2]] {
            for kind in AccessKind::ALL {
                let load = (0..8u8)
                    .map(|offset| {
                        Ok(eval(
                            load_form_for(kind, offset, configuration)?.terms(),
                            &s,
                        ))
                    })
                    .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
                let store = (0..8u8)
                    .map(|offset| Ok(eval(store_form(kind, offset)?.terms(), &s)))
                    .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
                let straddle = (0..8u8)
                    .map(|offset| Ok(eval(straddle_form(kind, offset)?.terms(), &s)))
                    .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
                let _ = writeln!(
                    out,
                    "#guard checkAccessTable {} {sw}\n  .{kind:?} {}\n  {}\n  {}\n",
                    configuration_value(configuration),
                    words(load.into_iter()),
                    words(store.into_iter()),
                    words(straddle.into_iter())
                );
            }
        }
    }
    Ok(test_file(
        "positional tables",
        "These guards check shifts at every position and configured loads, base stores and straddle\nforms at every access offset, with and without Zicclsm. The `Outputs/` guards exercise\nconfigured stores.",
        &out,
    ))
}

/// Every configuration's line metadata and dense selectors, and each catalogue index, for the
/// configurations with Xbigint (`X`) or without it. Scans all 64 masks and visits each variant
/// for each of the 32 matching masks. Each guard computes one line and one dense selector
/// (a variant catalogue scan). Formatting takes time linear in the emitted bytes.
fn render_metadata<const X: bool>() -> Result<String, Box<dyn Error>> {
    let mut out = String::new();
    for configuration in every_configuration().filter(|c| c.contains(Addon::Xbigint) == X) {
        for variant in Variant::ALL {
            let _ = writeln!(out, "#guard {}", metadata(configuration, variant));
        }
    }
    let (title, which) = if X {
        (
            "metadata with Xbigint",
            "with Xbigint (masks 32 to 63, outside `Configuration::ALL`)",
        )
    } else {
        (
            "metadata without Xbigint",
            "without Xbigint (masks 0 to 31, `Configuration::ALL`)",
        )
    };
    Ok(test_file(
        title,
        &format!("Every configuration's line metadata and dense selector, and each catalogue index, for the\nconfigurations {which}."),
        &out,
    ))
}

/// The representative at index `index` of [`LINE_REPRESENTATIVES`] and its name.
fn representative(index: usize) -> Result<(Configuration, &'static str), Box<dyn Error>> {
    LINE_REPRESENTATIVES
        .get(index)
        .copied()
        .zip(REPRESENTATIVE_NAMES.get(index).copied())
        .ok_or_else(|| "representative index out of range".into())
}

fn source_inputs(rng: &mut ChaCha8Rng, pos: u8) -> (BytecodeRow, BaseWords, SourceParts, u64) {
    let row = BytecodeRow {
        exit: pos & 1 == 1,
        pair: false,
        mode: None,
        tag: None,
        call: None,
        variant: None,
        pc: rng.next_u64(),
        imm: rng.next_u64(),
        fall_through_pc: rng.next_u64(),
        pc_plus_imm: rng.next_u64(),
        rs1: 0,
        rs2: 0,
        rd: 0,
    };
    let base = BaseWords {
        rs1_value: rng.next_u64(),
        rs2_value: rng.next_u64(),
        rd_write_value: rng.next_u64(),
        ram_read_value: rng.next_u64(),
        next_pc: rng.next_u64(),
        rd_pre_value: rng.next_u64(),
        prev_address: rng.next_u64(),
        prev_ft2: rng.next_u64(),
    };
    let flags = rng.next_u64();
    let parts = SourceParts {
        inc: rng.next_u64(),
        ram_index: rng.next_u64(),
        pos,
        keys_differ: flags & 1 == 1,
        should_branch: flags & 2 == 2,
        jalr_low_bit: flags & 4 == 4,
    };
    (row, base, parts, rng.next_u64())
}

fn sources(rng: &mut ChaCha8Rng, pos: u8) -> Sources {
    let (row, base, parts, lowest) = source_inputs(rng, pos);
    Sources::from_parts(&row, &base, parts, lowest)
}

fn source_words(s: &Sources) -> String {
    words(Source::ALL.iter().map(|src| s.get(*src)))
}

fn forms_of(line: &Line) -> Vec<Form> {
    let mut forms = match line.rails {
        Rails::None => vec![],
        Rails::Adder { left, right, sum } => vec![left, right, sum],
        Rails::And { left, right, out } => vec![left, right, out],
        Rails::Compare { keys, less_than } => {
            let (left, right) = keys.keys();
            vec![left, right, less_than]
        }
    };
    forms.extend([
        line.rd_expected,
        line.next_pc_expected,
        line.control,
        BRANCH_FORM,
    ]);
    forms
}

fn index_of<T: PartialEq>(all: &[T], value: &T) -> usize {
    all.iter().position(|x| x == value).unwrap_or(all.len())
}

/// A line's metadata as Rust's indices and its shift amount form, with absent kinds
/// represented by the enumeration length and the dense selector represented by an option.
fn metadata(configuration: Configuration, variant: Variant) -> String {
    let line = variant.line_for(configuration);
    let shift = line.shift.map_or_else(
        || "none".to_owned(),
        |sh| format!("some ({}, {})", sh.kind.index(), form(sh.amount)),
    );
    let access = line.access.map_or_else(
        || "none".to_owned(),
        |a| {
            let kind = a.kind.map_or(AccessKind::ALL.len(), AccessKind::index);
            format!("some ({}, {kind})", a.width)
        },
    );
    let branch = line.branch.map_or(BranchCondition::ALL.len(), |b| {
        index_of(&BranchCondition::ALL, &b)
    });
    let keys = variant
        .key_kind()
        .map_or(KeyKind::ALL.len(), KeyKind::index);
    format!(
        "checkMetadata {} .{variant:?} {} ({shift}) ({access}) {branch} {keys} ({})",
        configuration_value(configuration),
        variant.index(),
        option(configuration.selector(variant), |index| index.to_string())
    )
}
