//! Check class maxima and report expected grinding for the maintained reference shapes.

#[cfg(feature = "test-utils")]
use binary_jolt_planner::{catalogue::Mode, family_levels};
use std::error::Error;
use std::io::{self, BufWriter, Write};
#[cfg(feature = "test-utils")]
use std::{ffi::OsStr, path::Path};

use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::{Addon, Configuration, FamilyKind, Layout};
use binary_jolt_planner::grinding_census;
use binary_jolt_verifier::commitment::StaticGeometry;
use binary_jolt_verifier::key::FamilyEntry;
use binary_jolt_verifier::statement::FamilyDescriptor;
use binary_jolt_verifier::whir::params::ParameterSet;

#[expect(
    non_snake_case,
    reason = "protocol dimensions use established notation"
)]
fn main() -> Result<(), Box<dyn Error>> {
    #[cfg(feature = "test-utils")]
    {
        let mut args = std::env::args_os().skip(1);
        match args.next().as_deref().and_then(OsStr::to_str) {
            Some("--family-level-bootstrap") => {
                let path = args.next().ok_or("missing bootstrap certificate path")?;
                if args.next().is_some() {
                    return Err("expected one bootstrap certificate path".into());
                }
                return family_levels::bootstrap(Path::new(&path));
            }
            Some(mode @ ("--continuation-write" | "--continuation-check")) => {
                use binary_jolt_planner::family_levels;
                return family_levels::continuation_file(mode == "--continuation-write");
            }
            Some(mode @ ("--family-level-write" | "--family-level-check")) => {
                let replays = args.next().ok_or("missing replay directory")?;
                let output = args.next().ok_or("missing family-level output path")?;
                let mode = if mode == "--family-level-write" {
                    Mode::Write
                } else {
                    Mode::Check
                };
                return family_levels::publish(
                    mode,
                    Path::new(&replays),
                    Path::new(&output),
                    args.next().as_deref().map(Path::new),
                );
            }
            Some(mode @ ("--family-level-shortfalls" | "--family-level-h2")) => {
                let input = args.next().ok_or("missing family-level input path")?;
                let shortfalls = family_levels::shortfalls(Path::new(&input))?;
                let mut out = io::stdout().lock();
                for shortfall in &shortfalls {
                    writeln!(out, "{shortfall}")?;
                }
                if mode == "--family-level-h2" && !shortfalls.is_empty() {
                    return Err("family-level inputs contain H2 shortfalls".into());
                }
                return Ok(());
            }
            _ => {}
        }
    }
    let mut out = BufWriter::new(io::stdout().lock());
    let configuration = Configuration::RV64I;
    let layout = Layout::new_with_configuration(12, 13, 0, configuration)?;
    for log_T in [20, 24, 26] {
        let descriptor = FamilyDescriptor::new(&layout, log_T, &[], &[])?;
        let mut report = grinding_census(&descriptor, None, ParameterSet::default())?;
        report["name"] = "SHA3".into();
        writeln!(out, "{report}")?;
    }
    let configuration = Configuration::RV64I
        .with(Addon::M)
        .with(Addon::Zicclsm)
        .with(Addon::Xkeccak);
    let layout = Layout::new_with_configuration(19, 26, 0, configuration)?;
    let families = FamilyEntry::of(configuration);
    let exponents = FamilyEntry::exponent_slots(&families)
        .map(|(entry, slot)| {
            if entry.kind == FamilyKind::Keccak.code() && slot == 0 {
                1 + entry.n_min()
            } else {
                0
            }
        })
        .collect::<Vec<_>>();
    let statics = StaticGeometry::configured(configuration, 19, 22)?;
    // Block 26437503, chunk 4: exact live counts recovered by the r4 replay.
    for (log_T, mul, mulhu) in [
        (24, 1_461_552, 1_359_824),
        (25, 2_918_486, 2_715_459),
        (26, 5_839_385, 5_433_113),
    ] {
        let counts = MOpcode::ALL.map(|opcode| match opcode {
            MOpcode::MUL => mul,
            MOpcode::MULHU => mulhu,
            _ => 0,
        });
        let descriptor = FamilyDescriptor::new(&layout, log_T, &families, &exponents)?
            .with_integer_counts(&counts)?;
        let mut report = grinding_census(&descriptor, Some(statics), ParameterSet::default())?;
        report["name"] = "Ethereum-block".into();
        report["block"] = 26_437_503u64.into();
        report["chunk"] = 4.into();
        writeln!(out, "{report}")?;
    }
    Ok(out.flush()?)
}
