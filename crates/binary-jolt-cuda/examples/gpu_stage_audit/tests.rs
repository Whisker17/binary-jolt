use std::io;

use binary_jolt_arith::integer::MOpcode;
use binary_jolt_verifier::bitz::auxiliary::AuxSource;
use binary_jolt_verifier::bitz::prepared::plan_records;

use super::workload::BITZ_AUDIT_T26_ITERS;
use super::{budget, Failure, Options};

// keep: (c) the audit plans its reference arenas within the device budget
#[test]
fn gpu_stage_audit_budget_fits() -> Result<(), Failure> {
    let failures = budget(&mut io::sink(), &Options::default())?;
    assert!(failures.is_empty(), "{failures:?}");
    Ok(())
}

// keep: (b) the timed T26 audit must exercise a later auxiliary WHIR level
#[test]
fn gpu_stage_audit_t26_workload_has_two_auxiliary_levels() -> Result<(), Failure> {
    let counts = MOpcode::ALL.map(|opcode| match opcode {
        MOpcode::MUL | MOpcode::MULH | MOpcode::DIV | MOpcode::REM => BITZ_AUDIT_T26_ITERS as u64,
        _ => 0,
    });
    let bitz = plan_records(&counts, 26)?.ok_or("no BitZ plan")?;
    let source = AuxSource::new(&bitz.schedule.levels, bitz.schedule.aux.as_ref())?
        .ok_or("no BitZ auxiliary oracle")?;
    let schedule = source.schedule()?;
    assert_eq!(schedule.levels().len(), 2);
    assert_eq!(schedule.levels()[0].lanes()?, 32);
    Ok(())
}
