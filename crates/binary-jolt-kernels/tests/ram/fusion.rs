use super::Fixture;
use crate::support::{on_pool, ONE, ZERO};
use binary_jolt_kernels::memory::ReadCycles;
use binary_jolt_kernels::ram::{RamCore, RamError, RamOptions};
use binary_jolt_kernels::registers::{RegistersCore, RegistersError};
use jolt_field::F128;
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::ProveRounds;

fn registers(
    fixture: &Fixture,
    cycles: Option<ReadCycles>,
) -> Result<RegistersCore, RegistersError> {
    RegistersCore::with_initial(
        fixture.memory.clone(),
        fixture.inc.clone(),
        &fixture.cycle_point,
        [3, 5, 7].map(F128::from_raw),
        &[ZERO; 64],
        cycles,
    )
}

fn ram(fixture: &Fixture, cycles: Option<ReadCycles>) -> Result<RamCore, RamError> {
    RamCore::new_native(
        fixture.memory.clone(),
        fixture.inc.clone(),
        &fixture.initial,
        fixture.lift.clone(),
        &fixture.cycle_point,
        RamOptions::default(),
        None,
        cycles,
    )
}

/// Each member's messages and final values, then RAM's address column.
type Sent = ([Vec<UnivariatePoly<F128>>; 2], [[F128; 2]; 2], Vec<F128>);

/// Registers then RAM in each round, as in batch `memory.read`; both members
/// end with the last round.
fn drive(fixture: &Fixture, cycles: Option<ReadCycles>) -> Sent {
    let mut registers = registers(fixture, cycles.clone()).unwrap();
    let mut ram = ram(fixture, cycles).unwrap();
    let rounds = ram.num_rounds();
    let offsets = [rounds - registers.num_rounds(), 0];
    let mut claims = [F128::from_raw(3), F128::from_raw(5)];
    let mut messages = [Vec::new(), Vec::new()];
    for (round, &challenge) in fixture.challenges.iter().enumerate() {
        let members: [&mut dyn ProveRounds<F128>; 2] = [&mut registers, &mut ram];
        for (index, member) in members.into_iter().enumerate() {
            let Some(local) = round.checked_sub(offsets[index]) else {
                continue;
            };
            let bind = (local > 0).then(|| fixture.challenges[round - 1]);
            let message = member.prove_round(bind, local, claims[index]).unwrap();
            claims[index] = message.evaluate(challenge);
            messages[index].push(message);
        }
    }
    let last = fixture.challenges[rounds - 1];
    registers.finish_rounds(last).unwrap();
    ram.finish_rounds(last).unwrap();
    let values = [registers.final_values(), ram.final_values().unwrap()];
    (messages, values, ram.into_address_column().unwrap())
}

// keep: (a) members sharing a cycle cell build none and send the messages they send alone
#[test]
fn shared_cycles_preserve_messages() {
    on_pool(4, || {
        for log_t in [1, 2, 7, 14] {
            let fixture = Fixture::new(log_t, 6);
            let alone = drive(&fixture, None);
            let cycles = ReadCycles::new(&fixture.cycle_point).unwrap();
            let built = ReadCycles::built();
            let shared = drive(&fixture, Some(cycles));
            assert_eq!(ReadCycles::built(), built, "log_t {log_t}: cells built");
            assert_eq!(shared, alone, "log_t {log_t}");
        }
    });
}

// keep: (e) a member refuses a cycle cell at another point
#[test]
fn members_refuse_a_cell_at_another_point() {
    let fixture = Fixture::new(3, 6);
    let mut point = fixture.cycle_point.clone();
    point[0] += ONE;
    let cycles = ReadCycles::new(&point).unwrap();
    assert!(matches!(
        registers(&fixture, Some(cycles.clone())),
        Err(RegistersError::SharedCycles)
    ));
    assert!(matches!(
        ram(&fixture, Some(cycles)),
        Err(RamError::SharedCycles)
    ));
}
