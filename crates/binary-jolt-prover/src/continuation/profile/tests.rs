use super::*;
use binary_jolt_arith::family::capacity::RecordEntry;
use binary_jolt_verifier::admission::descriptor::rows::RV64IM_ALL_XBIGINT;
use std::error::Error;

// keep: (e) only an exact production descriptor can use defaults, and a bad pin cannot retry
#[test]
fn profile_identity_and_caller_precedence() -> Result<(), Box<dyn Error>> {
    let row = rows::scoped_eth_block(RV64IM_ALL_XBIGINT)?;
    let table = &[GeneratedProfile {
        digest: row.digest(),
        log_T: 25,
        capacities: [1; RecordType::COUNT],
    }];
    let mut fields = row.fields().clone();
    fields.caps.tiles -= 1;
    let restricted = RegistrationDescriptor::new(fields)?;
    for (descriptor, bits) in [(&restricted, 25), (&row, 24)] {
        assert!(matches!(
            RunProfile::lookup(descriptor, bits, None, table),
            Err(ChunkingError::NoRunProfile { .. })
        ));
    }
    let bad = CapacityProfile::from_capacities([(RecordType::GfMultiply(0), 1 << 26)])?;
    assert!(matches!(
        RunProfile::lookup(&row, 25, Some(bad), table),
        Err(ChunkingError::ProfileRefused {
            continuation: Some(_),
            ..
        })
    ));
    let pinned = CapacityProfile::from_capacities([(RecordType::GfMultiply(0), 9)])?;
    let caller = RunProfile::lookup(&row, 25, Some(pinned.clone()), table)?;
    assert_eq!(caller.source(), ProfileSource::Caller);
    assert_eq!(caller.capacities(), &pinned);
    Ok(())
}

// keep: (c) any failed coordinate or check selects the complete run vector
#[test]
fn declaration_falls_back_as_a_vector() -> Result<(), Box<dyn Error>> {
    let a = RecordType::StraddleLoad(0);
    let b = RecordType::StraddleStore(0);
    let run = RunProfile {
        digest: rows::scoped_eth_block(RV64IM_ALL_XBIGINT)?.digest(),
        log_T: 25,
        profile: CapacityProfile::from_capacities([(a, 9), (b, 32)])?,
        source: ProfileSource::Caller,
    };
    let mut checks = 0;
    for (capacity, expected) in [(10, Declaration::OutsideProfile), (8, Declaration::Refused)] {
        let (result, reason) = run.declare(
            DeclarationRule::Trial,
            || {
                RecordEntries::new([
                    RecordEntry::new(a, capacity, Some(1))?,
                    RecordEntry::new(b, 1, Some(1))?,
                ])
            },
            |_| {
                checks += 1;
                false
            },
        )?;
        assert_eq!(reason, expected);
        assert_eq!(result, run.profile);
    }
    assert_eq!(checks, 1);
    Ok(())
}

// keep: (e) Single remains legal without Last, and an unavailable RAM pin excludes all roles
#[test]
fn role_sets_respect_horizon_and_pin() -> Result<(), Box<dyn Error>> {
    let mask = (1 << 6) | (1 << 8);
    let single = RoleExponents::check(mask, None, 3, |role, _| {
        if role == Role::Last {
            Err(EdgeRefusal::Width)
        } else {
            Ok(())
        }
    })?;
    assert_eq!(
        single,
        RoleExponents {
            single: mask,
            ..RoleExponents::default()
        }
    );
    let pair = RoleExponents::check(mask, Some(8), 2, |_, _| Ok(()))?;
    assert_eq!((pair.first, pair.middle, pair.last), (1 << 8, 0, 1 << 8));
    assert!(matches!(
        RoleExponents::check(mask, Some(7), 3, |_, _| Ok(())),
        Err(ChunkingError::ProfileRefused {
            single: EdgeRefusal::NoExponent,
            continuation: Some(EdgeRefusal::NoExponent),
        })
    ));
    Ok(())
}
