use super::{drive, options, Accesses};
use crate::support::{ONE, ZERO};
use binary_jolt_kernels::memory::ports::{RamPortAccess, RamPortError, RamPortId, RamPortWord};
use binary_jolt_kernels::memory::{MemoryTrace, RamPortEvents};
use binary_jolt_kernels::ram::{RamCore, RamError, RamOptions, RamPortProtection, RamReadPorts};
use binary_jolt_kernels::round::RoundError;
use jolt_field::F128;
use std::sync::Arc;

const GAMMA: F128 = F128::from_raw(3);
const FAMILY: usize = 3;

/// At most one occurrence, at word 1 of the given cycle.
fn events(
    cycles: usize,
    words: usize,
    occurrence: Option<(usize, RamPortAccess)>,
) -> RamPortEvents {
    let id = RamPortId {
        family: FAMILY,
        record: 0,
        port: 0,
        lane: 0,
    };
    let word = |access| RamPortWord {
        id,
        address: 1,
        access,
    };
    let rows = occurrence.map(|(cycle, access)| (cycle, word(access)));
    RamPortEvents::new(cycles, words, rows).unwrap()
}

#[derive(Clone, Copy)]
struct Inputs<'a> {
    native_inc: &'a [u64],
    initial: &'a [(u64, u64)],
    r_bit: &'a [F128],
    r_cycle: &'a [F128],
    options: RamOptions,
    events: &'a RamPortEvents,
    protection: Option<&'a RamPortProtection<'a>>,
    q: Option<&'a [F128]>,
}

impl<'a> Inputs<'a> {
    /// Accepted over two cycles and four words when `events` is empty.
    const fn over(events: &'a RamPortEvents) -> Self {
        Self {
            native_inc: &[0, 0],
            initial: &[],
            r_bit: &[ZERO; 6],
            r_cycle: &[ONE],
            options: options(10, 4096),
            events,
            protection: None,
            q: None,
        }
    }

    fn core(&self, memory: &Arc<MemoryTrace>) -> Result<RamCore, RamError> {
        RamCore::new_with_ports(
            memory.clone(),
            self.native_inc,
            self.initial,
            self.r_bit,
            self.r_cycle,
            self.options,
            RamReadPorts {
                events: self.events,
                memory: None,
                protection: self.protection,
                q: self.q,
            },
        )
    }
}

// keep: (a) protection merges touching intervals and refuses reversed or outside ones
#[test]
fn protection_takes_a_checked_interval_union() {
    for (endpoints, expected) in [
        ([(0, 1), (1, 3)], Ok(0..3)),
        ([(1, 3), (0, 2)], Ok(0..3)),
        ([(0, 1), (3, 2)], Err((3, 2))),
        ([(0, 1), (3, 5)], Err((3, 5))),
    ] {
        let ranges = endpoints.map(|(start, end)| start..end);
        let protection = RamPortProtection::new(2, &ranges, GAMMA);
        let parameters = protection.map(|protection| {
            let (ranges, gamma) = protection.parameters();
            (ranges.to_vec(), gamma)
        });
        let expected = expected.map(|union| (vec![union], GAMMA));
        let expected = expected.map_err(|(start, end)| RamError::ProtectionRange {
            start,
            end,
            bound: 4,
        });
        assert_eq!(parameters, expected);
    }
}

// keep: (e) q is required exactly for protected writers, and each foreign or malformed input is refused
#[test]
fn scoped_inputs_are_checked() {
    let memory = Accesses::new(1, 2).memory();
    let range = std::slice::from_ref(&(1..2));
    let protection = RamPortProtection::new(2, range, GAMMA).unwrap();
    let foreign = RamPortProtection::new(3, range, GAMMA).unwrap();
    let read = RamPortAccess::Read { old: None };
    let write = |delta| RamPortAccess::Write { old: None, delta };
    let empty = RamPortEvents::EMPTY;
    let valid = Inputs::over(&empty);
    for (access, writer) in [
        (None, false),
        (Some(read), false),
        (Some(write(1)), true),
        (Some(write(0)), true),
    ] {
        let events = events(2, 4, access.map(|access| (0, access)));
        for protection in [None, Some(&protection)] {
            let required = writer && protection.is_some();
            for q in [None, Some(&[ONE, ZERO][..]), Some(&[ONE][..])] {
                let expected = match q {
                    None => required.then_some(RamError::MissingPortProtectionPoint),
                    Some(_) if !required => Some(RamError::UnexpectedPortProtectionPoint),
                    Some(q) => (q.len() != 2).then_some(RamError::PortProtectionPointLength {
                        expected: 2,
                        actual: 1,
                    }),
                };
                let inputs = Inputs {
                    events: &events,
                    protection,
                    q,
                    ..valid
                };
                let error = inputs.core(&memory).err();
                assert_eq!(error, expected, "access={access:?}, q={q:?}");
            }
        }
    }

    let refuse = |inputs: Inputs<'_>, expected| {
        assert_eq!(inputs.core(&memory).err(), Some(expected));
    };
    refuse(
        Inputs {
            native_inc: &[0],
            ..valid
        },
        RamError::IncLength {
            expected: 2,
            actual: 1,
        },
    );
    refuse(
        Inputs {
            r_bit: &[ZERO; 5],
            ..valid
        },
        RamError::BitPointLength {
            expected: 6,
            actual: 5,
        },
    );
    refuse(
        Inputs {
            protection: Some(&foreign),
            ..valid
        },
        RamError::ProtectionDomain {
            expected: 2,
            actual: 3,
        },
    );
    // Cycle 0 fits the 2-cycle, 4-word target, so only the recorded shape differs.
    // Cycle 2 lies outside it; the shape check precedes the store lookup by cycle.
    for (cycles, words, cycle) in [(4, 4, 0), (2, 8, 0), (4, 4, 2)] {
        let events = events(cycles, words, Some((cycle, read)));
        refuse(
            Inputs {
                events: &events,
                ..valid
            },
            RamError::Ports(RamPortError::Shape),
        );
    }
    // Options and the cycle point are checked before the events are projected.
    let outside = events(4, 4, Some((2, read)));
    let outside = Inputs {
        events: &outside,
        ..valid
    };
    for (phase_bits, block_entries, expected) in [
        (0, 4096, RamError::PhaseBits { bits: 0 }),
        (10, 0, RamError::BlockEntries { entries: 0 }),
    ] {
        let options = options(phase_bits, block_entries);
        refuse(Inputs { options, ..outside }, expected);
    }
    refuse(
        Inputs {
            r_cycle: &[],
            ..outside
        },
        RamError::PointLength {
            expected: 1,
            actual: 0,
        },
    );
    // One cycle admits an empty point by width; it is refused before the foreign
    // events are projected.
    let single = Inputs {
        native_inc: &[0],
        r_cycle: &[],
        ..outside
    };
    assert_eq!(
        single.core(&Accesses::new(0, 2).memory()).err(),
        Some(RamError::Round(RoundError::EmptyPoint))
    );
}

// keep: (c) one bit point gives the literal genesis, native protection and port write lifts
#[test]
fn one_bit_point_lifts_every_word() {
    let memory = |addresses, stores| {
        Accesses {
            address_bits: 2,
            addresses,
            stores,
        }
        .memory()
    };
    let write = RamPortAccess::Write {
        old: Some(2),
        delta: 1,
    };
    let events = events(2, 4, Some((0, write)));
    let ranges = [0..2, 1..3];
    let protection = RamPortProtection::new(2, &ranges, GAMMA).unwrap();
    let address = [ONE, ZERO];
    let r_cycle = [F128::from_raw(7)];
    let native_store = memory(vec![0, 1], vec![false, true]);

    // Word 1 is 2 before the port write, 3 before the native store, and 1 after it.
    // The port delta selects bit zero, and the native store delta selects bit one.
    for (first_bit, writer, native) in [(ZERO, ONE, ZERO), (ONE, ZERO, ONE)] {
        for protection in [None, Some(&protection)] {
            let gamma = protection.map_or(ZERO, |_| GAMMA);
            let inputs = Inputs {
                native_inc: &[0, 2],
                initial: &[(1, 2)],
                r_bit: &[first_bit, ZERO, ZERO, ZERO, ZERO, ZERO],
                r_cycle: &r_cycle,
                protection,
                q: protection.map(|_| &address[..]),
                ..Inputs::over(&events)
            };
            let mut core = inputs.core(&native_store).unwrap();
            let z = ONE + gamma * native;
            let claim = r_cycle[0] * z + gamma * (ONE + r_cycle[0]) * writer;
            let terminal = drive(&mut core, &[ONE, ZERO, ONE], claim);
            assert_eq!(terminal, r_cycle[0] * z);
            assert_eq!(core.final_values(), Ok([ONE, z]));
            let ports = core.port_final_values().unwrap();
            assert_eq!(ports[0].wa, protection.map(|_| ZERO));
            let (selectors, writes) = core.into_read_columns().unwrap();
            assert_eq!(selectors, [ZERO, ONE]);
            assert_eq!(writes.len(), 1);
            assert_eq!(writes[0].family, FAMILY);
            assert_eq!(writes[0].values, [(0, writer)]);
        }
    }

    let inputs = Inputs {
        native_inc: &[2, 0],
        initial: &[(1, 2)],
        ..Inputs::over(&events)
    };
    let port_store = memory(vec![0, 0], vec![true, false]);
    assert_eq!(
        inputs.core(&port_store).err(),
        Some(RamError::PortNativeStore { cycle: 0 })
    );
}
