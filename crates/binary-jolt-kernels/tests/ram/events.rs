use binary_jolt_kernels::memory::ports::{
    RamPortAccess, RamPortError, RamPortEvents, RamPortId, RamPortWord,
};

/// Coordinates `[family, record, port, lane]`.
const fn id([family, record, port, lane]: [usize; 4]) -> RamPortId {
    RamPortId {
        family,
        record,
        port,
        lane,
    }
}

fn read(coordinates: [usize; 4], address: usize) -> RamPortWord {
    RamPortWord {
        id: id(coordinates),
        address,
        access: RamPortAccess::Read { old: None },
    }
}

fn zero_write(coordinates: [usize; 4], address: usize) -> RamPortWord {
    RamPortWord {
        access: RamPortAccess::Write {
            old: None,
            delta: 0,
        },
        ..read(coordinates, address)
    }
}

const CYCLES: usize = 4;
const WORDS: usize = 32;
const FIRST: [usize; 4] = [0, 0, 0, 0];
const LANE: [usize; 4] = [0, 0, 0, 1];
const PORT: [usize; 4] = [0, 0, 1, 0];
const RECORD: [usize; 4] = [0, 1, 0, 0];
const FAMILY: [usize; 4] = [1, 0, 0, 0];

// keep: (a) the constructor keeps every in-domain occurrence of a cycle in order
#[test]
fn admitted_occurrences_are_listed_by_cycle() {
    let first = read(FIRST, 15);
    for (name, rows) in [
        (
            "lane crosses the address digit",
            vec![(0, first), (0, read(LANE, 16))],
        ),
        (
            "separate read aliases zero writer",
            vec![(0, zero_write(FIRST, 15)), (0, read(PORT, 15))],
        ),
        (
            "independent records and families",
            vec![(0, first), (1, read(RECORD, 12)), (2, read(FAMILY, 29))],
        ),
        (
            "last valid pair of zero writers",
            vec![(0, zero_write(FIRST, 30)), (0, zero_write(LANE, 31))],
        ),
        (
            "same-address writers in separate cycles",
            vec![(0, zero_write(FIRST, 15)), (1, zero_write(RECORD, 15))],
        ),
    ] {
        let events = RamPortEvents::new(CYCLES, WORDS, rows.iter().copied()).unwrap();
        for cycle in 0..CYCLES {
            let expected: Vec<_> = rows.iter().filter(|row| row.0 == cycle).collect();
            let expected: Vec<_> = expected.into_iter().map(|row| row.1).collect();
            assert_eq!(events.at(cycle), expected, "{name}");
        }
    }
}

// keep: (e) the constructor refuses split records, inconsistent bases, duplicates and unordered or outside rows
#[test]
fn malformed_occurrences_are_refused() {
    let first = read(FIRST, 15);
    let split = |coordinates| RamPortError::RecordCycle {
        id: id(coordinates),
        expected: 0,
        found: 1,
    };
    let cycle = |cycle| RamPortError::Cycle {
        cycle,
        cycles: CYCLES,
    };
    let refuse = |rows: &[(usize, RamPortWord)], expected| {
        let events = RamPortEvents::new(CYCLES, WORDS, rows.iter().copied());
        assert_eq!(events.unwrap_err(), expected);
    };
    refuse(&[(0, first), (1, read(LANE, 16))], split(LANE));
    refuse(&[(0, first), (1, read(PORT, 15))], split(PORT));
    refuse(
        &[(0, first), (0, read(LANE, 17))],
        RamPortError::PortBase {
            id: id(LANE),
            expected: 15,
            found: 16,
        },
    );
    refuse(
        &[(0, read(LANE, 0))],
        RamPortError::LaneBase {
            id: id(LANE),
            address: 0,
        },
    );
    refuse(
        &[(0, zero_write(FIRST, 31)), (0, zero_write(LANE, 32))],
        RamPortError::Address {
            address: 32,
            words: WORDS,
        },
    );
    refuse(&[(0, first), (0, first)], RamPortError::Duplicate(first.id));
    refuse(
        &[(0, zero_write(FIRST, 15)), (0, zero_write(PORT, 15))],
        RamPortError::Writers {
            cycle: 0,
            address: 15,
        },
    );
    refuse(&[(2, first), (1, read(RECORD, 15))], cycle(1));
    refuse(&[(CYCLES, first)], cycle(CYCLES));
    if let Ok(rank) = usize::try_from(u64::from(u32::MAX) + 1) {
        for (cycles, words, row) in [
            (rank + 1, WORDS, (rank, first)),
            (CYCLES, rank + 1, (0, read(FIRST, rank))),
        ] {
            let events = RamPortEvents::new(cycles, words, [row]);
            assert_eq!(events.unwrap_err(), RamPortError::Capacity);
        }
    }
}
