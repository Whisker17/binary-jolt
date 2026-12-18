use object::{File as ObjectFile, Object, ObjectSymbol};
use std::ops::Range;

pub(super) const MEMORY: [&str; 3] = ["memcpy", "memmove", "memset"];
const ALLOCATOR: [&str; 4] = [
    "__rust_alloc",
    "__rust_alloc_zeroed",
    "__rust_dealloc",
    "__rust_realloc",
];
const ROUTINES: usize = MEMORY.len() + 1 + ALLOCATOR.len();

#[derive(Clone, Copy)]
pub(super) struct Routine(usize);

impl Routine {
    pub(super) fn names() -> impl Iterator<Item = &'static str> {
        MEMORY.into_iter().chain(["memcmp"]).chain(ALLOCATOR)
    }
}

pub(super) struct RuntimeRoutines([Range<u64>; ROUTINES]);

impl RuntimeRoutines {
    pub(super) fn new(object: &ObjectFile<'_>) -> Self {
        let mut ranges = Self(Default::default());
        for symbol in object.symbols() {
            let Ok(name) = symbol.name() else { continue };
            if let Some(index) = Routine::names().position(|routine| {
                name == routine
                    || (ALLOCATOR.contains(&routine)
                        && name.starts_with("_RN")
                        && name.contains("___rustc")
                        && name.ends_with(routine))
            }) {
                ranges.0[index] = symbol.address()..symbol.address() + symbol.size();
            }
        }
        ranges
    }

    pub(super) fn at(&self, pc: u64) -> Option<Routine> {
        self.0
            .iter()
            .position(|range| range.contains(&pc))
            .map(Routine)
    }
}

#[derive(Default)]
pub(super) struct RuntimeRows([u64; ROUTINES]);

impl RuntimeRows {
    pub(super) fn observe(&mut self, routine: Routine) {
        self.0[routine.0] += 1;
    }

    pub(super) fn rows(&self) -> impl Iterator<Item = (&'static str, u64)> {
        Routine::names().zip(self.0).filter(|&(_, rows)| rows > 0)
    }
}
