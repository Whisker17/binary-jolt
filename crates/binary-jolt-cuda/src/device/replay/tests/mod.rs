#![expect(clippy::unwrap_used, reason = "the checked replay fixtures must fit")]

pub(in crate::device) mod crossings;
mod fragment;
mod guest;
mod keccak;
mod resident;

#[cfg(feature = "cuda")]
use crate::device::{Device, DeviceCopy, DeviceTable, ProofContext, Shape, TableId};
#[cfg(feature = "cuda")]
use jolt_field::F128;
#[cfg(feature = "cuda")]
use std::{cell::RefCell, ffi::c_void};

#[cfg(feature = "cuda")]
struct Arena(Shape);

#[cfg(feature = "cuda")]
impl Arena {
    fn new() -> Self {
        Self(Shape::new(12, 1, Vec::new()))
    }

    fn slot<T: DeviceCopy>(&mut self, len: usize) -> TableId<T> {
        self.0.table(len.max(1), 0..=1).unwrap()
    }

    fn begin(self) -> ProofContext {
        Device::new(0, &self.0).unwrap().begin().unwrap()
    }
}

#[cfg(feature = "cuda")]
struct Storage {
    ctx: ProofContext,
    leases: RefCell<Vec<DeviceTable<F128>>>,
}

#[cfg(feature = "cuda")]
impl Storage {
    fn new(words: &[usize], digits: usize) -> Self {
        let mut arena = Arena::new();
        for &n in words {
            arena.0.adoption::<u64>(n.max(1), 0..=1).unwrap();
        }
        for n in [digits, 1] {
            arena.0.adoption::<u32>(n, 0..=1).unwrap();
        }
        Self {
            ctx: arena.begin(),
            leases: RefCell::default(),
        }
    }

    fn upload<T: DeviceCopy>(&self, values: &[T]) -> DeviceTable<T> {
        let table = self.ctx.reserve_adoption(values.len()).unwrap();
        if !values.is_empty() {
            self.ctx.write_host(&table, values).unwrap();
        }
        self.leases.borrow_mut().push(table.ordered_fields());
        table
    }

    fn launch(&self, name: &'static str, run: impl FnOnce(*mut c_void) -> i32) {
        self.ctx
            .launch(name, self.leases.borrow().iter(), run)
            .unwrap();
    }
}

#[cfg(feature = "cuda")]
fn addr<T>(table: &DeviceTable<T>) -> u64 {
    if table.is_empty() {
        0
    } else {
        table.device() as u64
    }
}
