#![no_std]
#![no_main]

#[path = "../binperf.rs"]
mod binperf;
#[path = "../common.rs"]
mod common;

use binperf::{MIXED, PRECOMPILE};

#[no_mangle]
extern "C" fn guest_main() -> ! {
    common::finish(binperf::run::<MIXED, PRECOMPILE>(common::input()))
}
