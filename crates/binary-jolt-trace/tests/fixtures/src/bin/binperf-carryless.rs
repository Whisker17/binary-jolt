#![no_std]
#![no_main]

#[path = "../binperf.rs"]
mod binperf;
#[path = "../common.rs"]
mod common;

use binperf::{CARRYLESS, PRECOMPILE};

#[no_mangle]
extern "C" fn guest_main() -> ! {
    common::finish(binperf::run::<CARRYLESS, PRECOMPILE>(common::input()))
}
