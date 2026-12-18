#![no_std]
#![no_main]

#[path = "../binperf.rs"]
mod binperf;
#[path = "../common.rs"]
mod common;

use binperf::{CONTROL, INNER};

#[no_mangle]
extern "C" fn guest_main() -> ! {
    common::finish(binperf::run::<INNER, CONTROL>(common::input()))
}
