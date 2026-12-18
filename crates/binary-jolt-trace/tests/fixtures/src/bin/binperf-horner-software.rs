#![no_std]
#![no_main]

#[path = "../binperf.rs"]
mod binperf;
#[path = "../common.rs"]
mod common;

use binperf::{HORNER, SOFTWARE};

#[no_mangle]
extern "C" fn guest_main() -> ! {
    common::finish(binperf::run::<HORNER, SOFTWARE>(common::input()))
}
