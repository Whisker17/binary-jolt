//! One test binary for the binary-jolt-prover integration suites that need no
//! binary of their own. Each module was a separate test crate, and building
//! the suites as one crate takes several times less compile time.
//!
//! A suite keeps its own binary when CI or a script selects it by binary name,
//! when it declares a `#[global_allocator]`.
//! Test-utils and trace-timing gates on the modules below are the old targets'
//! `required-features`.
#![expect(
    clippy::duplicate_mod,
    reason = "each suite keeps the private fixture modules it had as its own crate"
)]

// The keccak continuation workload, shared with an example, names the
// instruction fixtures as `crate::asm`.
#[cfg(feature = "test-utils")]
use continuations::asm;

#[cfg(feature = "test-utils")]
use keccak_rv_verifier_guest::continuation as guest_continuation;

#[cfg(feature = "test-utils")]
mod advice;
#[cfg(feature = "test-utils")]
#[path = "../support/advised_trace.rs"]
mod advised_trace;
mod bench_profile;
#[cfg(feature = "test-utils")]
mod bigint_slice;
mod bitz;
#[cfg(feature = "test-utils")]
#[expect(
    dead_code,
    reason = "the tests reuse benchmark option parsing and streaming"
)]
#[path = "../../benches/support/continuation/cpu.rs"]
mod continuation_cpu;
mod continuation_options;
#[cfg(all(feature = "test-utils", feature = "trace-timing"))]
#[expect(
    dead_code,
    reason = "the test runs the producer without the benchmark CLI"
)]
#[path = "../../benches/support/continuation/stream.rs"]
mod continuation_stream;
#[cfg(feature = "test-utils")]
mod continuations;
#[cfg(feature = "test-utils")]
mod e2e;
#[cfg(all(feature = "test-utils", feature = "trace-timing"))]
#[path = "../../benches/support/ethblock/config.rs"]
mod ethblock_config;
#[cfg(feature = "test-utils")]
#[path = "../support/forged.rs"]
pub(crate) mod forged;
#[cfg(feature = "test-utils")]
mod grind_audit;
#[cfg(all(feature = "test-utils", feature = "continuation-heap"))]
#[expect(
    dead_code,
    reason = "the benchmark installs the tracking allocator and writes its report"
)]
#[path = "../../benches/support/continuation/heap.rs"]
mod heap;
#[cfg(feature = "test-utils")]
mod integer_proof;
mod keccak;
#[cfg(feature = "test-utils")]
mod mixed_port_geometry;
#[cfg(feature = "test-utils")]
mod p1_count_header;
#[cfg(feature = "test-utils")]
mod pending_registration;
mod planner;
#[cfg(feature = "test-utils")]
mod production_shared_rows;
#[cfg(feature = "test-utils")]
mod protection;
#[cfg(feature = "test-utils")]
mod real_programs;
#[cfg(feature = "test-utils")]
mod regen;
#[cfg(feature = "test-utils")]
#[path = "../support/segment_columns.rs"]
mod segment_columns;
#[cfg(feature = "test-utils")]
#[path = "../support/segment_replay.rs"]
mod segment_replay;
#[cfg(all(feature = "test-utils", feature = "trace-timing"))]
mod source_profile;
#[cfg(feature = "test-utils")]
mod spartan_lane;
mod stage_timing;
#[cfg(feature = "test-utils")]
mod standard_programs;
mod trace_sidecar;
#[cfg(feature = "test-utils")]
mod wire;
