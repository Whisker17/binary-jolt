//! Fixture extents for the native CUDA suites.
//!
//! `scripts/binary-jolt-cuda-native.sh` sets `NATIVE_SANITIZER` to the Compute Sanitizer
//! tool in every sanitized test process and unsets it for the plain suite. A fixture whose
//! cost grows with its extent runs the full extent in the plain suite and a compact one
//! under each tool. Racecheck replays every shared-memory access of a launch, so its cost
//! follows the fixture extent and saturates the device. The compact extent keeps the
//! launches, multi-block reductions and partial tails that the sanitizer checks.

/// Whether the native runner runs this process under a Compute Sanitizer tool.
#[must_use]
fn sanitized() -> bool {
    std::env::var_os("NATIVE_SANITIZER").is_some()
}

/// `plain` in the plain CUDA suite and `sanitized` under Compute Sanitizer.
#[must_use]
pub(crate) fn extent<T>(plain: T, sanitized: T) -> T {
    if self::sanitized() {
        sanitized
    } else {
        plain
    }
}
