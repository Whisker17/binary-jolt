#[cfg(all(test, feature = "test-utils"))]
#[path = "advice_admission_tests.rs"]
#[expect(
    clippy::unwrap_used,
    reason = "bounded trace parameter admission fixtures"
)]
mod advice_admission_tests;
