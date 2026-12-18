use binary_jolt_kernels::router::shape::RouterError;
use binary_jolt_kernels::BinaryJoltKernelError;
use jolt_field::F128;
use jolt_kernels::{KernelError, SumcheckKernelError};
use jolt_sumcheck::SumcheckError;
use std::error::Error;

fn leaf(error: &dyn Error) -> Option<&RouterError> {
    error
        .source()?
        .downcast_ref::<BinaryJoltKernelError>()?
        .source()?
        .downcast_ref::<RouterError>()
}

// keep: (a) callers downcast the typed cause through the trait errors
#[test]
fn kernel_failures_keep_their_typed_cause_across_trait_errors() {
    let kernel = KernelError::<F128>::from(BinaryJoltKernelError::from(RouterError::Unfinished));
    let sumcheck =
        SumcheckError::<F128>::from(BinaryJoltKernelError::from(RouterError::Unfinished));
    let extraction =
        SumcheckKernelError::<F128>::from(BinaryJoltKernelError::from(RouterError::Unfinished));
    assert!(matches!(leaf(&kernel), Some(RouterError::Unfinished)));
    assert!(matches!(leaf(&sumcheck), Some(RouterError::Unfinished)));
    assert!(matches!(leaf(&extraction), Some(RouterError::Unfinished)));
}

const fn owned_and_thread_safe<E: Error + Send + Sync + 'static>() {}
const _: () = {
    owned_and_thread_safe::<BinaryJoltKernelError>();
    owned_and_thread_safe::<KernelError<F128>>();
    owned_and_thread_safe::<SumcheckError<F128>>();
    owned_and_thread_safe::<SumcheckKernelError<F128>>();
};
