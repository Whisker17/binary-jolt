use super::{CudaBackend, FoldedWhirError, GpuError, Shape};
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::prover::ProvingBackend;
use binary_jolt_verifier::bitz::auxiliary::AuxSource;
use binary_jolt_verifier::bitz::plan::{AuxRoot, BitzVersion, Levels};
use binary_jolt_verifier::transcript::recorded_fixture;
use std::error::Error;
use std::sync::Arc;

// keep: (a) featureless builds name the backend and report no CUDA device
#[test]
fn stub_backend_reports_no_device() {
    let shape = Shape::new(26, 1, Vec::new());
    assert!(matches!(
        CudaBackend::new(0, &shape),
        Err(GpuError::NoDevice(_))
    ));
}

// keep: (b) a missing auxiliary WHIR reservation is rejected before the transcript changes
#[test]
fn bitz_auxiliary_whir_requires_device_reservation() -> Result<(), Box<dyn Error>> {
    let levels = Levels::checked(11, &[8, 8], &BitzVersion::DEFAULT)?;
    let root = AuxRoot::at_rate(&levels, 5)?.ok_or("the fixture requires an auxiliary root")?;
    let source = AuxSource::new(&levels, Some(&root))?.ok_or("the fixture has auxiliary rows")?;
    let rows = Arc::from(vec![[1, 0, 0, 0]; 1 << source.geometry().log_rows]);
    let shape = Shape::new(12, 1, Vec::new());
    let backend = CudaBackend::emulated(&shape)?;
    let session = backend.session(&shape)?;
    let label = b"missing-aux-whir-reservation";
    let mut transcript = recorded_fixture(label);
    let result = session.commit_bitz_auxiliary(&source, rows, &mut transcript);
    assert!(matches!(result, Err(BinaryJoltProverError::Device(error))
        if error.downcast_ref() == Some(&FoldedWhirError::MissingAuxiliary)));
    assert_eq!(transcript.events(), recorded_fixture(label).events());
    Ok(())
}
