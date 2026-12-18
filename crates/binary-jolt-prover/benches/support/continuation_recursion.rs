//! Export recursion requests from a verified advised run.

use keccak_rv_verifier_guest::continuation::export as continuation_export;

use super::{BenchResult, Output};
use binary_jolt_verifier::{advice::CheckedAdvisedExecution, statement::Statement};
pub(super) use continuation_export::m_records;
use continuation_export::Run;
use std::{fs, path::Path};

/// Writes every chunk's request under `path/recursion` from the receipts the stream retained
/// when it verified each chunk.
pub(super) fn export(
    path: &Path,
    output: &Output<'_>,
    genesis: &Statement,
    advice: &CheckedAdvisedExecution,
) -> BenchResult<()> {
    let key = output
        .preprocessing
        .verifier()
        .key()
        .ok_or("missing committed key")?
        .to_bytes();
    Run {
        configuration: output.options.configuration,
        key: &key,
        genesis,
        advice,
        preprocessing: output.preprocessing.verifier(),
        chunks: &output.chunks,
        receipts: &output.receipts,
    }
    .export(&path.join("recursion"), |index| {
        if fs::read(path.join(format!("chunk-{index}.bin")))? != output.chunks[index].proof {
            return Err("persisted chunk differs from the verified proof".into());
        }
        Ok((index > 0)
            .then(|| fs::read(path.join(format!("certificate-{index}.bin"))))
            .transpose()?)
    })
}
