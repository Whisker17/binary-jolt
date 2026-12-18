use std::{
    error::Error,
    fs,
    path::{Path, PathBuf},
};

use sha2::{Digest, Sha256};

use super::{
    reader::certify_projection,
    render::{canonical_mut, project},
};
use crate::catalogue::write_changed;

pub(super) fn projection_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("data/family-level-inputs.json")
}

/// Build the catalogue before proof replays are possible. The next process
/// checks the stored projection against the digest in its rebuilt verifier.
pub fn bootstrap(certificate: &Path) -> Result<(), Box<dyn Error>> {
    let output = projection_path();
    let mut projection = project(None)?;
    let bytes = canonical_mut(&mut projection)?;
    let generated = certify_projection(&projection, Sha256::digest(&bytes).into())?;
    fs::create_dir_all(output.parent().ok_or("missing projection directory")?)?;
    let _ = write_changed(&output, bytes)?;
    let _ = write_changed(certificate, generated)?;
    Ok(())
}
