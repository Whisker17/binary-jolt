use std::{fs, io::Result, path::Path};

pub(super) fn publish(staged: &Path, output: &Path) -> Result<()> {
    fs::create_dir_all(output)?;
    let bundle = output.join("bundle");
    fs::create_dir(&bundle)?;

    // Creating the bundle reserves the destination against concurrent producers. Rename the
    // complete pins file last so readers have a single commit point for the new bundle.
    let result = (|| {
        for member in fs::read_dir(staged.join("bundle"))? {
            let member = member?;
            fs::rename(member.path(), bundle.join(member.file_name()))?;
        }
        fs::rename(staged.join("pins.json"), output.join("pins.json"))
    })();
    if result.is_err() {
        fs::remove_dir_all(bundle)?;
    }
    result
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "the staging layout is a test fixture")]
mod tests {
    use std::fs;

    use tempfile::TempDir;

    use super::publish;

    // keep: (b) the tree and base-reuse publication step preserves the caller's run log.
    #[test]
    fn publishes_bundles_into_a_directory_with_run_log() {
        let root = TempDir::new().unwrap();
        for staging_name in ["fresh-tree/output", "tree-from-base"] {
            let staging = root.path().join(staging_name);
            let output = staging.with_file_name("finished");
            fs::create_dir_all(staging.join("bundle/nodes")).unwrap();
            fs::write(staging.join("bundle/nodes/0.bin"), "node proof").unwrap();
            fs::write(staging.join("pins.json"), "pins").unwrap();
            fs::create_dir(&output).unwrap();
            fs::write(output.join("run.log"), "running").unwrap();

            publish(&staging, &output).unwrap();

            assert_eq!(fs::read(output.join("run.log")).unwrap(), b"running");
            assert_eq!(fs::read(output.join("pins.json")).unwrap(), b"pins");
            assert_eq!(
                fs::read(output.join("bundle/nodes/0.bin")).unwrap(),
                b"node proof"
            );
        }
    }

    // keep: (b) a stale pins file can be replaced when the bundle path is free.
    #[test]
    fn publication_replaces_existing_pins() {
        let root = TempDir::new().unwrap();
        let staging = root.path().join("staging");
        let output = root.path().join("output");
        fs::create_dir_all(staging.join("bundle")).unwrap();
        fs::write(staging.join("bundle/index.json"), "index").unwrap();
        fs::write(staging.join("pins.json"), "new pins").unwrap();
        fs::create_dir(&output).unwrap();
        fs::write(output.join("pins.json"), "old pins").unwrap();

        publish(&staging, &output).unwrap();

        assert_eq!(fs::read(output.join("pins.json")).unwrap(), b"new pins");
        assert_eq!(
            fs::read(output.join("bundle/index.json")).unwrap(),
            b"index"
        );
    }

    // keep: (a) a failed pins rename removes the reserved bundle for a retry.
    #[test]
    fn failed_pins_rename_removes_incomplete_bundle() {
        let root = TempDir::new().unwrap();
        let staging = root.path().join("staging");
        let output = root.path().join("output");
        fs::create_dir_all(staging.join("bundle")).unwrap();
        fs::write(staging.join("bundle/index.json"), "index").unwrap();
        fs::write(staging.join("pins.json"), "new pins").unwrap();
        fs::create_dir_all(output.join("pins.json")).unwrap();

        assert!(publish(&staging, &output).is_err());
        assert!(output.join("pins.json").is_dir());
        assert!(!output.join("bundle").exists());
    }
}
