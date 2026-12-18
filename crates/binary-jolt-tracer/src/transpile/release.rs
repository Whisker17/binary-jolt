use std::env::consts::{ARCH, OS};

use blake3::{Hash, Hasher, OUT_LEN};

use super::{
    compile::compiler_command, Optimization, TranspileError, TranspiledProgram, NATIVE_CC,
};

// Hasher::update mutates the hasher and returns it for chaining.
#[expect(unused_results)]
pub(super) fn release_key(
    domain: &[u8],
    image: Hash,
    plan: Hash,
    compiler: &[u8],
    optimization: Optimization,
) -> Hash {
    let mut key = Hasher::new();
    key.update(domain);
    key.update(image.as_bytes());
    key.update(plan.as_bytes());
    key.update(compiler);
    for field in [ARCH, OS, NATIVE_CC]
        .into_iter()
        .chain(optimization.flags())
    {
        key.update(field.as_bytes());
        key.update(b"\0");
    }
    key.finalize()
}

pub(super) fn package(
    native: &TranspiledProgram,
    key: &[u8; OUT_LEN],
    compiler: Hash,
) -> Result<Vec<u8>, TranspileError> {
    let binary = native.execution_binary()?;
    let mut bytes = Vec::with_capacity(2 * OUT_LEN + binary.len());
    bytes.extend_from_slice(key);
    bytes.extend_from_slice(compiler.as_bytes());
    bytes.extend_from_slice(&binary);
    Ok(bytes)
}

pub(super) fn open_binary(
    bytes: &[u8],
    expected_key: impl FnOnce(&[u8]) -> Hash,
) -> Result<&[u8], TranspileError> {
    let (stored_key, body) = bytes
        .split_at_checked(OUT_LEN)
        .ok_or(TranspileError::Identity)?;
    let (compiler, binary) = body
        .split_at_checked(OUT_LEN)
        .ok_or(TranspileError::Identity)?;
    if stored_key != expected_key(compiler).as_bytes() || binary.is_empty() {
        return Err(TranspileError::Identity);
    }
    Ok(binary)
}

// Command::args and Hasher::update mutate their receivers and return them for chaining.
#[expect(unused_results)]
pub(super) fn compiler_identity(optimization: Optimization) -> Result<Hash, TranspileError> {
    let mut identity = Hasher::new();
    let target_macros = ["-dM", "-E", "-x", "c", "/dev/null"];
    for args in [&["--version"][..], &["-dumpmachine"], &target_macros] {
        let mut command = compiler_command(NATIVE_CC);
        if args == target_macros {
            command.args(optimization.flags());
        }
        let output = command.args(args).output()?;
        if !output.status.success() {
            return Err(TranspileError::Compile(
                String::from_utf8_lossy(&output.stderr).into_owned(),
            ));
        }
        // The macros include features selected by -mcpu=native or -march=native.
        identity.update(blake3::hash(&output.stdout).as_bytes());
    }
    Ok(identity.finalize())
}
