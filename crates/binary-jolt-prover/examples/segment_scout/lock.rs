use std::{
    io::{BufRead, BufReader, Error, Result},
    path::Path,
    process::{Child, Command, Stdio},
};

pub(super) struct BenchLock(Child);

impl BenchLock {
    pub(super) fn acquire(path: &Path) -> Result<Self> {
        let mut lock = Self(
            Command::new(path)
                .args([
                    "--wait-quiet",
                    "--",
                    "/bin/sh",
                    "-c",
                    r"printf 'ready\n'
exec cat >/dev/null",
                ])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()?,
        );
        let stdout = lock
            .0
            .stdout
            .take()
            .ok_or_else(|| Error::other("missing benchmark lock readiness pipe"))?;
        let mut line = String::new();
        let _ = BufReader::new(stdout).read_line(&mut line)?;
        if line != "ready\n" {
            return Err(Error::other(format!(
                "benchmark lock failed with {}",
                lock.0.wait()?
            )));
        }
        Ok(lock)
    }
}

impl Drop for BenchLock {
    fn drop(&mut self) {
        // Child::wait closes stdin, letting the lock holder exit on EOF.
        let _ = self.0.wait();
    }
}
