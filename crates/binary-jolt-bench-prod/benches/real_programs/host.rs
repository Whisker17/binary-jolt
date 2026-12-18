use std::{env::consts::OS, fs, process::Command};

use serde::Serialize;

use super::BenchResult;

pub(super) struct Host {
    pub name: String,
    pub cpu: String,
}

#[derive(Clone, Serialize)]
pub(super) struct Load {
    utc: String,
    #[serde(rename = "load_average")]
    averages: [f64; 3],
    uptime: String,
    top_cpu: Vec<String>,
}

impl Host {
    pub(super) fn read() -> BenchResult<Self> {
        let cpu = if OS == "macos" {
            read("sysctl", &["-n", "machdep.cpu.brand_string"])?
        } else {
            let cpuinfo = fs::read_to_string("/proc/cpuinfo")?;
            cpuinfo
                .lines()
                .filter_map(|line| line.split_once(':'))
                .find_map(|(key, value)| {
                    (key.trim() == "model name").then(|| value.trim().to_owned())
                })
                .map_or_else(|| read("lscpu", &[]), Ok)?
        };
        Ok(Self {
            name: read("hostname", &[])?,
            cpu,
        })
    }

    pub(super) fn load() -> BenchResult<Load> {
        let utc = read("date", &["-u", "+%Y-%m-%dT%H:%M:%SZ"])?;
        let uptime = read("uptime", &[])?;
        let (_, averages) = uptime
            .rsplit_once(':')
            .ok_or("uptime returned no load averages")?;
        let load_average = averages
            .split(|ch: char| ch.is_whitespace() || ch == ',')
            .filter(|field| !field.is_empty())
            .map(str::parse)
            .collect::<Result<Vec<f64>, _>>()?
            .try_into()
            .map_err(|_| "uptime did not return three load averages")?;
        let output = read("ps", &["-A", "-o", "pid,pcpu,pmem,comm"])?;
        let mut processes: Vec<_> = output
            .lines()
            .filter_map(|line| {
                Some((
                    line.split_whitespace().nth(1)?.parse::<f64>().ok()?,
                    line.trim(),
                ))
            })
            .collect();
        processes.sort_by(|(left, _), (right, _)| right.total_cmp(left));
        let top_cpu = processes
            .into_iter()
            .take(5)
            .map(|(_, line)| line.to_owned())
            .collect();
        Ok(Load {
            utc,
            averages: load_average,
            uptime,
            top_cpu,
        })
    }
}

pub(super) fn read(exe: &str, args: &[&str]) -> BenchResult<String> {
    let output = Command::new(exe).args(args).env("LC_ALL", "C").output()?;
    if !output.status.success() {
        return Err(format!(
            "{exe} failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        )
        .into());
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_owned())
}
