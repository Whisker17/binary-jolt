#[path = "../build/archs.rs"]
mod archs;

use archs::DEFAULT_TARGETS;

type Selected = (Vec<&'static str>, Vec<&'static str>, &'static str);

fn selected(raw: Option<&str>) -> Result<Selected, String> {
    archs::select(raw).map(|sel| {
        (
            sel.targets(&DEFAULT_TARGETS).to_vec(),
            sel.probe_arches,
            sel.dry_run_arch,
        )
    })
}

// keep: (a) default and override selection contract for BINARY_JOLT_CUDA_ARCHS
#[test]
fn select_defaults_and_subsets() {
    let all = (
        vec![
            "-gencode=arch=compute_89,code=sm_89",
            "-gencode=arch=compute_100,code=[sm_100,compute_100]",
            "-gencode=arch=compute_120,code=[sm_120,compute_120]",
        ],
        vec!["sm_100", "sm_120"],
        "sm_100",
    );
    assert_eq!(selected(None), Ok(all.clone()));
    assert_eq!(selected(Some("")), Ok(all.clone()));
    assert_eq!(selected(Some("  \t ")), Ok(all));
    assert_eq!(
        selected(Some("sm_120")),
        Ok((
            vec!["-gencode=arch=compute_120,code=[sm_120,compute_120]"],
            vec!["sm_120"],
            "sm_120",
        ))
    );
    assert_eq!(
        selected(Some("sm_100, sm_120")),
        Ok((
            vec![
                "-gencode=arch=compute_100,code=[sm_100,compute_100]",
                "-gencode=arch=compute_120,code=[sm_120,compute_120]",
            ],
            vec!["sm_100", "sm_120"],
            "sm_100",
        ))
    );
    assert_eq!(
        selected(Some("sm_89")),
        Ok((vec!["-gencode=arch=compute_89,code=sm_89"], vec![], "sm_89"))
    );
}

// keep: (e) malformed, unknown, or duplicate BINARY_JOLT_CUDA_ARCHS values fail build configuration
#[test]
fn select_rejects_invalid_entries() {
    for bad in [
        "sm_90",
        "sm_120,",
        ",sm_120",
        "sm_100,,sm_120",
        "sm_120,sm_120",
    ] {
        assert!(
            archs::select(Some(bad)).is_err(),
            "expected error for `{bad}`"
        );
    }
}
