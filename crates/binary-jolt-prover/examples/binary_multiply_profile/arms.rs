use binary_jolt_arith::{Addon, Configuration};

/// Workload, arm, guest stem and proof configuration, in benchmark order.
pub fn all() -> impl Iterator<Item = (&'static str, &'static str, String, Configuration)> {
    let base = Configuration::RV64I;
    let m = base.with(Addon::M);
    let gf = base.with(Addon::Xgf128);
    [
        ("carryless", base.with(Addon::Zbc), base),
        ("horner", gf, base),
        ("inner", gf, base),
        ("mixed", m.with(Addon::Zbc).with(Addon::Xgf128), m),
    ]
    .into_iter()
    .flat_map(move |(workload, native, control)| {
        let guest = format!("binperf-{workload}");
        let mut arms = vec![
            (workload, "native", guest.clone(), native),
            (workload, "software", format!("{guest}-software"), base),
            (workload, "control", format!("{guest}-control"), control),
            (
                workload,
                "enabled-control",
                format!("{guest}-control"),
                native,
            ),
        ];
        if workload == "mixed" {
            arms.push((
                workload,
                "cycle-control",
                "binperf-horner-control".into(),
                base,
            ));
        }
        arms
    })
}
