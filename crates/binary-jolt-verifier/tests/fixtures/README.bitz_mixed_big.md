# BitZ joint M + Xbigint vector

Generate `bitz_mixed_big.json` from the repository root with the command
below. The reference's default P3–P8 parameters match
`BitzVersion::XBIGINT` for this workload. Pass `log_n_max=36` to match its
layout ceiling.

```bash
python3 -B - > crates/binary-jolt-verifier/tests/fixtures/bitz_mixed_big.json <<'PY'
import json
from pathlib import Path
from scripts.binary_jolt_bitz_planner_vectors import Capture, load_reference

p = load_reference(Path('scripts'))
counts = p.workload('mixed+big', 1 << 18)
capture = Capture(p)
result = p.proof(counts, 22, log_n_max=36)
(plan_args, _, _) = capture.take()['plan']
_, _, _, _, fq_multiplications, _, _ = plan_args
n, m, defect = (result[key] for key in ('n', 'm', 'D'))
levels, r_max, interval = (result[key] for key in ('levels', 'r_max', 'interval'))
high = 1 << (128 - r_max)
low = int(high * interval)
tables = []
offset = 0
for ln, r, terminal in levels:
    if not terminal:
        log_bits = ln - r + 7
        tables.append(dict(offset=offset, log_bits=log_bits))
        offset += 1 << log_bits
_, _, projection = p.choose_interval(defect, m, n, r_max, 1)
comparison, decoder = p.sparse_dims(counts)
placement, rounds, elements = result['late']
sites = {
    name: dict(coefficient=c, count=count, low_bits=p.exact_q_grind(c, low),
               high_minus_one_bits=p.exact_q_grind(c, high - 1))
    for name, (c, count) in zip(('joint', 'outer', 'lambda', 'inner'), p.fq_sites(m, n, 1))
}
out = dict(
    counts=counts, log_t=22, log_n=n, defect=defect,
    levels=[dict(n=ln, r=r, C=1 << (ln-r)) for ln, r, _ in levels], r_max=r_max,
    prime=dict(branch='sampled', eighths=int(interval * 8), low=str(low), high=str(high),
               projection_bits=projection),
    aux=dict(tables=tables, capacity_log=(offset - 1).bit_length(), live_bits=offset,
             rate_log=p.RATE_DENOMINATOR[result['rate']].bit_length() - 1),
    fq_sites=sites, late=dict(placement=placement, rounds=rounds, elements=elements,
                            comparison=comparison, decoder=decoder),
    exponent_h_values=p.batch_counts(*p.batch_geometry(levels))[0],
    fq_multiplications=fq_multiplications, work=result['work'],
)
print(json.dumps(out, indent=2))
PY
```
