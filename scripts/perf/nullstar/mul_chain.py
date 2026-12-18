#!/usr/bin/env python3
"""Write Nullstar's full-product chain with 2^LOG_STEPS - 8 steps as a guest directory.

    python3 scripts/perf/nullstar/mul_chain.py NULLSTAR LOG_STEPS OUT

NULLSTAR is a checkout of LayerZero-Labs/nullstar. The chain is the program of its
`tools/fixture-guests/asm/gen_mul_chain.py`, which fixes 2^23 - 8 steps; only the step count
changes. OUT receives `program.elf`, `program.json` with the generator's memory configuration, and
an empty `fixture/`, the layout that `module_bench GUEST - --program` and eval_pairs.py read.
"""

import json
import sys
from pathlib import Path


def generators(nullstar):
    sys.path.insert(0, str(Path(nullstar) / "tools/fixture-guests/asm"))
    import gen_mul_chain
    import gen_review_elfs

    return gen_mul_chain, gen_review_elfs


def memory_config(nullstar):
    return generators(nullstar)[1].MC


def write(nullstar, log_steps, out):
    chain, _ = generators(nullstar)
    chain.STEPS = (1 << log_steps) - 8
    chain.ITERATIONS = (chain.STEPS - 40) // chain.LOOP_STEPS
    if chain.ITERATIONS < 1:
        raise ValueError(f"2^{log_steps} - 8 steps hold no loop iteration")
    out = Path(out)
    fixture = out / "fixture"
    fixture.mkdir(parents=True, exist_ok=True)
    (out / "program.elf").write_bytes(chain.generate())
    (out / "program.json").write_text(json.dumps({"mem_conf": memory_config(nullstar)}) + "\n")
    for name in ("input.bin", "trusted_advice.bin", "untrusted_advice.bin"):
        (fixture / name).write_bytes(b"")
    return chain.STEPS, chain.ITERATIONS


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    nullstar, log_steps, out = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
    steps, iterations = write(nullstar, log_steps, out)
    print(f"{out}: {steps} steps, {iterations} iterations")


if __name__ == "__main__":
    main()
