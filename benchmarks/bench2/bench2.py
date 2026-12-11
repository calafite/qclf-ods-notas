#!/usr/bin/env python3
"""Driver for sqqnn_mc2: runs Parts A, B, C in parallel worker processes (1 BLAS thread each), writes raw_results.json,
then report.py builds results.md.   Usage: /usr/bin/python3 bench2.py   (modules: common, part_a, part_b, part_c, report)"""
import sys, os, json, time
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from concurrent.futures import ProcessPoolExecutor
import common  # sets BLAS env + sys.path
from common import OUT


def task(spec):
    part, arg = spec
    t = time.time()
    if part == "selftest":
        r = common.selftest()
    elif part == "A":
        import part_a
        r = part_a.run_dataset(arg)
    elif part == "B":
        import part_b
        r = part_b.run_dataset(arg)
    else:
        import part_c
        r = part_c.run_all()
    return spec, r, time.time() - t


if __name__ == "__main__":
    t0 = time.time()
    specs = [("B", "syn17"), ("B", "syn17_hard"), ("A", "digits"), ("C", None), ("B", "yeast"),
             ("A", "iris"), ("A", "wine"), ("A", "blobs3_collinear"), ("selftest", None)]
    raw = {"A": {}, "B": {}, "C": None, "selftest": None, "runtime_s": {}}
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(task, s) for s in specs]
        for fu in futs:
            spec, r, dt = fu.result()
            print(f"[driver] {spec} finished in {dt:.0f}s (wall {time.time()-t0:.0f}s)", flush=True)
            part, arg = spec
            if part in ("A", "B"):
                raw[part][arg] = r
            else:
                raw[part] = r
            raw["runtime_s"][f"{part}:{arg}"] = dt
            json.dump(raw, open(f"{OUT}/raw_results.json", "w"), default=float)
    print(f"[driver] all done in {time.time()-t0:.0f}s", flush=True)
    import report
    report.main()
