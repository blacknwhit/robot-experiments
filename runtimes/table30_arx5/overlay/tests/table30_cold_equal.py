"""Run on the CPU host after two matching check_table30 runs, with adequate host RAM."""

import argparse
import gc
import json
from pathlib import Path

import jax
import numpy as np
import orbax.checkpoint as ocp


def read(folder):
    with ocp.PyTreeCheckpointer() as reader:
        return reader.restore(folder.resolve())


def compare(a, b):
    assert jax.tree.structure(a) == jax.tree.structure(b)
    count, size = 0, 0
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        x, y = np.asarray(x), np.asarray(y)
        assert x.dtype == y.dtype and x.shape == y.shape
        assert np.array_equal(
            x.view(np.uint8).reshape(-1) if x.ndim else x, y.view(np.uint8).reshape(-1) if y.ndim else y
        )
        size += x.nbytes
        count += 1
    assert count > 0
    return dict(equal=count, bytes=size)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("direct", type=Path)
    parser.add_argument("resumed", type=Path)
    parser.add_argument("before", type=Path)
    args = parser.parse_args()
    if jax.default_backend() != "cpu":
        raise ValueError("Use JAX_PLATFORMS=cpu to compare two full training states")
    assert not args.direct.samefile(args.resumed)
    report = {}
    for field in ("params", "train_state"):
        x = read(args.direct / field)
        y = read(args.resumed / field)
        report[field] = compare(x, y)
        print(field, report[field], flush=True)
        del y
        gc.collect()
        if field == "train_state":
            assert int(x["step"]) == int(args.direct.name)
            frozen = x["frozen_vision"]
            del x
            gc.collect()
            before = read(args.before / field)
            assert int(before["step"]) < int(args.direct.name)
            report["teacher"] = compare(frozen, before["frozen_vision"])
        else:
            del x
        gc.collect()
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
