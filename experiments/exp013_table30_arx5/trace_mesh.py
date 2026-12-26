"""Lower the real training step for a global batch of 64. Does not allocate model weights."""

import dataclasses
import json
from pathlib import Path
import sys

import jax
from openpi.training import sharding
from openpi_rtc.training import config
from openpi_rtc.training.table30_data import Table30
from scripts import train_table30 as train


def main(cache):
    count = jax.device_count()
    mesh = sharding.make_mesh(count)
    data = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replica = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    for appearance, change in [(False, False), (True, False), (False, True), (True, True)]:
        cfg = dataclasses.replace(
            config.table30_arx5(appearance=appearance, change=change), fsdp_devices=count, batch_size=64
        )
        one = Table30(dataclasses.replace(cfg, batch_size=1), cache)
        batch = jax.tree.map(lambda a: jax.ShapeDtypeStruct((64, *a.shape[1:]), a.dtype), next(one.batches(0, 1, 0)))
        state, layout = train.init_state(cfg, mesh, True)
        # JAX lower() constructs ArgInfo objects for its public input signature.
        # Keep that boundary flat so the upstream TrainState validator receives actual tracers.
        leaves, tree = jax.tree.flatten((state, batch))

        def flat_update(*inputs):
            s, b = tree.unflatten(inputs)
            return train.update(cfg, s, b)

        splits = tuple(jax.tree.leaves(layout)) + (data,) * len(jax.tree.leaves(batch))
        step = jax.jit(
            flat_update,
            in_shardings=splits,
            out_shardings=(layout, replica),
            donate_argnums=tuple(range(len(jax.tree.leaves(state)))),
        )
        with sharding.set_mesh(mesh):
            lowered = step.lower(*leaves)
        print(
            json.dumps(
                dict(
                    config=cfg.name,
                    backend=jax.default_backend(),
                    devices=count,
                    actions=batch[1].shape,
                    lowered=lowered is not None,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
