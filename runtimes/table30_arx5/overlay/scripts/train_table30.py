"""ARX5 RTC training, with independently optional appearance and signed-change supervision."""

import argparse
import dataclasses
import functools
import json
import logging
import math
from pathlib import Path

from flax import nnx, traverse_util
import jax
import jax.numpy as jnp
import optax

from openpi_rtc.shared import array_typing as at
from openpi.training import sharding  # Same mesh context as the official RTC Gemma and SigLIP.
from openpi_rtc.training import checkpoints, config, optimizer, utils, weight_loaders
from openpi_rtc.training.table30_data import Table30


def init_state(cfg, mesh, resume):
    """Same pi05 initialization, optimizer, EMA and FSDP as openpi; teacher is not an optimizer leaf."""
    tx = optimizer.create_optimizer(cfg.optimizer, cfg.lr_schedule, weight_decay_mask=None)
    _, key = jax.random.split(jax.random.key(cfg.seed))

    def build(key, loaded=None):
        _, model_key = jax.random.split(key)
        model = cfg.model.create(model_key)
        graph, params = nnx.split(model)
        if loaded is not None:
            params.replace_by_pure_dict(loaded)
            model = nnx.merge(graph, params)
        frozen = nnx.state(model.PaliGemma.img) if model.foresight else None
        return utils.TrainState(
            step=jnp.int32(0),
            params=params,
            model_def=graph,
            tx=tx,
            opt_state=tx.init(params.filter(cfg.trainable_filter)),
            ema_decay=cfg.ema_decay,
            ema_params=params if cfg.ema_decay is not None else None,
            frozen_vision=frozen,
        )

    spec = jax.eval_shape(build, key)
    layout = sharding.fsdp_sharding(spec, mesh)
    if resume:
        return spec, layout
    reference = spec.params.to_pure_dict()
    weights = cfg.weight_loader.load(reference)
    at.check_pytree_equality(expected=reference, got=weights, check_shapes=True, check_dtypes=True)
    subset = traverse_util.unflatten_dict(
        {k: v for k, v in traverse_util.flatten_dict(weights).items() if not isinstance(v, jax.ShapeDtypeStruct)}
    )
    return jax.jit(build, out_shardings=layout)(key, subset), layout


def update(cfg, state, batch):
    obs, actions, frames = batch
    key = jax.random.fold_in(jax.random.split(jax.random.key(cfg.seed))[0], state.step)
    student = nnx.merge(state.model_def, state.params)
    student.train()
    teacher = None
    if state.frozen_vision is not None:
        teacher = nnx.merge(nnx.graphdef(student.PaliGemma.img), state.frozen_vision)

    def loss(model):
        return model.training_loss(key, obs, actions, frames, teacher, state.step)

    diff = nnx.DiffState(0, cfg.trainable_filter)
    (value, metrics), grads = nnx.value_and_grad(loss, argnums=diff, has_aux=True)(student)
    params = state.params.filter(cfg.trainable_filter)
    updates, opt = state.tx.update(grads, state.opt_state, params)
    nnx.update(student, optax.apply_updates(params, updates))
    new = nnx.state(student)
    ema = None
    if state.ema_decay is not None:
        ema = jax.tree.map(lambda e, x: e * state.ema_decay + x * (1 - state.ema_decay), state.ema_params, new)
    info = dict(metrics, loss=value, grad_norm=optax.global_norm(grads))
    for name, branch in student.foresight.items():
        info[name + "_query_grad"] = jnp.linalg.norm(grads["foresight"][name]["queries"].value)
    return state.replace(step=state.step + 1, params=new, opt_state=opt, ema_params=ema), info


def run(cfg, cache):
    if jax.process_count() != 1 or cfg.batch_size % jax.device_count() != 0:
        raise ValueError("Use a single host and a batch divisible by its device count")
    ds = Table30(cfg, cache)
    mesh = sharding.make_mesh(cfg.fsdp_devices)
    data_layout = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replica = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    manager, resume = checkpoints.initialize_checkpoint_dir(
        cfg.checkpoint_dir, keep_period=cfg.keep_period, overwrite=False, resume=cfg.resume
    )
    try:
        identity = dict(
            config=cfg.name,
            batch=cfg.batch_size,
            seed=cfg.seed,
            data=str(Path(cache).resolve()),
            size=len(ds),
            schedule=dataclasses.asdict(cfg.lr_schedule),
        )
        meta = cfg.checkpoint_dir / "run.json"
        if cfg.resume:
            if not resume or json.loads(meta.read_bytes()) != identity:
                raise ValueError("No matching checkpoint. Refusing to restart at step zero.")
        else:
            meta.write_text(json.dumps(identity, indent=2), encoding="utf-8")
        state, layout = init_state(cfg, mesh, resume)
        if resume:
            state = checkpoints.restore_state(manager, state, ds)
        start = int(state.step)
        if resume and start != manager.latest_step():
            raise ValueError("Checkpoint step/cursor mismatch")
        print("START", identity, "step", start, "next_slot", start * cfg.batch_size, flush=True)
        step_fn = jax.jit(
            functools.partial(update, cfg),
            in_shardings=(layout, data_layout),
            out_shardings=(layout, replica),
            donate_argnums=(0,),
        )
        batches = ds.batches(start, cfg.num_train_steps, cfg.num_workers)
        for step, batch in enumerate(batches, start + 1):
            batch = jax.tree.map(lambda a: jax.device_put(a, data_layout), batch)
            with sharding.set_mesh(mesh):
                state, info = step_fn(state, batch)
            save = step % cfg.save_interval == 0 or step == cfg.num_train_steps
            if step == start + 1 or step % cfg.log_interval == 0 or save:
                values = {k: float(v) for k, v in jax.device_get(info).items()}
                if not all(map(math.isfinite, values.values())):
                    raise FloatingPointError((step, values))
                print(json.dumps(dict(step=step, next_slot=step * cfg.batch_size, **values)), flush=True)
            if save:
                checkpoints.save_state(manager, state, ds, step)
        manager.wait_until_finished()
        if int(state.step) != cfg.num_train_steps or manager.latest_step() != cfg.num_train_steps:
            raise RuntimeError("Missing final state")
    finally:
        manager.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--appearance", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--change", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--base-params", required=True, help="Initial JAX pi05_base/params directory")
    parser.add_argument("--output", required=True)
    parser.add_argument("--exp-name", required=True)
    parser.add_argument("--resume", action="store_true")
    for name in ("batch-size", "num-train-steps", "num-workers", "save-interval", "log-interval", "fsdp-devices"):
        parser.add_argument("--" + name, type=int)
    args = parser.parse_args()
    cfg = config.table30_arx5(appearance=args.appearance, change=args.change)
    overrides = {
        k: v
        for k, v in vars(args).items()
        if k in ("batch_size", "num_train_steps", "num_workers", "save_interval", "log_interval", "fsdp_devices")
        and v is not None
    }
    cfg = dataclasses.replace(
        cfg,
        checkpoint_base_dir=args.output,
        exp_name=args.exp_name,
        resume=args.resume,
        weight_loader=weight_loaders.CheckpointWeightLoader(args.base_params),
        **overrides,
    )
    logging.basicConfig(level=logging.INFO)
    run(cfg, args.cache)


if __name__ == "__main__":
    main()
