"""Foresight reduction over the complete optimizer-step accumulation window."""
from collections import deque
from contextlib import nullcontext

import numpy as np
import json
import time
from pathlib import Path
import torch
import torch.distributed as dist

from starVLA.training.train_starvla import VLATrainer, pi05_official_precision_enabled


class ForesightTrainer(VLATrainer):
    def _register_auxiliary_checkpoints(self):
        module = self.accelerator.unwrap_model(self.model)
        if module.policy_model.foresight.teacher_ema_decay is not None:
            teacher = module.get_future_teacher(self.accelerator.device)
            teacher.to(self.accelerator.device)
            # Scheduler=0, progress=1, teacher=2. Registration must precede load_state.
            self.accelerator.register_for_checkpointing(teacher)

    def _teacher_audit(self, phase="initialized"):
        module = self.accelerator.unwrap_model(self.model)
        if module.policy_model.foresight.teacher_ema_decay is None:
            return
        teacher = module.get_future_teacher(self.accelerator.device)
        assert teacher.updates == self.completed_steps, "Teacher and optimizer clocks differ"
        report = teacher.audit()
        if dist.is_initialized():
            reports = [None] * dist.get_world_size()
            dist.all_gather_object(reports, report)
            assert all(r == report for r in reports), "Teacher differs across data-parallel ranks"
        report.update(rank=self.accelerator.process_index, resumed=bool(self.resume_from_checkpoint),
                      cuda_peak_gb=torch.cuda.max_memory_allocated()/1e9,
                      cuda_reserved_peak_gb=torch.cuda.max_memory_reserved()/1e9)
        (Path(self.config.output_dir) / f"teacher_audit_{phase}_rank{self.accelerator.process_index}.json").write_text(
            json.dumps(report, indent=2))


    def prepare_training(self):
        ids = {id(p) for g in self.optimizer.param_groups for p in g["params"]}
        required = {name: p for name, p in self.model.named_parameters()
                    if any(key in name for key in ("future_queries", "future_decoder", "change_queries", "change_decoder"))}
        assert required and all(id(p) in ids for p in required.values())
        super().prepare_training()
        module = self.accelerator.unwrap_model(self.model)
        if self.resume_from_checkpoint:
            from starVLA.training.foresight_resume_audit import verify_loaded_partition
            verify_loaded_partition(self.model, self.resume_from_checkpoint, self.config.output_dir)
        self._control = module.policy_model.foresight.future_control
        teacher = None if self._control == "pixel" else module.get_future_teacher(self.accelerator.device)
        self._teacher_audit()
        if self.accelerator.is_main_process:
            runtime = {"gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                "torch": str(torch.__version__), "cuda": torch.version.cuda,
                "world_size": self.accelerator.num_processes,
                "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}
            (Path(self.config.output_dir) / "runtime_hardware.json").write_text(json.dumps(runtime, indent=2))
            self.accelerator.print("FORESIGHT_RUNTIME", runtime)
        self.accelerator.print("FORESIGHT_TEACHER", teacher.identity if teacher is not None else "none")
        self.accelerator.print("FORESIGHT_CONFIG", module.policy_model.foresight)
        bidir = module.policy_model.foresight.attention_mode == "bidirectional_xq"
        self._change_weight = module.change_loss_weight
        self._change_only = module.policy_model.change_only
        self._interval_start = None
        self._interval_updates = 0
        self._interval_data = 0.
        if (self._change_weight is None and not self._control) or self._change_only:
            self.accelerator.print("FORESIGHT_MASK", [[1, int(bidir), 0], [1, 1, 0], [1, 1, 1]])
        else:
            self.accelerator.print("FORESIGHT_MASK", [[1,0,0,0],[1,1,0,0],[1,0,1,0],[1,1,1,1]])

    def _get_next_batch(self):
        if not hasattr(self, "_pending_batches"):
            self._pending_batches = deque()
        if not self._pending_batches:
            start = time.perf_counter()
            if self._interval_start is None:
                self._interval_start = start
            g = self.accelerator.gradient_accumulation_steps
            parent_get = super()._get_next_batch
            self._pending_batches.extend(parent_get() for _ in range(g))
            if bool(self.config.trainer.get("acceptance_fault_masks", False)):
                if self.completed_steps == 1 or (self.completed_steps == 0 and self.accelerator.process_index == 0):
                    for batch in self._pending_batches:
                        for sample in batch:
                            sample["future_valid"] = np.zeros_like(sample["future_valid"])
            if not self._change_only:
                def units(sample):
                    ok = np.asarray(sample["future_valid"], dtype=bool)
                    if self._control in ("sparse", "dense"):
                        ok = ok.all(axis=0)
                    return int(ok.sum())
                count = sum(units(sample) for batch in self._pending_batches for sample in batch)
                self._future_global_count = torch.tensor(float(count), device=self.accelerator.device)
                if dist.is_initialized():
                    dist.all_reduce(self._future_global_count)
            if self._change_weight is not None:
                # The difference for one camera requires both timestamps. Count
                # globally before backward, including when this rank has none.
                paired = sum(int(np.asarray(sample["future_valid"], dtype=bool).all(axis=0).sum())
                             for batch in self._pending_batches for sample in batch)
                self._change_count = torch.tensor(float(paired), device=self.accelerator.device)
                if dist.is_initialized():
                    dist.all_reduce(self._change_count)
            self._step_sums = None
            self._window_data_time = time.perf_counter() - start
            self._window_model_time = 0.
        return self._pending_batches.popleft()

    def _train_step(self, batch_vla, batch_vlm=None):
        from openpi.models_pytorch.foresight import distributed_future_loss
        started = time.perf_counter()
        if self._window_model_time == 0:
            self._window_started = started
        query_before = None
        with self.accelerator.accumulate(self.model):
            probe = self.completed_steps < 5 or (self.completed_steps + 1) % self.config.trainer.logging_frequency == 0
            if self.accelerator.sync_gradients and probe:
                policy = self.accelerator.unwrap_model(self.model).policy_model
                tracked = policy.change_queries if self._change_only else policy.future_queries
                query_before = tracked.detach().float().clone()
            context = nullcontext() if pi05_official_precision_enabled(self.config) else torch.autocast("cuda", dtype=torch.bfloat16)
            with context:
                output = self.model(batch_vla)
                cfg = self.accelerator.unwrap_model(self.model).policy_model.foresight
                loss = output["action_loss"]
                if not self._change_only:
                    weight = cfg.weight(self.completed_steps)
                    future = distributed_future_loss(output["future_sum"], self._future_global_count,
                        world_size=self.accelerator.num_processes,
                        accumulation_steps=self.accelerator.gradient_accumulation_steps)
                    loss = loss + weight * future
                if self._change_weight is not None:
                    change_weight = self._change_weight * min(1., self.completed_steps / cfg.loss_warmup_optimizer_steps)
                    change = distributed_future_loss(output["change_sum"], self._change_count,
                        world_size=self.accelerator.num_processes,
                        accumulation_steps=self.accelerator.gradient_accumulation_steps)
                    loss = loss + change_weight * change
            finite = torch.isfinite(loss.detach()).all().int()
            if dist.is_initialized():
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if not finite.item():
                raise FloatingPointError(f"Nonfinite foresight loss at update {self.completed_steps}")
            self.accelerator.backward(loss)
            norm = None
            if self.accelerator.sync_gradients and self.config.trainer.gradient_clipping is not None:
                norm = self.accelerator.clip_grad_norm_(self.model.parameters(), self.config.trainer.gradient_clipping)
            self.optimizer.step()
            if self.accelerator.sync_gradients:
                if cfg.teacher_ema_decay is not None:
                    skipped = self.accelerator.optimizer_step_was_skipped
                    skipped = skipped or bool(getattr(getattr(self.model, "optimizer", None), "overflow", False))
                    if skipped:
                        raise RuntimeError("Optimizer step skipped; do not advance teacher or progress")
                    module = self.accelerator.unwrap_model(self.model)
                    vision = module.policy_model.paligemma_with_expert.paligemma.model.vision_tower
                    module.get_future_teacher(self.accelerator.device).update(vision, self.completed_steps + 1)
                if self.ema is not None:
                    self.ema.update(self.accelerator.unwrap_model(self.model))
                self.lr_scheduler.step()
            self.optimizer.zero_grad()
        pieces = []
        if not self._change_only:
            pieces.extend((output["future_head_sum"].detach().flatten(),
                           output["future_head_count"].detach().flatten().float()))
        if self._change_weight is not None:
            pieces.append(torch.stack((output["change_sum"].detach(), output["change_count"])))
        sums = torch.cat([*pieces, output["action_loss"].detach().reshape(1)]).float()
        self._step_sums = sums if self._step_sums is None else self._step_sums + sums
        self._window_model_time += time.perf_counter() - started
        if not self.accelerator.sync_gradients:
            return {}
        if self._pending_batches:
            raise RuntimeError("Accelerate synchronization does not match the prefetched accumulation window")
        if dist.is_initialized():
            dist.all_reduce(self._step_sums)
        action = self._step_sums[-1] / (self.accelerator.num_processes * self.accelerator.gradient_accumulation_steps)
        total = action
        metrics = {"action_dit_loss": action.item(), "cuda_peak_gb": torch.cuda.max_memory_allocated() / 1e9}
        if not self._change_only:
            heads = len(cfg.future_offsets) * len(cfg.future_view_keys)
            if self._control in ("sparse", "dense"):
                heads = len(cfg.future_view_keys)
            numerator, counts = self._step_sums[:heads], self._step_sums[heads:2 * heads]
            mean = numerator.sum() / counts.sum().clamp_min(1)
            total = total + weight * mean
            metrics.update(future_loss=mean.item(), future_weight=weight, future_valid_count=counts.sum().item(),
                           future_valid_ratio=counts.sum().item() / (self.total_batch_size * heads))
            if self._control:
                metrics[self._control + "_loss"] = mean.item()
                metrics["teacher_frames"] = 0 if self._control == "pixel" else int(counts.sum().item()) * len(cfg.future_offsets)
                if self._control != "pixel":
                    metrics["video_tokens"] = metrics["teacher_frames"] // 2 * 196
            for i, value in enumerate(numerator / counts.clamp_min(1)):
                metrics[f"future/head_{i}"] = value.item()
        if self._change_weight is not None:
            delta_sum, delta_count = self._step_sums[-3:-1]
            change_mean = delta_sum / delta_count.clamp_min(1)
            total = total + change_weight * change_mean
            metrics.update(change_loss=change_mean.item(), change_weight=change_weight,
                           change_valid_count=delta_count.item())
        metrics["total_loss"] = total.item()
        if cfg.teacher_ema_decay is not None:
            teacher = self.accelerator.unwrap_model(self.model).get_future_teacher(self.accelerator.device)
            metrics.update(teacher_ema_decay=teacher.decay, teacher_updates=teacher.updates)
        if norm is None and hasattr(self.model, "get_global_grad_norm"):
            norm = self.model.get_global_grad_norm()
        if norm is not None:
            metrics["gradient_norm"] = float(norm)
        if query_before is not None:
            query = tracked.detach().float()
            metrics["query_update_max"] = (query - query_before).abs().max().item()
            metrics["query_weight_norm"] = query.norm().item()
        self._window_model_time = time.perf_counter() - self._window_started
        metrics["timing/data"] = self._window_data_time
        metrics["timing/model"] = self._window_model_time
        metrics["samples_per_second"] = self.total_batch_size / max(self._window_data_time + self._window_model_time, 1e-6)
        # Scalars above already synchronize the optimizer step. Capture an interval,
        # not just the single update selected by logging_frequency. Reset on saves.
        self._interval_updates += 1
        self._interval_data += self._window_data_time
        if probe:
            elapsed = time.perf_counter() - self._interval_start
            metrics.update(interval_updates=self._interval_updates, interval_wall_s=elapsed,
                           interval_data_s=self._interval_data,
                           interval_windows_s=self.total_batch_size*self._interval_updates / elapsed,
                           peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                           peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
            self._interval_start = None
            self._interval_data = 0.
            self._interval_updates = 0
        return metrics

    def _log_metrics(self, metrics):
        super()._log_metrics(metrics)
        if self.accelerator.is_main_process and (self.completed_steps <= 5 or
                self.completed_steps % self.config.trainer.logging_frequency == 0):
            with (Path(self.config.output_dir) / "foresight_metrics.jsonl").open("a") as f:
                f.write(json.dumps({"step":self.completed_steps, **metrics}) + "\n")


    def _save_checkpoint(self):
        self._interval_start = None
        self._interval_updates = 0
        self._interval_data = 0.
        self._teacher_audit(phase=f"step{self.completed_steps}")
        super()._save_checkpoint()
        control = self.config.trainer.get("auto_resume_control_dir")
        if not control:
            return
        error = [None]
        if self.accelerator.is_main_process:
            try:
                from starVLA.training.foresight_recovery import commit_and_prune
                commit_and_prune(self.config.output_dir, self.completed_steps, control)
            except Exception as exc:
                error[0] = f"Rolling checkpoint commit failed: {exc}"
        if dist.is_initialized():
            dist.broadcast_object_list(error, src=0)
        if error[0]:
            raise RuntimeError(error[0])

    def _finalize_training(self):
        if not self.config.trainer.get("auto_resume_control_dir"):
            return super()._finalize_training()
        goal = self.config.trainer.max_train_steps
        stop = min(goal, int(self.config.trainer.get("stop_after_steps", goal)))
        if self.completed_steps != stop:
            raise RuntimeError("Managed training ended before the target update count")
        if stop < goal:
            self._teacher_audit(phase="probe_final")
        # The final full state and evaluation weights were committed by _save_checkpoint.
        # Avoid writing a second copy under final_model; retention owns the saved results.
        self.accelerator.wait_for_everyone()
        marker = "FORESIGHT_MANAGED_PROBE_COMPLETE" if stop < goal else "FORESIGHT_MANAGED_TRAINING_COMPLETE"
        self.accelerator.print(marker, self.completed_steps)
