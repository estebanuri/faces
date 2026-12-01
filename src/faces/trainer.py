"""FaceTrainer: robust face-recognition training loop."""

from __future__ import annotations

import json
import os
import tempfile
import time
import traceback
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from tqdm import tqdm

from faces.reporting import append_history_csv, load_history_csv, plot_history, write_run_report
from faces.evaluation import evaluate_verification_bin


class Trainer:
    """Standard supervised training loop for face-recognition backbones."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: torch.utils.data.DataLoader,
        val_datasets: dict[str, Any],
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler._LRScheduler | None,
        device: str | torch.device,
        run_dir: str | os.PathLike[str],
        epochs: int,
        mixed_precision: str | None = None,
        eval_every: int = 1,
        val_batch_size: int = 128,
        num_workers: int = 2,
        debug_batches: int = 0,
        scheduler_step_per_batch: bool = True,
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.criterion = criterion.to(self.device)
        self.train_loader = train_loader
        self.val_datasets = dict(val_datasets)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.run_dir = Path(run_dir)
        self.epochs = int(epochs)
        self.eval_every = max(1, int(eval_every))
        self.val_batch_size = int(val_batch_size)
        self.num_workers = int(num_workers)
        self.debug_batches = int(debug_batches)
        self.scheduler_step_per_batch = bool(scheduler_step_per_batch)

        self.checkpoints_dir = self.run_dir / "checkpoints"
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.run_dir / "train.log"

        # ---- mixed precision resolution -----------------------------------
        self.amp_enabled = False
        self.amp_dtype: torch.dtype | None = None
        self.scaler: GradScaler | None = None

        if mixed_precision is not None:
            mp = str(mixed_precision).lower()
            if mp == "auto":
                if self.device.type == "cuda":
                    if torch.cuda.is_bf16_supported():
                        self.amp_dtype = torch.bfloat16
                    else:
                        self.amp_dtype = torch.float16
                    self.amp_enabled = True
                    if self.amp_dtype == torch.float16:
                        self.scaler = GradScaler(device_type=self.device.type)
            elif mp in ("bf16", "fp16"):
                self.amp_enabled = True
                self.amp_dtype = torch.bfloat16 if mp == "bf16" else torch.float16
                if self.amp_dtype == torch.float16:
                    self.scaler = GradScaler(device_type=self.device.type)
            else:
                raise ValueError(
                    "mixed_precision must be None, 'auto', 'bf16' or 'fp16', "
                    f"got {mixed_precision!r}"
                )

        # ---- training state -----------------------------------------------
        self.best_mean_acc = -1.0
        self.start_epoch = 1
        self.history: dict[str, list] = {}
        self.config: dict | None = None

    def log(self, msg: str) -> None:
        """Print to stdout and append timestamped line to <run_dir>/train.log."""
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        try:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
                f.flush()
        except Exception:
            pass

    # ------------------------------------------------------------------ train
    def _train_one_epoch(self, epoch: int) -> dict[str, float]:
        self.model.train()
        self.criterion.train()

        device = self.device
        use_cuda = device.type == "cuda"
        scaler = self.scaler
        use_amp = self.amp_enabled
        dtype = self.amp_dtype
        step_per_batch = self.scheduler_step_per_batch

        total_loss = 0.0
        total_count = 0

        pbar = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch}/{self.epochs} [train]",
            leave=False,
            dynamic_ncols=True,
        )
        for batch_idx, (images, labels) in enumerate(pbar):
            if self.debug_batches > 0 and batch_idx >= self.debug_batches:
                break

            images = images.to(device, non_blocking=use_cuda)
            labels = labels.to(device, non_blocking=use_cuda)

            self.optimizer.zero_grad(set_to_none=True)

            ctx = autocast(device_type=device.type, dtype=dtype) if use_amp else nullcontext()
            with ctx:
                embeddings = self.model(images)
                loss = self.criterion(embeddings.float(), labels)

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(self.optimizer)
                scaler.update()
            else:
                loss.backward()
                self.optimizer.step()

            if step_per_batch and self.scheduler is not None:
                self.scheduler.step()

            batch_size = images.size(0)
            total_loss += float(loss.item()) * batch_size
            total_count += batch_size
            pbar.set_postfix(loss=f"{total_loss / max(1, total_count):.4f}")

        avg_loss = total_loss / max(1, total_count)
        return {"train_loss": avg_loss}

    # ------------------------------------------------------------------ valid
    @torch.no_grad()
    def _validate(self) -> dict[str, float]:
        if not self.val_datasets:
            return {}

        self.model.eval()
        results: dict[str, float] = {}

        for name, ds in self.val_datasets.items():
            res = evaluate_verification_bin(
                self.model,
                ds,
                self.device,
                batch_size=self.val_batch_size,
                num_workers=self.num_workers,
                use_flip=True,
            )
            results[f"valid_{name}"] = float(res["acc"])

        if results:
            results["valid_mean_acc"] = float(sum(results.values()) / len(results))
        return results

    # ------------------------------------------------------ checkpoints / io
    def _current_lr(self) -> float | None:
        if self.optimizer is None:
            return None
        return self.optimizer.param_groups[0].get("lr")

    def _save_checkpoint(self, path: str | os.PathLike[str], epoch: int) -> None:
        """Atomic checkpoint save (temp file in same dir + os.replace)."""
        payload: dict[str, Any] = {
            "epoch": int(epoch),
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "model_state_dict": self.model.state_dict(),
            "criterion_state_dict": self.criterion.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": (
                self.scheduler.state_dict() if self.scheduler is not None else None
            ),
            "best_mean_acc": self.best_mean_acc,
            "history": dict(self.history),
            "config": self.config,
        }

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp_", suffix=".pth")
        os.close(fd)
        try:
            torch.save(payload, tmp_name)
            os.replace(tmp_name, path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def load_checkpoint(self, ckpt_path: str | os.PathLike[str]) -> int:
        """Restore model/criterion/optimizer/scheduler state from a checkpoint."""
        ckpt_path = Path(ckpt_path)
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)

        self.model.load_state_dict(ckpt["model_state_dict"], strict=True)

        crit_state = ckpt.get("criterion_state_dict")
        if crit_state is not None:
            try:
                self.criterion.load_state_dict(crit_state, strict=False)
            except Exception:
                own = self.criterion.state_dict()
                filtered = {
                    k: v
                    for k, v in crit_state.items()
                    if k in own and own[k].shape == v.shape
                }
                self.criterion.load_state_dict(filtered, strict=False)

        opt_state = ckpt.get("optimizer_state_dict")
        if opt_state is not None:
            self.optimizer.load_state_dict(opt_state)
        if self.scheduler is not None:
            sch_state = ckpt.get("scheduler_state_dict")
            if sch_state is not None:
                self.scheduler.load_state_dict(sch_state)

        self.best_mean_acc = float(ckpt.get("best_mean_acc", -1.0))

        history = ckpt.get("history")
        if history is None:
            history = load_history_csv(self.run_dir)
        self.history = dict(history) if history else {}

        prev_epoch = int(ckpt.get("epoch", 0))
        prev_ts = ckpt.get("timestamp", "unknown")
        start_epoch = prev_epoch + 1
        self.start_epoch = start_epoch
        self.log(
            f"[resume] loaded {ckpt_path} (completed epoch={prev_epoch} at {prev_ts}, "
            f"best_mean_acc={self.best_mean_acc:.4f}) -> start_epoch={start_epoch}"
        )
        return start_epoch

    # -------------------------------------------------------------------- run
    def run(self, config: dict | None = None) -> dict[str, Any]:
        """Execute the full training loop with live per-epoch logging and plots."""
        self.config = config
        self.run_dir.mkdir(parents=True, exist_ok=True)

        is_resume = self.start_epoch > 1
        try:
            write_run_report(
                self.run_dir,
                config or {},
                model=self.model,
                criterion=self.criterion,
                append=is_resume,
            )
        except Exception:
            pass

        self.log(
            f"[start] run_dir={self.run_dir} epochs={self.start_epoch}..{self.epochs} "
            f"device={self.device} amp={self.amp_dtype} batches/epoch={len(self.train_loader)}"
        )

        last_completed_epoch = self.start_epoch - 1

        try:
            for epoch in range(self.start_epoch, self.epochs + 1):
                self.log(f"[epoch_begin] Epoch {epoch}/{self.epochs}")
                t0 = time.perf_counter()
                train_metrics = self._train_one_epoch(epoch)
                train_time = time.perf_counter() - t0

                t0 = time.perf_counter()
                do_validation = (epoch % self.eval_every == 0) or (epoch == self.epochs)
                valid_metrics = self._validate() if do_validation else {}
                valid_time = time.perf_counter() - t0
                epoch_time = train_time + valid_time

                lr = self._current_lr()
                row: dict[str, Any] = {
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "epoch": epoch,
                    "lr": lr,
                    "train_time_sec": round(train_time, 2),
                    "valid_time_sec": round(valid_time, 2),
                    "epoch_time_sec": round(epoch_time, 2),
                }
                row.update(train_metrics)
                row.update(valid_metrics)

                append_history_csv(self.run_dir, row)
                for key, value in row.items():
                    self.history.setdefault(key, []).append(value)

                mean_acc = valid_metrics.get("valid_mean_acc")
                if mean_acc is not None and mean_acc > self.best_mean_acc:
                    self.best_mean_acc = float(mean_acc)
                    self._save_checkpoint(
                        self.checkpoints_dir / "best_model.pth", epoch
                    )

                self._save_checkpoint(self.checkpoints_dir / "last_model.pth", epoch)
                last_completed_epoch = epoch

                # Console + train.log summary per epoch
                val_parts = [
                    f"{k[len('valid_'):]}={v:.4f}"
                    for k, v in valid_metrics.items()
                    if k != "valid_mean_acc"
                ]
                if mean_acc is not None:
                    val_parts.append(f"mean={mean_acc:.4f}")
                val_str = f" | {', '.join(val_parts)}" if val_parts else ""
                self.log(
                    f"Epoch [{epoch}/{self.epochs}] "
                    f"loss={train_metrics['train_loss']:.4f}, lr={lr:.6f}"
                    f"{val_str} | best={self.best_mean_acc:.4f} "
                    f"({epoch_time:.1f}s)"
                )

                # Live plot update at the end of every epoch
                try:
                    plot_history(self.run_dir, self.history)
                except Exception as exc:
                    self.log(f"[warn] plotting failed at epoch {epoch}: {exc}")

        except KeyboardInterrupt:
            self.log(
                f"[interrupted] KeyboardInterrupt after epoch {last_completed_epoch}"
            )
            if last_completed_epoch >= self.start_epoch:
                self._save_checkpoint(
                    self.checkpoints_dir / "last_model.pth", last_completed_epoch
                )
            raise
        except Exception as exc:
            self.log(
                f"[error] crashed after epoch {last_completed_epoch}: {exc}\n"
                f"{traceback.format_exc()}"
            )
            raise

        final_epoch = last_completed_epoch
        completed = {
            "status": "completed",
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "final_epoch": int(final_epoch),
            "best_mean_acc": float(self.best_mean_acc),
        }
        (self.run_dir / "completed.json").write_text(
            json.dumps(completed, indent=2), encoding="utf-8"
        )
        self.log(
            f"[completed] final_epoch={final_epoch} best_mean_acc={self.best_mean_acc:.4f}"
        )

        try:
            plot_history(self.run_dir, self.history)
        except Exception:
            pass

        return completed