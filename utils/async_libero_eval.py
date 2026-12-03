"""Queue LIBERO rollouts in a subprocess and collect results from training."""

import json
import logging
import os
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import torch


logger = logging.getLogger(__name__)


@dataclass
class EvaluationJob:
    epoch: int
    step: int
    checkpoint: Path
    output_dir: Path
    temporary_checkpoint: bool

    def discard_snapshot(self):
        if self.temporary_checkpoint:
            try:
                self.checkpoint.unlink(missing_ok=True)
            except OSError:
                logger.warning("Could not remove evaluation snapshot %s", self.checkpoint, exc_info=True)


class AsyncLiberoEvaluator:
    def __init__(self, settings, run_dir):
        self.settings = settings
        self.run_dir = Path(run_dir).resolve()
        self.jobs = deque()
        self.active = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if self.active is not None:
            job, process, _ = self.active
            if process.poll() is None:
                process.kill()
                process.wait()
            job.discard_snapshot()
        for job in self.jobs:
            job.discard_snapshot()

    def submit(self, epoch, step, model, checkpoint_path):
        if epoch % self.settings.every_n_epochs:
            return
        output_dir = self.run_dir / 'evaluation' / f'epoch_{epoch}'
        checkpoint = Path(checkpoint_path).resolve() if checkpoint_path else output_dir / 'weights.pt'
        job = EvaluationJob(epoch, step, checkpoint, output_dir, checkpoint_path is None)
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            if job.temporary_checkpoint:
                torch.save({'epoch': epoch, 'global_step': step, 'model_state_dict': model.state_dict()}, checkpoint)
        except (OSError, RuntimeError):
            logger.exception("Could not prepare LIBERO evaluation for epoch %d", epoch)
            job.discard_snapshot()
            return
        self.jobs.append(job)
        logger.info("Queued LIBERO evaluation for epoch %d at optimizer step %d", epoch, step)

    def poll(self, swan_run):
        if self.active is not None:
            job, process, started = self.active
            if process.poll() is None:
                timeout = self.settings.get('timeout_seconds')
                if timeout and time.monotonic() - started >= timeout:
                    process.kill()
                    logger.warning("LIBERO evaluation timed out at epoch %d", job.epoch)
                return
            self.active = None
            try:
                if process.returncode:
                    logger.warning("LIBERO evaluation failed at epoch %d (exit %d). See %s",
                                   job.epoch, process.returncode, job.output_dir / 'worker.log')
                else:
                    self._record_result(job, swan_run)
            except Exception:
                logger.exception("Could not record LIBERO evaluation for epoch %d", job.epoch)
            finally:
                job.discard_snapshot()

        while self.jobs and self.active is None:
            job = self.jobs.popleft()
            try:
                self.active = (job, self._start(job), time.monotonic())
            except OSError:
                logger.exception("Could not start LIBERO evaluation for epoch %d", job.epoch)
                job.discard_snapshot()

    def finish(self, swan_run):
        if self.jobs or self.active is not None:
            logger.info("Training updates finished. Waiting for queued LIBERO results before closing SwanLab.")
        while self.jobs or self.active is not None:
            self.poll(swan_run)
            if self.active is not None:
                try:
                    self.active[1].wait(timeout=1)
                except subprocess.TimeoutExpired:
                    pass

    def _start(self, job):
        python = self.settings.get('python') or sys.executable
        command = [os.path.expanduser(python), '-u', '-m', 'utils.eval_libero',
                   '--config', str(self.run_dir / 'config.yaml'), '--checkpoint', str(job.checkpoint),
                   '--output', str(job.output_dir / 'result.json')]
        threads = str(self.settings.cpu_threads)
        env = {**os.environ, 'OMP_NUM_THREADS': threads, 'MKL_NUM_THREADS': threads,
               'OPENBLAS_NUM_THREADS': threads, 'LP_NUM_THREADS': threads}
        env.setdefault('NUMBA_CACHE_DIR', str(self.run_dir / 'evaluation' / 'numba_cache'))
        env.setdefault('MPLCONFIGDIR', str(self.run_dir / 'evaluation' / 'matplotlib'))
        with (job.output_dir / 'worker.log').open('w') as log:
            return subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)

    @staticmethod
    def _record_result(job, swan_run):
        path = job.output_dir / 'result.json'
        data = json.loads(path.read_text(encoding='utf-8'))
        if (data['epoch'], data['global_step']) != (job.epoch, job.step):
            raise ValueError(f"Evaluation result did not match its checkpoint: {path}")
        overall = data['overall']
        logger.info("LIBERO epoch %d: %d/%d successes, suite mean %.1f%%. See %s",
                    job.epoch, overall['successes'], overall['episodes'], data['macro_success_rate'] * 100, path)
        if swan_run is None:
            return
        metrics = {'eval/checkpoint_epoch': job.epoch, 'eval/checkpoint_step': job.step,
                   'eval/macro_success_rate': data['macro_success_rate'], 'eval/seconds': data['seconds']}
        for label, result in [('overall', overall), *data['suites'].items()]:
            for key in ('success_rate', 'successes', 'episodes', 'mean_steps'):
                metrics[f'eval/{label}/{key}'] = result[key]
        swan_run.log(metrics, step=job.step)
