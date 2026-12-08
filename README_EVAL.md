# RoboTwin Evaluation

Evaluation runs through two components:

- `eval.sh` (this project root) — the entry point. It shards the task list,
  launches several worker processes in parallel, and aggregates their results.
- `eval_vla_bridge.py` — the evaluation loop. It imports RoboTwin from
  `ROBOTWIN_ROOT` and uses that directory as its working directory so that
  RoboTwin's asset paths resolve correctly.

## Usage

```bash
conda activate RoboTwin
ROBOTWIN_ROOT=/path/to/RoboTwin CHECKPOINT_PATH=/path/to/checkpoint.pt bash eval.sh
```

`eval.sh` defaults to a sibling `RoboTwin` checkout. Pass any existing weights
file via `CHECKPOINT_PATH`. The bridge reads `config.yaml` next to the weights
by default. Use `CONFIG_PATH` to select another model config,
`NORM_STATS_PATH` to select the training statistics, and `TASK_COND_DIR` to
override the task condition directory. Relative model resource paths from
the config resolve from the LiLa-WAM root when using `CHECKPOINT_PATH`.

For a single-task smoke test, launch the same bridge directly.

```bash
ROBOTWIN_ROOT=/path/to/RoboTwin python -u eval_vla_bridge.py \
  --checkpoint_path /path/to/checkpoint.pt --task_names adjust_bottle --test_num 1
```

Set `--video_fps 20` for the bridge or `VIDEO_FPS=20` for `eval.sh` to play
saved videos at 20 frames per second. The default is 10 FPS. This setting
changes playback speed. Frames are still captured at the action boundaries.

If SAPIEN reports `OIDN Error: unsupported device type: CUDA`, add
`--disable_rt_denoiser` to the bridge command or set `DISABLE_RT_DENOISER=1`
when running `eval.sh`. Camera rendering continues with ray tracing.
Use the same denoiser setting for runs you intend to compare.

To watch per-task success rates live while eval.sh is running, open a second
terminal:

```bash
python monitor_eval.py      # refresh every 2s (pass a number to change)
```

It shows `suc/done/target` and the current rate for every running task, plus
finished tasks and an overall line.

Edit the top of `eval.sh` to configure the run:

- `TASKS` — uncomment the tasks to evaluate
- `NUM_WORKERS` — number of parallel worker processes (default 2); tasks are
  distributed round-robin, each worker evaluates its shard sequentially in a
  single process
- `GPU_IDS` — optional comma-separated CUDA GPU indices, one per worker.
  Set `GPU_IDS=0,1 NUM_WORKERS=2` to give each worker a separate CUDA GPU.
- `CKPT_SETTING` / `CHECKPOINT_EP` — legacy checkpoint selection under `checkpoints_vla/`
- `TEST_NUM` — episodes per task
- `TASK_CONFIG` / `INSTRUCTION_TYPE` — `demo_clean`/`demo_randomized`,
  `unseen`/`seen`

## Outputs

- `eval_result/eval_summary.txt` — one line appended as soon as each task
  finishes (timestamp, checkpoint, task, success count, rate); survives
  interrupted runs
- `eval_result/logs/worker_<i>.log` — per-worker logs
- `eval_result/bridge_results/worker_<i>.json` — machine-readable results
- `eval_result/<task>/test_policy/<task_config>/<ckpt>/<timestamp>/result.txt`
  — per-task success rate, counts, expert screening, timing, and per-episode
  seeds and action steps. Selected episode videos are saved alongside it when
  `eval_video_log` is enabled. All tasks and workers share a limit of two
  successful and two failed videos per run. Filenames include the outcome,
  episode index, and seed.

The final per-task and average success rates are printed at the end of the
`eval.sh` run.
