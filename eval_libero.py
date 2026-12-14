"""Run the training-time LIBERO evaluator on saved checkpoints."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from omegaconf import OmegaConf


def checkpoint_paths(entries):
    paths = []
    for entry in entries:
        path = entry.expanduser().resolve()
        if path.is_dir():
            files = sorted(path.glob('checkpoint_epoch_*.pt'),
                           key=lambda p: int(p.stem.rsplit('_', 1)[-1]))
            if not files:
                raise ValueError(f'No checkpoint_epoch_*.pt files in {path}')
            paths.extend(files)
        elif path.is_file():
            paths.append(path)
        else:
            raise ValueError(f'Checkpoint path does not exist: {path}')
    return list(dict.fromkeys(paths))


def parse_suite_values(entries, convert, suites):
    values = {}
    for entry in entries:
        suite, separator, value = entry.partition('=')
        if not separator or suite not in suites or suite in values:
            raise ValueError(f'Expected one SUITE=VALUE entry per suite, got {entry!r}')
        values[suite] = convert(value)
    return values


def run_evaluation(checkpoint, config, output_dir, videos_per_outcome):
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / 'config.yaml'
    with config_path.open('x', encoding='utf-8') as config_file:
        OmegaConf.save(config, config_file, resolve=True)
    result_path = output_dir / 'result.json'
    log_path = output_dir / 'worker.log'
    settings = config.evaluation
    python = os.path.expanduser(settings.get('python') or sys.executable)
    command = [python, '-u', '-m', 'utils.eval_libero', '--config', str(config_path),
               '--checkpoint', str(checkpoint), '--output', str(result_path),
               '--local-videos-per-outcome', str(videos_per_outcome)]
    threads = str(settings.cpu_threads)
    env = {**os.environ, 'OMP_NUM_THREADS': threads, 'MKL_NUM_THREADS': threads,
           'OPENBLAS_NUM_THREADS': threads, 'LP_NUM_THREADS': threads}
    env.setdefault('NUMBA_CACHE_DIR', str(output_dir.parent / 'numba_cache'))
    env.setdefault('MPLCONFIGDIR', str(output_dir.parent / 'matplotlib'))
    try:
        with log_path.open('w', encoding='utf-8') as log:
            subprocess.run(command, cwd=Path(__file__).resolve().parent, env=env,
                           stdin=subprocess.DEVNULL, stdout=log,
                           timeout=settings.get('timeout_seconds'), check=True)
    finally:
        (output_dir / '.rollout-in-progress.mp4').unlink(missing_ok=True)
        (output_dir / '.rollout-encoded.mp4').unlink(missing_ok=True)
    result = json.loads(result_path.read_text(encoding='utf-8'))
    for suite, scores in result['suites'].items():
        print(f"  {suite}: {scores['successes']}/{scores['episodes']} ({scores['success_rate']:.1%})")
    print(f"  Overall: {result['overall']['success_rate']:.1%}, suite mean: {result['macro_success_rate']:.1%}")
    print(f'  Results: {result_path}', flush=True)


def main():
    from utils.eval_libero import LANGUAGE_MODES, SUITES, validate_settings

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', nargs='+', action='extend', type=Path, required=True,
                        help='Checkpoint files or training run directories')
    parser.add_argument('--save-dir', type=Path,
                        help='Output directory. With multiple checkpoints, each gets its own subdirectory.')
    parser.add_argument('--videos-per-outcome', type=int, default=2,
                        help='Videos per task and outcome (default: 2 successes and 2 failures; 0 disables capture)')
    parser.add_argument('--config', type=Path,
                        help='Config for all checkpoints. Defaults to config.yaml beside each checkpoint.')
    parser.add_argument('--device', help='Override the inference device, for example cpu or cuda:0')
    parser.add_argument('--cuda-visible-devices', help='Override GPU visibility for the evaluator')
    parser.add_argument('--renderer', choices=('osmesa', 'egl'), help='Override the simulator renderer')
    parser.add_argument('--seed', type=int, help='Override the simulator and action-sampling seed')
    parser.add_argument('--norm-stats-path', type=Path, help='Path to the prepared LIBERO stats and VTT file')
    parser.add_argument('--language-mode', choices=LANGUAGE_MODES,
                        help='Use the correct, disabled or mismatched instruction with a language checkpoint')
    parser.add_argument('--suites', nargs='+', help='Suites to run: spatial, object, goal, long')
    parser.add_argument('--tasks', nargs='+', default=[], metavar='SUITE=IDS',
                        help='Select zero-based task IDs, for example spatial=0,2,5')
    parser.add_argument('--episodes', nargs='+', default=[], metavar='SUITE=COUNT',
                        help='Total episodes per suite, for example spatial=30 goal=20')
    args = parser.parse_args()
    if args.videos_per_outcome < 0:
        parser.error('--videos-per-outcome must be non-negative')
    try:
        paths = checkpoint_paths(args.checkpoint)
        selected = set(args.suites or SUITES)
        if selected - SUITES.keys():
            raise ValueError(f'Known suites: {", ".join(SUITES)}')
        counts = parse_suite_values(args.episodes, int, selected)
        tasks = parse_suite_values(args.tasks, lambda text: [int(i) for i in text.split(',')], selected)
    except ValueError as exc:
        parser.error(str(exc))
    root = (args.save_dir or Path('eval_result/libero')).expanduser().resolve()
    jobs = {}
    for checkpoint in paths:
        config_path = args.config.expanduser() if args.config else checkpoint.parent / 'config.yaml'
        if not config_path.is_file():
            parser.error(f'Missing config for {checkpoint}: {config_path}. Pass --config explicitly.')
        config = OmegaConf.load(config_path)
        if config.get('dataset', {}).get('type') != 'libero' or 'evaluation' not in config:
            parser.error(f'Expected a LIBERO training config with evaluation settings: {config_path}')
        for field in ('device', 'cuda_visible_devices', 'renderer', 'language_mode', 'seed'):
            value = getattr(args, field)
            if value is not None:
                config.evaluation[field] = value
        if args.norm_stats_path is not None:
            config.dataset.norm_stats_path = str(args.norm_stats_path.expanduser().resolve())
        settings = config.evaluation
        if args.suites or counts:
            budgets = {**settings.episodes_per_suite, **counts}
            if args.suites and any(budgets.get(suite, 0) <= 0 for suite in selected):
                parser.error('Set a positive --episodes budget for each explicitly selected suite.')
            settings.episodes_per_suite = {s: n for s, n in budgets.items() if s in selected}
        task_ids = {**settings.get('task_ids', {}), **tasks}
        if task_ids:
            settings.task_ids = {s: ids for s, ids in task_ids.items() if s in selected}
        try:
            validate_settings(config)
        except ValueError as exc:
            parser.error(str(exc))
        output_dir = root if args.save_dir and len(paths) == 1 else root / checkpoint.parent.name / checkpoint.stem
        occupied = output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir()))
        if output_dir in jobs or occupied:
            parser.error(f'Output already in use: {output_dir}. Choose a different --save-dir or split the runs.')
        jobs[output_dir] = checkpoint, config

    failed = False
    for output_dir, (checkpoint, config) in jobs.items():
        print(f'Evaluating {checkpoint}\n  Worker log: {output_dir / "worker.log"}', flush=True)
        try:
            run_evaluation(checkpoint, config, output_dir, args.videos_per_outcome)
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            print(f'Evaluation failed for {checkpoint}: {exc}\nSee {output_dir / "worker.log"}', file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
