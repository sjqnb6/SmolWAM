# eval_vla_bridge.py
# Evaluate RoboTwin tasks sequentially in one process, using LiLa-WAM for
# inference. RoboTwin resolves simulation assets relative to its root.
import sys
import os
import subprocess
import fcntl
from collections import Counter
from contextlib import nullcontext
from math import isfinite
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter
import matplotlib.pyplot as plt

launch_root = Path.cwd()
bridge_root = Path(__file__).resolve().parent
robotwin_root = Path(os.environ.get("ROBOTWIN_ROOT", bridge_root)).resolve()
sys.path.insert(0, str(robotwin_root))
os.chdir(robotwin_root)

from envs import CONFIGS_PATH
from envs.utils.create_actor import UnStableError
import torch
import numpy as np

import json
import yaml
from datetime import datetime
import importlib
import argparse

from description.utils.generate_episode_instructions import *

import logging
logging.getLogger("curobo").setLevel(logging.WARNING)

VIDEOS_PER_OUTCOME = 2
DEFAULT_VIDEO_FPS = 10


def disable_oidn():
    from sapien import render

    set_denoiser = render.set_ray_tracing_denoiser

    def set_denoiser_without_oidn(name):
        set_denoiser("none" if name == "oidn" else name)

    # RoboTwin requests OIDN each time it initializes a scene, including
    # the startup render test and the expert check before each rollout.
    render.set_ray_tracing_denoiser = set_denoiser_without_oidn
    print("[Render] OIDN ray-tracing denoiser disabled")


def class_decorator(task_name):
    envs_module = importlib.import_module(f"envs.{task_name}")
    try:
        env_class = getattr(envs_module, task_name)
        env_instance = env_class()
    except Exception:
        raise SystemExit("No Task")
    return env_instance


def eval_function_decorator(policy_name, model_name):
    try:
        policy_model = importlib.import_module(policy_name)
        return getattr(policy_model, model_name)
    except ImportError as e:
        raise e


def get_camera_config(camera_type):
    camera_config_path = Path(CONFIGS_PATH) / "_camera_config.yml"
    assert os.path.isfile(camera_config_path), "task config file is missing"
    with open(camera_config_path, "r", encoding="utf-8") as f:
        args = yaml.load(f.read(), Loader=yaml.FullLoader)
    assert camera_type in args, f"camera {camera_type} is not defined"
    return args[camera_type]


def get_embodiment_config(robot_file):
    robot_config_file = os.path.join(robot_file, "config.yml")
    with open(robot_config_file, "r", encoding="utf-8") as f:
        embodiment_args = yaml.load(f.read(), Loader=yaml.FullLoader)
    return embodiment_args


def main(usr_args):
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    task_name = usr_args["task_name"]
    task_config = usr_args["task_config"]
    ckpt_setting = usr_args["ckpt_setting"]

    policy_name = 'test_policy'
    instruction_type = usr_args["instruction_type"]
    report_progress(task_name, 0, 0, usr_args["test_num"], usr_args.get("status_path"))
    video_dir = None
    video_size = None

    with open(Path(CONFIGS_PATH) / f"{task_config}.yml", "r", encoding="utf-8") as f:
        args = yaml.load(f.read(), Loader=yaml.FullLoader)
    print('args:', args)
    args['task_name'] = task_name
    args["task_config"] = task_config
    args["ckpt_setting"] = ckpt_setting

    embodiment_type = args.get("embodiment")
    embodiment_config_path = os.path.join(CONFIGS_PATH, "_embodiment_config.yml")
    with open(embodiment_config_path, "r", encoding="utf-8") as f:
        _embodiment_types = yaml.load(f.read(), Loader=yaml.FullLoader)

    def get_embodiment_file(embodiment_type):
        robot_file = _embodiment_types[embodiment_type]["file_path"]
        if robot_file is None:
            raise "No embodiment files"
        return robot_file

    with open(Path(CONFIGS_PATH) / "_camera_config.yml", "r", encoding="utf-8") as f:
        _camera_config = yaml.load(f.read(), Loader=yaml.FullLoader)

    head_camera_type = args["camera"]["head_camera_type"]
    args["head_camera_h"] = _camera_config[head_camera_type]["h"]
    args["head_camera_w"] = _camera_config[head_camera_type]["w"]

    if len(embodiment_type) == 1:
        args["left_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["right_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["dual_arm_embodied"] = True
    elif len(embodiment_type) == 3:
        args["left_robot_file"] = get_embodiment_file(embodiment_type[0])
        args["right_robot_file"] = get_embodiment_file(embodiment_type[1])
        args["embodiment_dis"] = embodiment_type[2]
        args["dual_arm_embodied"] = False
    else:
        raise "embodiment items should be 1 or 3"

    args["left_embodiment_config"] = get_embodiment_config(args["left_robot_file"])
    args["right_embodiment_config"] = get_embodiment_config(args["right_robot_file"])

    if len(embodiment_type) == 1:
        embodiment_name = str(embodiment_type[0])
    else:
        embodiment_name = str(embodiment_type[0]) + "+" + str(embodiment_type[1])

    save_dir = Path(usr_args["save_root"]) / task_name / policy_name / task_config / ckpt_setting / current_time
    save_dir.mkdir(parents=True, exist_ok=True)

    args["save_dir"] = str(save_dir)

    if args["eval_video_log"]:
        video_dir = save_dir
        camera_config = get_camera_config(args["camera"]["head_camera_type"])
        video_size = str(camera_config["w"]) + "x" + str(camera_config["h"])

    print("============= Config =============\n")
    print("\033[95mMessy Table:\033[0m " + str(args["domain_randomization"]["cluttered_table"]))
    print("\033[95mRandom Background:\033[0m " + str(args["domain_randomization"]["random_background"]))
    if args["domain_randomization"]["random_background"]:
        print(" - Clean Background Rate: " + str(args["domain_randomization"]["clean_background_rate"]))
    print("\033[95mRandom Light:\033[0m " + str(args["domain_randomization"]["random_light"]))
    if args["domain_randomization"]["random_light"]:
        print(" - Crazy Random Light Rate: " + str(args["domain_randomization"]["crazy_random_light_rate"]))
    print("\033[95mRandom Table Height:\033[0m " + str(args["domain_randomization"]["random_table_height"]))
    print("\033[95mRandom Head Camera Distance:\033[0m " + str(args["domain_randomization"]["random_head_camera_dis"]))

    print("\033[94mHead Camera Config:\033[0m " + str(args["camera"]["head_camera_type"]) + ", " +
          str(args["camera"]["collect_head_camera"]))
    print("\033[94mWrist Camera Config:\033[0m " + str(args["camera"]["wrist_camera_type"]) + ", " +
          str(args["camera"]["collect_wrist_camera"]))
    print("\033[94mEmbodiment Config:\033[0m " + embodiment_name)
    print("\n==================================")

    TASK_ENV = class_decorator(args["task_name"])
    args["policy_name"] = policy_name
    usr_args["left_arm_dim"] = len(args["left_embodiment_config"]["arm_joints_name"][0])
    usr_args["right_arm_dim"] = len(args["right_embodiment_config"]["arm_joints_name"][1])

    seed = usr_args["seed"]
    st_seed = 100000 * (1 + seed)

    # =========================================================================
    # infer init (VLA-project-side model, imported lazily after sys.path setup)
    # =========================================================================
    if usr_args["vla_root"] not in sys.path:
        sys.path.append(usr_args["vla_root"])
    from robotwin_infer import RobotWinInference

    model = RobotWinInference(
        config_path=usr_args["config_path"],
        checkpoint_path=usr_args["checkpoint_path"],
        norm_stats_path=usr_args["norm_stats_path"],
        resource_root=usr_args["resource_root"],
        task_cond_dir=usr_args["task_cond_dir"],
    )

    if hasattr(model, "set_task"):
        model.set_task(task_name)

    evaluation_start = perf_counter()
    episodes, skipped = eval_policy(task_name,
                                   TASK_ENV,
                                   args,
                                   model,
                                   st_seed,
                                   test_num=usr_args["test_num"],
                                   video_size=video_size,
                                   video_dir=video_dir,
                                   video_quota_dir=usr_args["video_quota_dir"],
                                   video_fps=usr_args["video_fps"],
                                   status_path=usr_args.get("status_path"),
                                   instruction_type=instruction_type)

    return write_task_result(save_dir / "result.txt", usr_args, current_time, st_seed,
                             episodes, skipped, perf_counter() - evaluation_start)


def write_task_result(path, args, timestamp, start_seed, episodes, skipped, elapsed):
    successful = [episode for episode in episodes if episode["success"]]
    failed = [episode for episode in episodes if not episode["success"]]
    skipped_total = sum(skipped.values())
    with path.open("w", encoding="utf-8") as result:
        result.write(
            f"Timestamp: {timestamp}\n"
            f"Task: {args['task_name']}\n"
            f"Task Config: {args['task_config']}\n"
            f"Checkpoint: {args['checkpoint_path']}\n"
            f"Instruction Type: {args['instruction_type']}\n"
            f"Start Seed: {start_seed}\n\n"
            f"Success Rate: {len(successful) / len(episodes)}\n"
            f"Episodes Requested: {args['test_num']}\n"
            f"Episodes Evaluated: {len(episodes)}\n"
            f"Successful Episodes: {len(successful)}\n"
            f"Failed Episodes: {len(failed)}\n"
            f"Seeds Attempted: {len(episodes) + skipped_total}\n"
            f"Seeds Skipped: {skipped_total}\n"
            f"  Unstable Scene: {skipped['unstable']}\n"
            f"  Expert Error: {skipped['expert_error']}\n"
            f"  Expert Did Not Succeed: {skipped['expert_unsuccessful']}\n"
            f"Evaluation Wall Time Including Expert Screening (s): {elapsed:.3f}\n"
            f"Mean Rollout Wall Time (s): {mean(ep['seconds'] for ep in episodes):.3f}\n"
        )
        for label, group in (("All", episodes), ("Successful", successful), ("Failed", failed)):
            average = f"{mean(ep['steps'] for ep in group):.2f}" if group else "N/A"
            result.write(f"Mean Action Steps ({label}): {average}\n")

        result.write("\nEpisode\tSeed\tOutcome\tAction Steps\tStep Limit\tRollout Wall Time (s)\n")
        for index, episode in enumerate(episodes):
            outcome = "success" if episode["success"] else "failure"
            result.write(
                f"{index}\t{episode['seed']}\t{outcome}\t{episode['steps']}\t"
                f"{episode['step_limit']}\t{episode['seconds']:.3f}\n"
            )
    return len(successful)


def visualize_cameras(obs):
    target_cameras = ['front_camera', 'head_camera']
    images_to_show = []

    if 'observation' not in obs:
        print("\033[91mError: Input dictionary does not contain 'observation' key.\033[0m")
        return

    cam_data = obs['observation']
    for cam_name in target_cameras:
        if cam_name in cam_data and 'rgb' in cam_data[cam_name]:
            img = cam_data[cam_name]['rgb']
            images_to_show.append((cam_name, img))
        else:
            print(f"\033[93mWarning: {cam_name} or its RGB data not found.\033[0m")

    if not images_to_show:
        return

    num_imgs = len(images_to_show)
    fig, axes = plt.subplots(1, num_imgs, figsize=(6 * num_imgs, 5))
    if num_imgs == 1:
        axes = [axes]
    for ax, (name, img) in zip(axes, images_to_show):
        if hasattr(img, 'cpu'):
            img = img.cpu().numpy()
        if hasattr(img, 'numpy'):
            img = img.numpy()
        ax.imshow(img)
        ax.set_title(name, fontsize=12, fontweight='bold')
        ax.axis('off')
    plt.tight_layout()
    plt.show()


def inspect_observation(obs, indent=0):
    prefix = " " * indent
    keys = sorted(obs.keys())
    for key in keys:
        value = obs[key]
        if isinstance(value, dict):
            print(f"{prefix}Key: \033[1m{key}\033[0m | Type: Dict")
            inspect_observation(value, indent + 4)
        elif isinstance(value, np.ndarray):
            if np.issubdtype(value.dtype, np.number):
                min_val = f"{value.min():.4f}"
                max_val = f"{value.max():.4f}"
            else:
                min_val = "N/A"
                max_val = "N/A"
            print(f"{prefix}Key: {key:<20} | Type: np.ndarray | Shape: {str(value.shape):<15} "
                  f"| Min: {min_val:<10} | Max: {max_val:<10} | Dtype: {value.dtype}")
        elif isinstance(value, torch.Tensor):
            if torch.is_floating_point(value) or torch.is_complex(value) or \
               value.dtype in [torch.int8, torch.int16, torch.int32, torch.int64]:
                min_val = f"{value.min().item():.4f}"
                max_val = f"{value.max().item():.4f}"
            else:
                min_val = "N/A"
                max_val = "N/A"
            print(f"{prefix}Key: {key:<20} | Type: torch.Tensor | Shape: {str(list(value.shape)):<15} "
                  f"| Min: {min_val:<10} | Max: {max_val:<10} | Dtype: {value.dtype}")
        elif isinstance(value, list):
            print(f"{prefix}Key: {key:<20} | Type: List (len={len(value)})")
            if len(value) > 0:
                print(f"{prefix}    Element Type: {type(value[0])}")
        else:
            print(f"{prefix}Key: {key:<20} | Type: {type(value).__name__:<10} | Value: {value}")


def save_episode_video(pending_video, video_dir, video_quota_dir, episode_id, seed, success):
    outcome = "success" if success else "failure"
    with (video_quota_dir / ".lock").open("a") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        for index in range(VIDEOS_PER_OUTCOME):
            slot = video_quota_dir / f"{outcome}-{index}.slot"
            if slot.is_file():
                continue
            slot.unlink(missing_ok=True)
            suffix = pending_video.parent.name.removeprefix(".episode-")
            destination = video_dir / f"{outcome}_episode{episode_id}_seed{seed}_{suffix}.mp4"
            # A slot counts only once its target exists, even if a worker is interrupted.
            slot.symlink_to(destination)
            pending_video.rename(destination)
            print(f"[Video] Saved {destination}")
            break


def run_episode(task_env, model, instruction, video_size, video_dir, video_quota_dir, seed,
                video_fps=DEFAULT_VIDEO_FPS):
    recording = TemporaryDirectory(prefix=".episode-", dir=video_dir) if video_dir else nullcontext()
    with recording as temp_dir:
        ffmpeg = None
        if temp_dir is not None:
            pending_video = Path(temp_dir) / "episode.pending"
            ffmpeg = subprocess.Popen(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-f", "rawvideo", "-pixel_format", "rgb24",
                    "-video_size", video_size,
                    "-framerate", str(video_fps),
                    "-i", "-",
                    "-pix_fmt", "yuv420p",
                    "-vcodec", "libx264", "-crf", "23",
                    "-f", "mp4",
                    str(pending_video),
                ],
                stdin=subprocess.PIPE,
            )
            task_env._set_eval_video_ffmpeg(ffmpeg)

        success = False
        try:
            model.reset()
            print("TASK_ENV.step_lim:", task_env.step_lim)
            while task_env.take_action_cnt < task_env.step_lim:
                observation = task_env.get_obs()
                action = model.step(observation, instruction)
                task_env.take_action(action, action_type="qpos")
                if task_env.eval_success:
                    success = True
                    break
        finally:
            if ffmpeg is not None:
                task_env._del_eval_video_ffmpeg()

        if ffmpeg is not None and ffmpeg.returncode == 0 and pending_video.is_file():
            save_episode_video(pending_video, video_dir, video_quota_dir, task_env.test_num, seed, success)
        return success


def write_worker_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(path)


def report_progress(task_name, success, done, target, status_path):
    rate = f"{success / done:.1%}" if done else "pending"
    print(f"[Progress] {task_name} | episodes {done}/{target} | successes {success} | {rate}")
    if status_path is not None:
        write_worker_json(status_path, {"task_name": task_name, "suc": success, "done": done, "target": target})


def eval_policy(task_name,
                TASK_ENV,
                args,
                model,
                st_seed,
                test_num=100,
                video_size=None,
                instruction_type=None,
                video_dir=None,
                video_quota_dir=None,
                video_fps=DEFAULT_VIDEO_FPS,
                status_path=None):
    print(f"\033[34mTask Name: {args['task_name']}\033[0m")

    expert_check = True
    TASK_ENV.suc = 0
    TASK_ENV.test_num = 0

    now_id = 0
    succ_seed = 0
    episodes = []
    skipped = Counter()

    now_seed = st_seed
    clear_cache_freq = args["clear_cache_freq"]
    args["eval_mode"] = True

    while succ_seed < test_num:
        render_freq = args["render_freq"]
        args["render_freq"] = 0

        if expert_check:
            try:
                TASK_ENV.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **args)
                episode_info = TASK_ENV.play_once()
                TASK_ENV.close_env()
            except UnStableError as e:
                skipped["unstable"] += 1
                print(" -------------")
                print("Error: ", e)
                print(" -------------")
                TASK_ENV.close_env()
                now_seed += 1
                args["render_freq"] = render_freq
                continue
            except Exception as e:
                skipped["expert_error"] += 1
                print(" -------------")
                print("Error: ", e)
                print(" -------------")
                TASK_ENV.close_env()
                now_seed += 1
                args["render_freq"] = render_freq
                print("error occurs !")
                continue

        if (not expert_check) or (TASK_ENV.plan_success and TASK_ENV.check_success()):
            succ_seed += 1
        else:
            skipped["expert_unsuccessful"] += 1
            now_seed += 1
            args["render_freq"] = render_freq
            continue

        args["render_freq"] = render_freq

        episode_video_dir = None
        if video_dir is not None:
            retained = sum(slot.is_file() for slot in video_quota_dir.glob("*.slot"))
            if retained < 2 * VIDEOS_PER_OUTCOME:
                episode_video_dir = video_dir
        rollout_args = {**args, "eval_video_save_dir": episode_video_dir}
        TASK_ENV.setup_demo(now_ep_num=now_id, seed=now_seed, is_test=True, **rollout_args)
        episode_info_list = [episode_info["info"]]
        results = generate_episode_descriptions(args["task_name"], episode_info_list, test_num)
        instruction = np.random.choice(results[0][instruction_type])
        print('instruction:', instruction)

        TASK_ENV.set_instruction(instruction=instruction)

        rollout_start = perf_counter()
        succ = run_episode(TASK_ENV, model, instruction, video_size, episode_video_dir,
                           video_quota_dir, now_seed, video_fps=video_fps)
        episodes.append({
            "seed": now_seed,
            "success": succ,
            "steps": TASK_ENV.take_action_cnt,
            "step_limit": TASK_ENV.step_lim,
            "seconds": perf_counter() - rollout_start,
        })

        if succ:
            TASK_ENV.suc += 1
            print("\033[92mSuccess!\033[0m")
        else:
            print("\033[91mFail!\033[0m")

        now_id += 1
        TASK_ENV.close_env(clear_cache=((succ_seed + 1) % clear_cache_freq == 0))

        if TASK_ENV.render_freq:
            TASK_ENV.viewer.close()

        TASK_ENV.test_num += 1
        report_progress(task_name, TASK_ENV.suc, TASK_ENV.test_num, test_num, status_path)

        print(
            f"\033[93m{task_name}\033[0m | \033[94m{args['policy_name']}\033[0m | "
            f"\033[92m{args['task_config']}\033[0m | \033[91m{args['ckpt_setting']}\033[0m\n"
            f"Success rate: \033[96m{TASK_ENV.suc}/{TASK_ENV.test_num}\033[0m => "
            f"\033[95m{round(TASK_ENV.suc/TASK_ENV.test_num*100, 1)}%\033[0m, "
            f"current seed: \033[90m{now_seed}\033[0m\n"
        )
        now_seed += 1

    return episodes, skipped


def parse_args_and_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task_names", type=str, nargs="+", required=True,
                        help="tasks to evaluate sequentially in this process")
    parser.add_argument("--instruction_type", type=str, default='unseen')   # unseen / seen
    parser.add_argument("--task_config", type=str, default='demo_clean')    # demo_clean / demo_randomized
    parser.add_argument("--disable_rt_denoiser", action="store_true",
                        help="disable RoboTwin's OIDN denoiser, keeping ray-traced camera rendering")

    parser.add_argument("--checkpoint_path", help="path to an existing action-model checkpoint")
    parser.add_argument("--ckpt_setting", type=str)
    parser.add_argument("--checkpoint_ep", type=str)
    parser.add_argument("--model_base_path", help="base for legacy checkpoints and config files")
    parser.add_argument("--norm_stats_path", type=str, default='utils/stat-500-all.json')
    parser.add_argument("--config_path", help="model config (defaults to config.yaml beside the checkpoint)")
    parser.add_argument("--task_cond_dir", help="override the task condition directory in the model config")

    parser.add_argument("--vla_root", type=str, default=str(bridge_root),
                        help="VLA project root (used to import robotwin_infer)")
    parser.add_argument("--save_root", type=str,
                        help="eval output root (defaults to eval_result in the VLA project)")
    parser.add_argument("--result_json", type=str, default=None,
                        help="absolute path of the machine-readable result output")
    parser.add_argument("--video_quota_dir", type=Path,
                        help="temporary directory for workers to share video quota")
    parser.add_argument("--video_fps", type=float, default=DEFAULT_VIDEO_FPS,
                        help="FPS of saved videos (default: %(default)s)")

    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--test_num", type=int, default=50,
                        help="Number of test episodes per task")

    args = parser.parse_args()
    if args.test_num < 1:
        parser.error("--test_num must be a positive integer")
    if not isfinite(args.video_fps) or args.video_fps <= 0:
        parser.error("--video_fps must be a finite positive number")
    vla_root = Path(launch_root, args.vla_root)
    model_base = Path(launch_root, args.model_base_path) if args.model_base_path else vla_root

    direct_checkpoint = args.checkpoint_path is not None
    if direct_checkpoint:
        checkpoint = launch_root / Path(args.checkpoint_path).expanduser()
        args.ckpt_setting = args.ckpt_setting or f"{checkpoint.parent.name}_{checkpoint.stem}"
    else:
        if not args.ckpt_setting or not args.checkpoint_ep:
            parser.error("provide --checkpoint_path or both --ckpt_setting and --checkpoint_ep")
        checkpoint = model_base / "checkpoints_vla" / args.ckpt_setting / f"checkpoint_epoch_{args.checkpoint_ep}.pt"
    if not checkpoint.is_file():
        parser.error(f"checkpoint not found: {checkpoint}")

    saved_config = checkpoint.with_name("config.yaml")
    if direct_checkpoint and args.config_path:
        config = model_base / args.config_path
    elif saved_config.is_file():
        config = saved_config
    else:
        config = model_base / (args.config_path or "configs/robotwin_all.yaml")
    args.checkpoint_path = str(checkpoint)
    args.config_path = str(config)
    args.norm_stats_path = str(model_base / args.norm_stats_path)
    args.vla_root = str(vla_root)
    args.resource_root = str(vla_root) if direct_checkpoint else None
    if args.task_cond_dir:
        args.task_cond_dir = str(vla_root / args.task_cond_dir)
    args.save_root = str(launch_root / args.save_root if args.save_root else vla_root / "eval_result")
    if args.result_json:
        args.result_json = str(launch_root / args.result_json)
    if args.video_quota_dir is not None:
        args.video_quota_dir = launch_root / args.video_quota_dir
    return vars(args)


if __name__ == "__main__":
    usr_args = parse_args_and_config()
    result_path = Path(usr_args["result_json"]) if usr_args.get("result_json") else None
    if result_path is not None:
        usr_args["status_path"] = result_path.with_name(f"{result_path.stem}_status.json")
    if usr_args["video_quota_dir"] is None:
        video_quota = TemporaryDirectory(prefix="lilawam-video-quota-")
        usr_args["video_quota_dir"] = Path(video_quota.name)
    if usr_args["disable_rt_denoiser"]:
        disable_oidn()
    render_package = "scripts" if (robotwin_root / "scripts" / "test_render.py").is_file() else "script"
    importlib.import_module(f"{render_package}.test_render").Sapien_TEST()

    results = []
    for t_name in usr_args["task_names"]:
        print(f"\n{'='*20} Start: {t_name} {'='*20}")
        usr_args["task_name"] = t_name
        suc_num = main(usr_args)
        results.append({
            "task_name": t_name,
            "success": suc_num,
            "test_num": usr_args["test_num"],
            "success_rate": suc_num / usr_args["test_num"],
        })
        if result_path is not None:
            write_worker_json(result_path, {"results": results})
            usr_args["status_path"].unlink(missing_ok=True)
        # release CUDA cache between tasks to lower the peak memory of this
        # long-running process
        del usr_args["task_name"]
        torch.cuda.empty_cache()

    print("\n" + "=" * 50)
    for r in results:
        print(f" - {r['task_name']}: {r['success']}/{r['test_num']} ({r['success_rate']*100:.1f}%)")
    total_suc = sum(r["success"] for r in results)
    total_tests = sum(r["test_num"] for r in results)
    if total_tests > 0:
        print(f"\n>>> Worker Avg Success Rate: {total_suc}/{total_tests} "
              f"({total_suc/total_tests*100:.2f}%) <<<")
    print("=" * 50 + "\n")
