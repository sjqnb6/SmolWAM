"""Terminal rollout progress and video capture for standalone LIBERO evaluation."""

from contextlib import contextmanager
import shutil
import subprocess
import sys

import cv2
import numpy as np
from tqdm import tqdm


def encode_browser_video(source, output):
    """Convert a completed recording to HTML video-compatible H.264 in MP4."""
    subprocess.run([
        'ffmpeg', '-nostdin', '-loglevel', 'error', '-y', '-i', str(source),
        '-an', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-c:v', 'libx264',
        '-preset', 'veryfast', '-crf', '20', '-threads', '2', '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart', str(output),
    ], check=True)


class LocalRollouts:
    def __init__(self, output_dir, videos_per_outcome):
        if videos_per_outcome and shutil.which('ffmpeg') is None:
            raise RuntimeError('Install FFmpeg with libx264 to save videos, or set --videos-per-outcome 0.')
        self.videos_dir = output_dir / 'videos'
        self.videos_dir.mkdir(exist_ok=True)
        self.pending = output_dir / '.rollout-in-progress.mp4'
        self.encoded = output_dir / '.rollout-encoded.mp4'
        self.limit = videos_per_outcome
        self.saved = {}

    @contextmanager
    def episode(self, suite, task_id, episode, episodes, max_steps):
        counts = self.saved.setdefault((suite, task_id), {'success': 0, 'failure': 0})
        with tqdm(total=max_steps, desc=f'{suite} task {task_id} episode {episode}/{episodes}',
                  unit='step', dynamic_ncols=True, file=sys.stderr, disable=None) as progress:
            camera_keys = ('agentview_image', 'robot0_eye_in_hand_image')
            writer = None

            def update(obs, step):
                nonlocal writer
                progress.update(step - progress.n)
                if min(counts.values()) >= self.limit:
                    return
                rgb = np.concatenate([obs[key][::-1, ::-1] for key in camera_keys], axis=1)
                frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                height, width = frame.shape[:2]
                if height % 2 or width % 2:
                    frame = cv2.copyMakeBorder(frame, 0, height % 2, 0, width % 2, cv2.BORDER_CONSTANT)
                if writer is None:
                    height, width = frame.shape[:2]
                    writer = cv2.VideoWriter(str(self.pending), cv2.VideoWriter_fourcc(*'mp4v'),
                                             20, (width, height))
                    if not writer.isOpened():
                        raise RuntimeError(f'Could not open video writer: {self.pending}')
                writer.write(frame)

            def finish(success):
                nonlocal writer
                outcome = 'success' if success else 'failure'
                progress.set_postfix_str(outcome)
                if writer is not None:
                    writer.release()
                    writer = None
                    if counts[outcome] < self.limit:
                        folder = self.videos_dir / suite / f'task_{task_id:02d}'
                        folder.mkdir(parents=True, exist_ok=True)
                        destination = folder / f'episode_{episode:03d}_{outcome}.mp4'
                        try:
                            encode_browser_video(self.pending, self.encoded)
                            self.encoded.replace(destination)
                        except (OSError, subprocess.CalledProcessError) as exc:
                            print(f'Could not export video {destination}: {exc}', file=sys.stderr, flush=True)
                        else:
                            counts[outcome] += 1

            try:
                yield update, finish
            finally:
                if writer is not None:
                    writer.release()
                self.pending.unlink(missing_ok=True)
                self.encoded.unlink(missing_ok=True)
