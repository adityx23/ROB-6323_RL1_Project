"""Write three-view videos directly from the ACT HDF5 camera frames."""

import argparse
import json
from pathlib import Path

import cv2
import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', default='act_hdf5_aligned', choices=('act_hdf5_aligned', 'puck_launch_act_v1'))
    args = parser.parse_args()
    folder = ROOT / 'datasets' / args.dataset
    manifest = json.loads((folder / 'act_dataset.json').read_text(encoding='utf-8'))
    output = folder / 'videos'
    output.mkdir(exist_ok=True)
    for episode in manifest['episode_order']:
        with h5py.File(folder / episode['file'], 'r') as data:
            images = data['observations/images']
            times = data['observations/timestamp_s'][:]
            fps = float(1 / np.median(np.diff(times))) if len(times) > 1 else 12.5
            height, width = images['front'].shape[1:3]
            path = output / (episode['source'] + '_three_views.mp4')
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width * 3, height))
            if not writer.isOpened():
                raise RuntimeError(f'Cannot open video writer for {path}')
            try:
                for index in range(len(times)):
                    rgb = np.concatenate([images[camera][index] for camera in ('front', 'side', 'wrist')], axis=1)
                    writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            finally:
                writer.release()
        print(path.relative_to(ROOT))


if __name__ == '__main__':
    main()
