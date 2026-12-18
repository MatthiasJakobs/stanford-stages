'''Export the original checkpoints and GPflow models as portable NumPy arrays.'''
from pathlib import Path

import numpy as np
import tensorflow as tf

from inf_config import AppConfig
from inf_gp import convert_gp
from inf_network import convert_checkpoint


def main():
    root = Path('ml')
    target = root / 'modern'
    for name in AppConfig().models_used:
        checkpoint = tf.train.latest_checkpoint(str(root / 'ac' / name))
        if checkpoint is None:
            raise FileNotFoundError(root / 'ac' / name)
        (target / 'ac').mkdir(parents=True, exist_ok=True)
        np.savez(target / 'ac' / f'{name}.npz', **convert_checkpoint(checkpoint))
        gp_dir = target / 'gp' / name
        gp_dir.mkdir(parents=True, exist_ok=True)
        for fold in range(1, 6):
            stem = f'{name}_fold{fold:02}'
            np.savez(gp_dir / f'{stem}.npz', **convert_gp(root / 'gp' / name / f'{stem}.gpm'))
        print(f'Converted {name} and five GP folds', flush=True)


if __name__ == '__main__':
    main()
