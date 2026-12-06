"""Generate synthetic .npy demonstration inputs (no patient data)."""

from pathlib import Path

import numpy as np
from scipy.ndimage import rotate


def main(output_dir: Path = Path('.')) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    before = np.zeros((24, 24, 24), dtype=np.uint8)
    before[2:6, 2:6, 2:6] = 1
    before[11:22, 11:22, 11:22] = 1
    good = before.copy()
    bad = rotate(before.astype(np.float64), 19.0, axes=(1, 2),
                 order=1, reshape=False, mode='constant', cval=0)
    for name, array in [('example_before.npy', before),
                        ('example_after_good.npy', good),
                        ('example_after_bad.npy', bad)]:
        np.save(output_dir / name, array, allow_pickle=False)
        print(f'{name}: shape={array.shape}, dtype={array.dtype}')


if __name__ == '__main__':
    main()
