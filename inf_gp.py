from pathlib import Path

import h5py
import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.spatial.distance import cdist


def _data(record):
    return record['__data__']['__data__']


def _value(record):
    return _data(record)['_value']


def convert_gp(filename):
    # GPflow 1 saved constrained parameter values in HDF5 compound records.
    with h5py.File(filename, 'r') as file:
        model = file['data'][()]
    data = _data(model)
    if (model['__class__'] != b'SVGP' or data['kern']['__class__'] != b'RBF'
            or data['mean_function']['__class__'] != b'Zero'
            or data['likelihood']['__class__'] != b'Gaussian'):
        raise ValueError(f'Unsupported Gaussian process: {filename}')
    kernel = _data(data['kern'])
    return {
        'variance': _value(kernel['variance']),
        'lengthscales': _value(kernel['lengthscales']),
        'noise': _value(_data(data['likelihood'])['variance']),
        'z': _value(_data(data['feature'])['Z']),
        'q_mu': _value(data['q_mu']),
        'q_sqrt': _value(data['q_sqrt']),
        'whiten': data['whiten'],
        'q_diag': data['q_diag'],
    }


def predict_y(filename, x):
    path = Path(filename)
    converted = path.parent.parent.parent / 'modern' / 'gp' / path.parent.name / (path.stem + '.npz')
    if converted.is_file():
        with np.load(converted) as file:
            data = dict(file)
    else:
        data = convert_gp(filename)
    variance = data['variance']
    noise = data['noise']
    z = data['z'] / data['lengthscales']
    x = np.asarray(x, dtype=np.float64) / data['lengthscales']
    q_mu = data['q_mu']
    q_sqrt = data['q_sqrt']

    # Sparse variational GP posterior, GPflow 1's default jitter is 1e-6.
    kuu = variance * np.exp(-0.5 * cdist(z, z, 'sqeuclidean'))
    kuu.flat[::len(z) + 1] += 1e-6
    kuf = variance * np.exp(-0.5 * cdist(z, x, 'sqeuclidean'))
    lower = cholesky(kuu, lower=True)
    a = solve_triangular(lower, kuf, lower=True)
    conditional_variance = variance - np.sum(a * a, axis=0)
    if not data['whiten']:
        a = solve_triangular(lower.T, a, lower=False)
    mean = a.T @ q_mu
    if data['q_diag']:
        projected = q_sqrt.T[:, :, None] * a[None, :, :]
    else:
        projected = np.tril(q_sqrt).transpose(0, 2, 1) @ a
    var = conditional_variance[:, None] + np.sum(projected ** 2, axis=1).T + noise
    return mean, var
