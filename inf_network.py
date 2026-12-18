from pathlib import Path

import numpy as np
import tensorflow as tf


def convert_checkpoint(checkpoint):
    reader = tf.train.load_checkpoint(checkpoint)
    converted = {}
    for modality in ('eeg', 'eog', 'emg'):
        for i in range(1, 6):
            name = f'conv{i}{modality}'
            prefix = f'{name}/{name}'
            moments = f'{prefix}/{name}/moments'
            converted[f'{name}/weights'] = reader.get_tensor(f'{name}/weights')[0]
            converted[f'{name}/bias'] = reader.get_tensor(f'{name}/biases')
            converted[f'{name}/beta'] = reader.get_tensor(f'{prefix}/beta')
            converted[f'{name}/gamma'] = reader.get_tensor(f'{prefix}/gamma')
            converted[f'{name}/mean'] = reader.get_tensor(f'{moments}/Squeeze/ExponentialMovingAverage')
            converted[f'{name}/variance'] = reader.get_tensor(f'{moments}/Squeeze_1/ExponentialMovingAverage')

    # BasicLSTMCell stores gates in i,j,f,o order, Keras uses i,f,c,o.
    kernel = reader.get_tensor('hidden_hidden/rnn/basic_lstm_cell/kernel')
    bias = reader.get_tensor('hidden_hidden/rnn/basic_lstm_cell/bias')
    hidden = bias.size // 4
    order = np.concatenate([np.arange(i * hidden, (i + 1) * hidden) for i in (0, 2, 1, 3)])
    kernel = kernel[:, order]
    bias = bias[order]
    bias[hidden:2 * hidden] += 1.0
    converted['lstm/kernel'] = kernel[:-hidden]
    converted['lstm/recurrent_kernel'] = kernel[-hidden:]
    converted['lstm/bias'] = bias
    converted['output/weights'] = reader.get_tensor('hidden_output/weights')
    converted['output/bias'] = reader.get_tensor('hidden_output/biases')
    return converted


class SCModel:
    def __init__(self, config):
        self.config = config
        model_dir = Path(config.hypnodensity_model_dir)
        converted_path = model_dir.parent.parent / 'modern' / 'ac' / f'{model_dir.name}.npz'
        if converted_path.is_file():
            with np.load(converted_path) as data:
                weights = dict(data)
        else:
            checkpoint = tf.train.latest_checkpoint(str(model_dir))
            if checkpoint is None:
                raise FileNotFoundError(model_dir)
            weights = convert_checkpoint(checkpoint)

        self.convolutions = {}
        for modality in ('eeg', 'eog', 'emg'):
            layers = []
            for i in range(1, 6):
                name = f'conv{i}{modality}'
                layers.append(tuple(tf.constant(weights[f'{name}/{key}']) for key in (
                    'weights', 'bias', 'beta', 'gamma', 'mean', 'variance')))
            self.convolutions[modality] = layers

        self.lstm = tf.keras.layers.LSTM(config.num_hidden, return_sequences=True, unit_forget_bias=False)
        self.lstm.build((None, None, weights['lstm/kernel'].shape[0]))
        self.lstm.set_weights([weights['lstm/kernel'], weights['lstm/recurrent_kernel'], weights['lstm/bias']])
        self.output_weights = tf.constant(weights['output/weights'])
        self.output_bias = tf.constant(weights['output/bias'])

    @tf.function(reduce_retracing=True)
    def encode(self, inputs):
        # Legacy Conv3D filters have depth one: epochs are independent.
        # Flattening epochs into the batch allows Metal Conv2D kernels.
        results = []
        for modality, start, end, channels, lags, strides in (
            ('eeg', 0, 400, 2, 200, ((3, 2), (2, 1))),
            ('eog', 400, 1600, 3, 400, ((4, 2), (2, 1))),
            ('emg', 1600, 1640, 1, 40, ((2, 2), (2, 1))),
        ):
            x = tf.reshape(inputs[:, :, start:end], [-1, self.config.segsize, channels, lags])
            x = tf.transpose(x, [0, 3, 1, 2])
            for i, (weights, bias, beta, gamma, mean, variance) in enumerate(self.convolutions[modality]):
                stride = strides[i] if i < 2 else (1, 1)
                x = tf.nn.conv2d(x, weights, [1, *stride, 1], padding='SAME')
                x = tf.nn.bias_add(x, bias)
                x = tf.nn.relu(tf.nn.batch_normalization(x, mean, variance, beta, gamma, 1e-3))
                if i == 0:
                    x = tf.nn.max_pool2d(x, 3, 2, padding='SAME')
                elif i == 2:
                    x = tf.nn.max_pool2d(x, 2, 2, padding='SAME')
            results.append(tf.reduce_mean(tf.reduce_mean(x, axis=1), axis=1))
        return tf.concat(results, axis=1)

    def logits(self, inputs, epochs_per_batch=64):
        # Bound intermediate GPU memory while preserving the original LSTM sequence.
        step = epochs_per_batch * self.config.segsize
        encoded = [self.encode(tf.convert_to_tensor(inputs[:, i:i + step], dtype=tf.float32))
                   for i in range(0, inputs.shape[1], step)]
        sequence = tf.expand_dims(tf.concat(encoded, axis=0), axis=0)
        hidden = self.lstm(sequence, training=False)
        return (tf.matmul(hidden[0], self.output_weights) + self.output_bias).numpy()
