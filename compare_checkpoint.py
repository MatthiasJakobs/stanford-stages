'''Compare converted inference with the original checkpoint operations on CPU.'''
import numpy as np
import tensorflow as tf
from inf_config import ACConfig
from inf_network import SCModel


def reference(model, inputs):
    cfg = model.config
    reader = tf.train.load_checkpoint(tf.train.latest_checkpoint(cfg.hypnodensity_model_dir))
    outputs = []
    with tf.device('/CPU:0'):
        for modality, start, end, channels, lags, strides in (
            ('eeg', 0, 400, 2, 200, ((3, 2), (2, 1))),
            ('eog', 400, 1600, 3, 400, ((4, 2), (2, 1))),
            ('emg', 1600, 1640, 1, 40, ((2, 2), (2, 1))),
        ):
            x = tf.reshape(inputs[:, :, start:end], [1, -1, cfg.segsize, channels, lags])
            x = tf.transpose(x, [0, 1, 4, 2, 3])
            for i in range(5):
                name = f'conv{i + 1}{modality}'
                prefix = f'{name}/{name}'
                moments = f'{prefix}/{name}/moments'
                stride = strides[i] if i < 2 else (1, 1)
                x = tf.nn.conv3d(x, reader.get_tensor(f'{name}/weights'), [1, 1, *stride, 1], 'SAME')
                x = tf.nn.bias_add(x, reader.get_tensor(f'{name}/biases'))
                x = tf.nn.relu(tf.nn.batch_normalization(
                    x, reader.get_tensor(f'{moments}/Squeeze/ExponentialMovingAverage'),
                    reader.get_tensor(f'{moments}/Squeeze_1/ExponentialMovingAverage'),
                    reader.get_tensor(f'{prefix}/beta'), reader.get_tensor(f'{prefix}/gamma'), 1e-3))
                if i in (0, 2):
                    k = 3 if i == 0 else 2
                    x = tf.nn.max_pool3d(x, [1, 1, k, k, 1], [1, 1, 2, 2, 1], 'SAME')
            outputs.append(tf.reduce_mean(tf.reduce_mean(x, 2), 2))
        sequence = tf.concat(outputs, 2)[0]
        state = tf.zeros([1, cfg.num_hidden])
        hidden = tf.zeros_like(state)
        kernel = reader.get_tensor('hidden_hidden/rnn/basic_lstm_cell/kernel')
        bias = reader.get_tensor('hidden_hidden/rnn/basic_lstm_cell/bias')
        logits = []
        for frame in sequence:
            i, j, f, o = tf.split(tf.concat([frame[None, :], hidden], 1) @ kernel + bias, 4, 1)
            state = state * tf.sigmoid(f + 1) + tf.sigmoid(i) * tf.tanh(j)
            hidden = tf.tanh(state) * tf.sigmoid(o)
            logits.append(hidden @ reader.get_tensor('hidden_output/weights') + reader.get_tensor('hidden_output/biases'))
        return tf.concat(logits, 0).numpy()


if __name__ == '__main__':
    inputs = np.random.default_rng(42).normal(size=(1, 180, 1640)).astype(np.float32)
    for i in range(1, 17):
        model = SCModel(ACConfig(model_name=f'ac_rh_ls_lstm_{i:02}', root_model_dir='ml'))
        actual = model.logits(inputs)
        expected = reference(model, inputs)
        np.testing.assert_allclose(actual, expected, atol=2e-4, rtol=2e-4)
        print(f'Model {i:02}: max logit error {np.max(np.abs(actual - expected)):.6g}', flush=True)
