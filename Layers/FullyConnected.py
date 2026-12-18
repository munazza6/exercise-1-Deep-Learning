import numpy as np
from Layers.Base import BaseLayer

class FullyConnected(BaseLayer):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.trainable = True

        self.weights = np.random.rand(input_size + 1, output_size)

        self._optimizer = None
        self._gradient_weights = None
        self.input_tensor = None

    def forward(self, input_tensor):
        self.input_tensor = np.concatenate(
            (input_tensor, np.ones((input_tensor.shape[0], 1))),
            axis=1
        )

        return np.dot(self.input_tensor, self.weights)

    def backward(self, error_tensor):
        self._gradient_weights = np.dot(
            self.input_tensor.T,
            error_tensor
        )

        error_previous = np.dot(
            error_tensor,
            self.weights[:-1, :].T
        )

        if self.optimizer is not None:
            self.weights = self.optimizer.calculate_update(
                self.weights,
                self.gradient_weights
            )

        return error_previous

    @property
    def optimizer(self):
        return self._optimizer

    @optimizer.setter
    def optimizer(self, optimizer):
        self._optimizer = optimizer

    @property
    def gradient_weights(self):
        return self._gradient_weights
