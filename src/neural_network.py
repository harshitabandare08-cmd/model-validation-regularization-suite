import numpy as np

class SimpleNeuralNetwork:
    def __init__(self, input_size, hidden_size=64, output_size=10,
                 dropout_rate=0.0, l2_strength=0.0, learning_rate=0.03, seed=42):
        if not 0 <= dropout_rate < 1:
            raise ValueError("dropout_rate must be in [0, 1).")
        if l2_strength < 0:
            raise ValueError("l2_strength cannot be negative.")
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2/input_size), (input_size, hidden_size))
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = rng.normal(0, np.sqrt(2/hidden_size), (hidden_size, output_size))
        self.b2 = np.zeros((1, output_size))
        self.dropout_rate, self.l2_strength = dropout_rate, l2_strength
        self.learning_rate = learning_rate

    @staticmethod
    def softmax(z):
        z = z - np.max(z, axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def forward(self, X, training=False, rng=None):
        z1 = X @ self.W1 + self.b1
        a1 = np.maximum(0, z1)
        mask = None
        if training and self.dropout_rate:
            mask = (rng.random(a1.shape) >= self.dropout_rate).astype(float)
            a1 *= mask / (1 - self.dropout_rate)
        return z1, a1, mask, self.softmax(a1 @ self.W2 + self.b2)

    def loss(self, X, y):
        p = self.forward(X)[3]
        ce = -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean()
        penalty = self.l2_strength / 2 * ((self.W1**2).sum() + (self.W2**2).sum())
        return float(ce + penalty)

    def predict_proba(self, X):
        return self.forward(X)[3]

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    def train_epoch(self, X, y, batch_size=64, seed=42):
        rng = np.random.default_rng(seed)
        for start in range(0, len(X), batch_size):
            ids = rng.permutation(len(X))[start:start+batch_size]
            xb, yb = X[ids], y[ids]
            z1, a1, mask, p = self.forward(xb, True, rng)
            dz2 = p.copy()
            dz2[np.arange(len(yb)), yb] -= 1
            dz2 /= len(yb)
            dW2 = a1.T @ dz2 + self.l2_strength*self.W2
            db2 = dz2.sum(axis=0, keepdims=True)
            da1 = dz2 @ self.W2.T
            if mask is not None:
                da1 *= mask / (1-self.dropout_rate)
            dz1 = da1 * (z1 > 0)
            dW1 = xb.T @ dz1 + self.l2_strength*self.W1
            db1 = dz1.sum(axis=0, keepdims=True)
            self.W2 -= self.learning_rate*dW2
            self.b2 -= self.learning_rate*db2
            self.W1 -= self.learning_rate*dW1
            self.b1 -= self.learning_rate*db1

    def get_weights(self):
        return [x.copy() for x in (self.W1, self.b1, self.W2, self.b2)]

    def set_weights(self, weights):
        self.W1, self.b1, self.W2, self.b2 = [x.copy() for x in weights]
