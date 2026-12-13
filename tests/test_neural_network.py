import unittest
import numpy as np
from src.neural_network import SimpleNeuralNetwork

class NetworkTests(unittest.TestCase):
    def setUp(self):
        self.X = np.array([[.1,.2],[.3,.4],[.8,.2],[.9,.7]])
        self.y = np.array([0,0,1,1])

    def test_prediction_shape(self):
        model = SimpleNeuralNetwork(2, 5, 2)
        self.assertEqual(model.predict(self.X).shape, (4,))

    def test_probabilities_sum_to_one(self):
        model = SimpleNeuralNetwork(2, 5, 2)
        self.assertTrue(np.allclose(model.predict_proba(self.X).sum(axis=1), 1))

    def test_training_reduces_loss(self):
        model = SimpleNeuralNetwork(2, 8, 2, learning_rate=.1)
        before = model.loss(self.X, self.y)
        for i in range(30):
            model.train_epoch(self.X, self.y, batch_size=4, seed=i)
        self.assertLess(model.loss(self.X, self.y), before)

    def test_invalid_dropout(self):
        with self.assertRaises(ValueError):
            SimpleNeuralNetwork(2, dropout_rate=1)

if __name__ == "__main__":
    unittest.main()
