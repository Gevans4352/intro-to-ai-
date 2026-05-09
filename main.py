import numpy as np
import cv2
import matplotlib.pyplot as plt

# ---------- DATA GENERATION ----------
def create_data(samples=200):
    X = []
    y = []

    for i in range(samples):
        img = np.random.rand(10, 10)

        # label: 1 if bright image, 0 if dark
        label = 1 if img.mean() > 0.5 else 0

        X.append(img.flatten())
        y.append(label)

    return np.array(X), np.array(y)


# ---------- SIMPLE MODEL ----------
class SimpleModel:
    def __init__(self):
        self.weights = np.random.randn(100)
        self.bias = 0

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def predict(self, X):
        z = np.dot(X, self.weights) + self.bias
        return self.sigmoid(z)

    def train(self, X, y, lr=0.1, epochs=10):
        for epoch in range(epochs):
            for i in range(len(X)):
                pred = self.predict(X[i])

                error = pred - y[i]

                # gradient update (basic learning)
                self.weights -= lr * error * X[i]
                self.bias -= lr * error

            print(f"Epoch {epoch+1} done")


# ---------- RUN ----------
X, y = create_data()

model = SimpleModel()
model.train(X, y)

# test
test_img = np.random.rand(10, 10).flatten()
print("Prediction:", model.predict(test_img))