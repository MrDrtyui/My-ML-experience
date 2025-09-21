import numpy as np


class LinearRegression():
    def __init__(self, n_inputs, n_neurons):
        self.w = np.random.randn(n_inputs, n_neurons)
        self.b = np.zeros((1, n_neurons))

    def predict(self, X):
        self.X = X
        y_pred = self.X @ self.w + self.b
        return y_pred


def main():
    linear = LinearRegression(2, 1)

    X = np.array([[1, 2], [3, 4]])

    print(linear.predict(X))


if __name__ == "__main__":
    main()
