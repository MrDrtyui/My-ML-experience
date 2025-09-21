import numpy as np

# ===== СЕТЬ =====


class Layer:
    def __init__(self, n_inputs, n_neurons):
        self.weights = np.random.randn(n_inputs, n_neurons)
        self.bias = np.zeros((1, n_neurons))

    def forward(self, X):
        self.X = X                      # запомним входы для обратного прохода
        self.z = X @ self.weights + self.bias
        self.a = np.maximum(0, self.z)   # ReLU
        return self.a

    def backward(self, dA, lr):
        # dA — градиент от следующего слоя
        dZ = dA * (self.z > 0)  # производная ReLU
        dW = self.X.T @ dZ
        db = np.sum(dZ, axis=0, keepdims=True)
        dX = dZ @ self.weights.T
        # обновляем веса
        self.weights -= lr * dW
        self.bias -= lr * db
        return dX


class SimpleMLP:
    def __init__(self):
        self.hidden = Layer(2, 10000)
        self.W_out = np.random.randn(10000, 1)
        self.b_out = np.zeros((1, 1))

    def forward(self, X):
        self.a_h = self.hidden.forward(X)
        self.z_out = self.a_h @ self.W_out + self.b_out
        self.a_out = 1 / (1 + np.exp(-self.z_out))  # сигмоида
        return self.a_out

    def backward(self, X, y, lr):
        # производная ошибки по выходу (binary cross-entropy)
        m = y.shape[0]
        dZ_out = (self.a_out - y) / m
        dW_out = self.a_h.T @ dZ_out
        db_out = np.sum(dZ_out, axis=0, keepdims=True)

        # шаг обновления для выходного слоя
        self.W_out -= lr * dW_out
        self.b_out -= lr * db_out

        # обратный проход в скрытый слой
        dA_h = dZ_out @ self.W_out.T
        self.hidden.backward(dA_h, lr)


# ===== ОБУЧЕНИЕ =====
def main():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1], [1, 0]], dtype=float)
    y = np.array([[0], [1], [1], [0], [1]], dtype=float)

    net = SimpleMLP()
    lr = 0.2   # скорость обучения

    for epoch in range(500000):
        out = net.forward(X)
        loss = -np.mean(y*np.log(out+1e-8) + (1-y)*np.log(1-out+1e-8))
        net.backward(X, y, lr)

        if epoch % 10000 == 0:
            print(f"Эпоха {epoch}, loss = {loss:.4f}")

    # Финальные результаты
    print("\nПредсказания после обучения:")
    print(net.forward(X))


if __name__ == "__main__":
    main()
