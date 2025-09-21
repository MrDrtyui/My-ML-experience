import numpy as np
import matplotlib.pyplot as plt


class NeuroNetwork:
    def __init__(self, input_l_size, output_l_size, hidden_layers_count=1, learning_rate=0.5):
        self.activate_func = NeuroNetwork.sigmoid
        self.derivate_func = NeuroNetwork.sigmoid_derivative
        self.learning_rate = learning_rate
        self.selected_layer = None
        self.l_count = hidden_layers_count + 2
        hidden_l_size = min(input_l_size * 2 - 1,
                            np.ceil(input_l_size * 2 / 3 + output_l_size))
        self.layers = [self.add_layer(i, input_l_size, output_l_size, hidden_l_size)
                       for i in range(self.l_count)]
        self.selected_layer = None
        self.weight_history = []

    def add_layer(self, i, in_size, out_size, hl_size):
        count = i + 1
        if count == 1:
            self.selected_layer = Layer(in_size, None, self)
        elif 1 < count < self.l_count:
            self.selected_layer = Layer(hl_size, self.selected_layer, self)
        else:
            self.selected_layer = Layer(out_size, self.selected_layer, self)
        return self.selected_layer

    def train(self, dataset, iters=1000):
        print(f'\nTRAINING STARTED({iters} iterations)...')
        for _ in range(iters):
            self.trainonce(dataset)
            self.weight_history.append(self.get_all_weights())
        print(f'\nTRAINING COMPLETED!\n')

    def trainonce(self, dataset):
        for case in dataset:
            inputs, target = case
            self.set_input_data(inputs)
            output_values = self.get_prediction()
            for i, neuron in enumerate(self.layers[-1].neurons):
                neuron.set_error(output_values[i] - target)

    def set_input_data(self, val_list):
        self.layers[0].set_input_data(val_list)

    def get_prediction(self):
        output_layer = self.layers[-1]
        return [neuron.get_value() for neuron in output_layer.neurons]

    def test(self, data, op_name):
        print('\nTESTING DATA:')
        for inputs in data:
            self.set_input_data(inputs)
            res = self.get_prediction()
            print(f'{inputs} {op_name} ~ {res[0]:.3f}')

    def get_all_weights(self):
        all_w = []
        for layer in self.layers[1:]:
            for neuron in layer.neurons:
                all_w.extend([inp.weight for inp in neuron.inputs])
        return all_w

    @staticmethod
    def sigmoid(x):
        return 1 / (1 + np.exp(-x))

    @staticmethod
    def sigmoid_derivative(x):
        s = NeuroNetwork.sigmoid(x)
        return s * (1 - s)


class Layer:
    def __init__(self, layer_size, prev_layer, parent_network):
        self.prev_layer = prev_layer
        self.network = parent_network
        self.neurons = [Neuron(self, prev_layer) for _ in range(layer_size)]

    def set_input_data(self, val_list):
        for i, val in enumerate(val_list):
            self.neurons[i].set_value(val)


class Neuron:
    def __init__(self, layer: Layer, previous_layer: Layer):
        self.value = 0
        self._layer = layer
        if previous_layer:
            self.inputs = [Input(prev_neuron, np.random.rand())
                           for prev_neuron in previous_layer.neurons]
        else:
            self.inputs = []

    def set_value(self, val):
        self.value = val

    def get_value(self):
        if not self.is_no_inputs():
            self.value = self._layer.network.activate_func(
                self.get_input_sum())
        return self.value

    def is_no_inputs(self):
        return not self.inputs

    def get_input_sum(self):
        return sum(inp.prev_neuron.get_value() * inp.weight for inp in self.inputs)

    def set_error(self, error):
        if self.is_no_inputs():
            return
        delta = error * self._layer.network.derivate_func(self.get_input_sum())
        for inp in self.inputs:
            inp.weight -= self._layer.network.learning_rate * \
                delta * inp.prev_neuron.get_value()
            inp.prev_neuron.set_error(delta * inp.weight)


class Input:
    def __init__(self, prev_neuron: Neuron, weight):
        self.prev_neuron = prev_neuron
        self.weight = weight


def main():
    net = NeuroNetwork(2, 1)
    dataset_or = [[[0, 0], 0], [[0, 1], 1], [[1, 0], 1], [[1, 1], 0]]
    net.train(dataset_or, 10000)
    weight_history = np.array(net.weight_history)
    for i in range(weight_history.shape[1]):
        plt.plot(weight_history[:, i], label=f'Weight {i+1}')
    plt.xlabel('Iteration')
    plt.ylabel('Weight value')
    plt.title('Training weight changes')
    plt.legend()
    plt.show()
    test_data = [[0, 0], [0, 1], [1, 0], [1, 1]]
    net.test(test_data, 'OR')
    for case in test_data:
        net.set_input_data(case)
        print(f"{case} OR ~ {net.get_prediction()[0]:.3f}")


if __name__ == "__main__":
    main()
