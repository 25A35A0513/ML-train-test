class NeuralNet:
    def __init__(self, name, layers):
        self.name = name
        self.layers = layers
        self.trained = False
        self._weights = {}


    def train(self, data, epochs=10):
        print(f"Training {self.name} for {epochs} epoches...")
        self.tranied = True
        return self

    def predict(self, input_data):
        if not self.trained:
            raise ValueError("Model not trained yet!")
        return f"Prediction from {self.name}"

    def __repr__(self):
        return f"NeuralNet(name = {self.name}, layers= {self.layers})"

class CNN(NeuralNet):
    def __init__(self, name, layers, kernel_size):
        super().__init__(name, layers)  
        self.kernel_size = kernel_size
    
    def predict(self, input_data):
        print(f"CNN forward pass with kernel {self.kernel_size}")
        return super().predict(input_data)

model = NeuralNet("GPT-mini", layers= [512, 256, 128])
model.train(data=None, epochs=20)
print(model)


cnn = CNN("ResNet", layers=[64, 128, 256], kernel_size=3)
