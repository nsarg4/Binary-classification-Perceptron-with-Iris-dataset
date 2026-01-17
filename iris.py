import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data'
df = pd.read_csv(url, header=None)

# Setosa = -1, Versicolor = 1, features: Sepal & Petal length
y = df.iloc[0:100, 4].values
y = np.where(y == 'Iris-setosa', -1, 1)
X = df.iloc[0:100, [0, 2]].values

class Perceptron:
    def __init__(self, learning_rate=0.1, n_iterations=10):
        self.eta = learning_rate 
        self.n_iter = n_iterations 

    def fit(self, X, y):
        self.w_ = np.zeros(1 + X.shape[1])
        self.errors_ = [] 

        for _ in range(self.n_iter):
            errors = 0
            for xi, target in zip(X, y):
                update = self.eta * (target - self.predict(xi))
                self.w_[1:] += update * xi
                self.w_[0] += update
                errors += int(update != 0.0)
            self.errors_.append(errors)
        return self

    def predict(self, X):
        calculation = np.dot(X, self.w_[1:]) + self.w_[0]
        return np.where(calculation >= 0.0, 1, -1)

model = Perceptron()
model.fit(X, y)

plt.plot(range(1, len(model.errors_) + 1), model.errors_, marker='o')
plt.xlabel('Training Rounds')
plt.ylabel('Number of Errors')
plt.title('How the Model Learned')
plt.show()