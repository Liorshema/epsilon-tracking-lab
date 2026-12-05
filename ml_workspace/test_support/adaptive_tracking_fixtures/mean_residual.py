"""Minimal online API example: cumulative residual mean, not production adaptation."""
import numpy as np


class MeanResidual:
    def __init__(self,dimension):
        if type(dimension) is not int or dimension < 1:raise ValueError('positive dimension required')
        self.dimension = dimension
        self.reset()

    def reset(self):
        self.count = 0
        self.mean = np.zeros(self.dimension)

    def predict(self,X):
        return np.tile(self.mean,(len(X),1))

    def update(self,X,y):
        y = np.asarray(y,dtype=float)
        if y.shape != (len(X),self.dimension) or not np.isfinite(y).all():
            raise ValueError('finite residual y[N,D] required')
        for row in y:
            self.count += 1
            self.mean += (row-self.mean)/self.count
