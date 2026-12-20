import numpy as np

class StandardScaler():

    def __init__(self):
        self.means=[]
        self.std=[]
    def fit(self,X):
        self.means=np.mean(X,axis=0)
        self.std=np.std(X,axis=0)
    def transform(self,X):
        X_s=np.copy(X)
        X_s=(X-self.means)/self.std
        return X_s
    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)
