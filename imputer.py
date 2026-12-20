import numpy as np

class MeanImputer():

    def __init__(self):
        self.means=[]
    def fit(self,X):
        for i in range(X.shape[1]):
            self.means.append(np.nanmean(X[:,i]))
    def transform(self,X):
        X_n=np.copy(X)
        ar=np.isnan(X_n)
        for i in range(X.shape[1]):
            X_n[ar[:, i], i] = self.means[i]
        return X_n
    def fit_transform(self,X):
        self.fit(X)
        return self.transform(X)
