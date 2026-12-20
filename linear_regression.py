import numpy as np

class LinearRegression():
    def __init__(self):
        self.w=None
        self.b=None
    def predict(self,X):
        self.y=np.dot(X,self.w)+self.b
        return self.y
    def compute_cost(self,X,y):
        self.y=self.predict(X)
        m=X.shape[0]
        c=0
        self.e=np.zeros(m)
        for i in range(m):
            self.e[i]=self.y[i]-y[i]
            c+=self.e[i]**2
        c/=2*m
        return c
    def compute_gradients(self, X, y):
        self.y=self.predict(X)
        m=len(y)
        self.e=np.zeros(m)
        dj_dw,dj_db=0,0
        for i in range(m):
            self.e[i]=self.y[i]-y[i]
            dj_dw+=self.e[i]*X[i]
            dj_db+=self.e[i]
        dj_db/=m
        dj_dw/=m
        return dj_dw,dj_db
    def update_parameters(self, dw, db, learning_rate):
        self.w-=dw*learning_rate
        self.b-=db*learning_rate
    def fit(self, X, y, learning_rate, iterations):
        self.w = np.zeros(X.shape[1])
        self.b = 0
        for i in range(iterations):
            dw,db=self.compute_gradients(X,y)
            self.update_parameters(dw,db,learning_rate)

model = LinearRegression()
X = np.array([[1], [2], [3], [4], [5]])
y = np.array([3, 5, 7, 9, 11])

model.fit(X, y, learning_rate=0.01, iterations=1000)

print(model.w)
print(model.b)
print(model.predict(X))
print(model.compute_cost(X, y))