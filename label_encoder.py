import numpy as np

class LabelEncoder():
    def __init__(self):
        self.classes=[]
        self.label_to_number = {}
    def fit(self,y):
        self.label_to_number={}
        self.classes=np.unique(y)
        for i in range(len(self.classes)):
                self.label_to_number[self.classes[i]]=i
    def transform(self,y):
        y_num=[]
        for i in range(len(y)):
                y_num.append(self.label_to_number[y[i]])
        return np.array(y_num)
    def inverse_transform(self,y):
        number_to_label = {v: k for k, v in self.label_to_number.items()}

        y_labels = []

        for i in range(len(y)):
            y_labels.append(number_to_label[y[i]])

        return np.array(y_labels)