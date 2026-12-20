import numpy as np

def train_test_split(X,y,test_size=0.2,random_state=None):
    
    rng = np.random.default_rng(random_state)
    classes=np.unique(y)

    train_indices = []
    val_indices = []
    for c in classes:
        class_indices=np.where(y==c)[0]
        class_indices=rng.permutation(class_indices)
        n_class_val = int(len(class_indices) * test_size)
        val_indices.extend(class_indices[:n_class_val])
        train_indices.extend(class_indices[n_class_val:])
    val_indices=np.array(val_indices,dtype=int)
    val_indices=rng.permutation(val_indices)
    train_indices=np.array(train_indices,dtype=int)
    train_indices=rng.permutation(train_indices)
    X_train=X[train_indices]
    X_val=X[val_indices]
    y_train=y[train_indices]
    y_val=y[val_indices]
    return X_train, X_val, y_train, y_val
    