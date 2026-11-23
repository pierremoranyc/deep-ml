# --- cell 1 ---
import numpy as np

def train(X, y, W, b):
    """
    Train linear regression weights on standardized data.
    
    Args:
        X: numpy array of shape (n_samples, n_features) -- standardized features
        y: numpy array of shape (n_samples,) -- standardized targets
        W: numpy array of shape (n_features,) -- initial random weights
        b: float -- initial bias (0.0)
    
    Returns:
        W: numpy array of shape (n_features,) -- trained weights
        b: float -- trained bias
    """
    # TODO: implement your training strategy here
    # You can use ANY approach: gradient descent, normal equation,
    # momentum, adaptive learning rates, mini-batching, etc.
    lr = 0.01
    m, n = X.shape
    y = np.reshape(y,(-1))
    W = np.reshape(W,(-1))
    iterations = 1000
    
    for _ in range(iterations):
        pred = X @ W + b 
        residuals = pred - y 
        gradient_w = (2/m) * (X.T @ residuals)
        gradient_b = (2/m) * (np.sum(residuals))
        W = W - lr * gradient_w
        b = b - lr * gradient_b 
    return W,b