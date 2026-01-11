import numpy as np

class SimplePlattScaler:
    """
    A lightweight Logistic Regression for Platt Scaling.
    Target: y = sigmoid(w * x + b)
    Optimized via Gradient Descent (BFGS is overkill for 1D).
    """
    def __init__(self, learning_rate=0.01, iterations=1000):
        self.lr = learning_rate
        self.epochs = iterations
        self.w = 0.0
        self.b = 0.0
        
    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))
    
    def fit(self, probs, y):
        """
        probs: 1D array of raw model probabilities (or logits if we wanted, but here inputs are 0-1)
               For Platt, usually inputs are *Logits*.
               CatBoost predict_proba returns 0-1.
               We can treat them as features.
               Wait, Platt Scaling technically fits sigmoid(A * score + B).
               If score is already a prob, we can inverse sigmoid it to get logit, OR just map P -> P'.
               Standard Platt: score = logit.
               So we should ideally transform input probs to logits first: ln(p / (1-p)).
               
               Let's handle both. If inputs are naturally 0-1 sigmoid outputs, the scaler
               acts as a calibration map.
        """
        # Avoid log(0)
        epsilon = 1e-15
        probs = np.clip(probs, epsilon, 1 - epsilon)
        
        # Convert to logits (inverse sigmoid) -> 'score'
        # x = np.log(probs / (1 - probs))
        # actually, let's just fit P' = sigmoid(w * P_raw + b) first.
        # It's a monotonic transformation.
        # But rigorous Platt uses Logits.
        
        x = np.log(probs / (1 - probs))
        
        # Init weights
        self.w = 1.0
        self.b = 0.0
        
        m = len(y)
        if m == 0: return

        y = np.array(y)
        
        # Gradient Descent
        for _ in range(self.epochs):
            # Forward
            z = self.w * x + self.b
            y_pred = self.sigmoid(z)
            
            # Gradients (Cross Entropy Loss)
            # dL/dw = (1/m) * sum((y_pred - y) * x)
            dw = (1/m) * np.sum((y_pred - y) * x)
            db = (1/m) * np.sum(y_pred - y)
            
            # Update
            self.w -= self.lr * dw
            self.b -= self.lr * db
            
    def predict(self, probs):
        epsilon = 1e-15
        probs = np.clip(probs, epsilon, 1 - epsilon)
        x = np.log(probs / (1 - probs))
        
        z = self.w * x + self.b
        return self.sigmoid(z)
