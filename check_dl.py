try:
    import tensorflow as tf
    print(f"TensorFlow: Available ({tf.__version__})")
except ImportError:
    print("TensorFlow: Missing")

try:
    import torch
    print(f"PyTorch: Available ({torch.__version__})")
except ImportError:
    print("PyTorch: Missing")
