import numpy as np

# softmax manualmente, subtrai o maximo pra evitar overflow numerico
def softmax(x):
    x_max = np.max(x, axis=-1, keepdims=True)
    e_x = np.exp(x - x_max)
    return e_x / np.sum(e_x, axis=-1, keepdims=True)

# implementacao do scaled dot-product attention
def scaled_dot_product_attention(Q, K, V):
    pass
