import numpy as np

# softmax manualmente, subtrai o maximo pra evitar overflow numerico
def softmax(x):
    x_max = np.max(x, axis=-1, keepdims=True)
    e_x = np.exp(x - x_max)
    return e_x / np.sum(e_x, axis=-1, keepdims=True)

# implementacao do scaled dot-product attention
def scaled_dot_product_attention(Q, K, V):
    d_k = K.shape[-1]
    print(f"d_k = {d_k}")

    # produto escalar entre Q e K transposta
    produto_escalar = Q @ K.T

    # divide pela raiz de d_k pra estabilizar os gradientes
    scores = produto_escalar / np.sqrt(d_k)
    print(f"scores shape: {scores.shape}")

    # softmax em cada linha separadamente
    pesos = softmax(scores)
    print(f"pesos de atenção shape: {pesos.shape}")

    saida = pesos @ V
    print(f"saída shape: {saida.shape}")

    return saida


if __name__ == "__main__":
    # matrizes ficticias com 4 tokens e dimensao 8
    Q = np.random.randn(4, 8)
    K = np.random.randn(4, 8)
    V = np.random.randn(4, 8)

    resultado = scaled_dot_product_attention(Q, K, V)

    print(f"\nSaída (primeiros valores):")
    print(resultado[:2])
    print(f"\nShape final: {resultado.shape}")
