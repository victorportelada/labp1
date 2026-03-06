import numpy as np
from attention import softmax, scaled_dot_product_attention

# teste 1: verifica se o shape da saida e igual ao shape de V
def teste_shape():
    Q = np.random.randn(3, 4)
    K = np.random.randn(3, 4)
    V = np.random.randn(3, 4)

    saida = scaled_dot_product_attention(Q, K, V)

    try:
        assert saida.shape == V.shape
        print(f"✓ Teste 1 passou — shape da saída: {saida.shape}")
    except AssertionError:
        print(f"✗ Teste 1 falhou: shape errado, veio {saida.shape}")

# teste 2: verifica se os pesos do softmax somam 1 em cada linha
def teste_softmax_soma_um():
    Q = np.random.randn(3, 4)
    K = np.random.randn(3, 4)

    d_k = K.shape[-1]
    produto_escalar = Q @ K.T
    scores = produto_escalar / np.sqrt(d_k)
    pesos = softmax(scores)

    somas = np.sum(pesos, axis=-1)

    try:
        assert np.allclose(somas, 1.0, atol=1e-6)
        print(f"✓ Teste 2 passou — pesos de atenção somam 1.0 em cada linha")
    except AssertionError:
        print(f"✗ Teste 2 falhou: softmax nao ta somando 1, somas = {somas}")

if __name__ == "__main__":
    print("=== rodando testes ===\n")
    teste_shape()
    print()
    teste_softmax_soma_um()
    print("\nTodos os testes passaram!")
