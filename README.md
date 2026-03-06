# Lab P1-01 — Mecanismo de Self-Attention

Implementação do **Scaled Dot-Product Attention** do paper *"Attention Is All You Need"* usando só numpy.

## Como rodar

Precisa ter Python 3 e numpy instalado:

```bash
pip install numpy
```

Pra rodar a demonstração principal:

```bash
python attention.py
```

Pra rodar os testes:

```bash
python test_attention.py
```

## Como funciona a normalização pelo √d_k

Quando a dimensão `d_k` é grande, o produto escalar `Q @ K.T` tende a ficar com valores muito altos. Isso faz o softmax saturar nas extremidades, onde os gradientes ficam praticamente zero, dificultando o aprendizado.

A solução do paper é dividir os scores pela raiz quadrada de `d_k`:

```
scores = (Q @ K.T) / sqrt(d_k)
```

Isso mantém os valores numa escala razoável antes de aplicar o softmax.

A fórmula completa é:

```
Attention(Q, K, V) = softmax(Q @ K.T / sqrt(d_k)) @ V
```

## Exemplo de input e output esperado

Input com 4 tokens e dimensão 8:

```python
Q = np.random.randn(4, 8)  # 4 tokens, d_k = 8
K = np.random.randn(4, 8)
V = np.random.randn(4, 8)
```

Output esperado no terminal:

```
d_k = 8
scores shape: (4, 4)
pesos de atenção shape: (4, 4)
saída shape: (4, 8)

Saída (primeiros valores):
[[ ...  ]
 [ ...  ]]
```
