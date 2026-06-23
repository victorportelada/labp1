Crie dois arquivos Python: `attention.py` com a implementação principal e `test_attention.py` com os testes. Siga as instruções abaixo com atenção ao estilo de escrita.

---

## Estilo de código obrigatório (escreva como estudante universitário de 6º semestre)

- Comentários em português, curtos e diretos, como anotações de quem está aprendendo
- Use nomes de variáveis simples e semânticos (`produto_escalar`, `pesos`, `scores`, `saida`)
- Não use type hints nem docstrings formais — no máximo um comentário de uma linha acima da função
- Estrutura linear e limpa, sem abstrações desnecessárias
- Pode ter comentários do tipo "# divide pela raiz de d_k pra estabilizar os gradientes" ou "# softmax em cada linha separadamente"
- Use `print()` com f-strings simples para mostrar os resultados
- Importe apenas `numpy as np` — nada mais

---

## `attention.py` — Implementação principal

### Softmax

Escreva a função `softmax(x)` manualmente:
- Subtraia o máximo de cada linha antes de exponenciar (estabilidade numérica)
- Use `np.exp` e divida pela soma no `axis=-1` com `keepdims=True`
- O softmax deve ser aplicado em cada linha da matriz (axis=-1)

### Scaled Dot-Product Attention

Escreva a função `scaled_dot_product_attention(Q, K, V)` que:
1. Pega `d_k = K.shape[-1]`
2. Calcula `produto_escalar = Q @ K.T`  
3. Aplica o scaling: `scores = produto_escalar / np.sqrt(d_k)`
4. Aplica softmax nos scores para obter os pesos de atenção
5. Retorna `pesos @ V`

A função deve printar o shape de cada etapa intermediária com f-strings.

### Bloco de demonstração

No final do arquivo, dentro de `if __name__ == "__main__"`, crie matrizes Q, K, V fictícias com shape `[4, 8]` (4 tokens, d_k=8) usando `np.random.randn`, chame a função e printe o resultado com seu shape.

---

## `test_attention.py` — Testes de validação

Crie um arquivo de testes simples (sem pytest, só funções e prints) com dois testes:

**Teste 1 — Shape correto**: verifica que a saída tem o mesmo shape que V. Use uma entrada pequena `[3, 4]` e um assert.

**Teste 2 — Softmax soma 1**: verifica que os pesos de atenção (antes de multiplicar por V) somam 1 em cada linha. Tolerance de `1e-6`.

Cada teste deve printar `"✓ Teste X passou"` ou `"✗ Teste X falhou: [motivo]"`.

No final, printe `"Todos os testes passaram!"` se nenhum assert falhou.

---

## Output esperado no terminal ao rodar `attention.py`

```
d_k = 8
scores shape: (4, 4)
pesos de atenção shape: (4, 4)
saída shape: (4, 8)

Saída (primeiros valores):
[[ ...  ]
 [ ...  ]]
```

## Output esperado ao rodar `test_attention.py`

```
✓ Teste 1 passou — shape da saída: (3, 4)
✓ Teste 2 passou — pesos de atenção somam 1.0 em cada linha
Todos os testes passaram!
```
