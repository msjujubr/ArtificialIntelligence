# Árvore de Decisão para Jogo de Adivinhação

Projeto desenvolvido como trabalho final da disciplina de Inteligência Artificial, para comparar três técnicas de otimização aplicadas ao mesmo problema:

- **Algoritmo Genético (AG)**;
- **Otimização por Enxame de Partículas (PSO)**;
- **Sistema Imunológico Artificial CLONALG**.

O algoritmo deve identificar um número inteiro entre **1 e 16** por meio de perguntas binárias do tipo **“o número é menor ou igual a `k`?”**. Uma resposta positiva conduz ao intervalo da esquerda (`[mínimo, k]`); uma resposta negativa conduz ao intervalo da direita (`[k+1, máximo]`).

## Problemática

Um candidato é uma permutação das 15 fronteiras possíveis:

```text
[1, 2, 3, ..., 15]
```

A primeira fronteira disponível na permutação é escolhida como pergunta da raiz. O procedimento é repetido recursivamente nos intervalos esquerdo e direito. Por exemplo, se a fronteira `8` tiver prioridade antes das demais, a pergunta da raiz será “número <= 8?”.

A representação por permutação permite que os três algoritmos trabalhem sobre o mesmo espaço de soluções. 

## Algoritmos implementados


### Algoritmo Genético (AG)

- **Indivíduo:** permutação das fronteiras de 1 a 15.
- **Inicialização:** permutações aleatórias.
- **Seleção:** torneio.
- **Cruzamento:** Order Crossover (OX), que preserva a permutação.
- **Mutação:** inversão de um segmento da permutação.
- **Substituição:** estratégia em estado estacionário, preservando o melhor indivíduo.

Parâmetros padrão: torneio de tamanho `3`, taxa de cruzamento `0,90` e taxa de mutação `0,25`.

### Particle Swarm Optimization (PSO)

- **Partícula:** vetor de chaves reais, uma para cada fronteira.
- **Decodificação:** ordenar as chaves; a ordem crescente define a permutação usada pela árvore.
- **Movimento:** atualização de velocidade e posição com os termos de inércia, cognitivo e social.
- **Viabilidade:** a decodificação por ordenação sempre gera uma permutação válida.

Essa adaptação de chaves aleatórias permite utilizar a atualização contínua do PSO em uma representação combinatória. Parâmetros padrão: inércia `0,72`, coeficientes cognitivo e social `1,49` e limite de velocidade `1,0`.

### CLONALG

- **Anticorpo:** permutação das fronteiras.
- **Afinidade:** maior para árvores com menor valor da função objetivo.
- **Seleção:** escolha dos anticorpos mais bem avaliados.
- **Clonagem:** quantidade de clones proporcional à posição no ranking.
- **Hipermutação:** inversões de segmentos; a taxa aumenta para anticorpos de menor afinidade (faixa padrão de `0,05` a `0,85`).
- **Atualização:** re-seleção dos melhores anticorpos e introdução de indivíduos aleatórios para substituir parte da população (padrão de `10%`).

Parâmetros padrão adicionais: seleção de `50%` dos anticorpos e fator de clonagem `1,0`.

As três técnicas possuem implementação própria neste repositório; não sendo chamadas bibliotecas prontas de meta-heurísticas.

## Estrutura do repositório

```text
NumberGuessing/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── asdasfa
│   ├── results/
│   └── tests/
│       ├── test_problem.py
│       └── test_algorithms.py
├── src/
│   ├── __init__.py
│   ├── problem.py
│   ├── genetic_algorithm.py
│   ├── particle_swarm.py
│   ├── clonal_selection.py
│   ├── experiment.py
│   └── main.py
└── tests/
    ├── test_problem.py
    └── test_algorithms.py
```

- `problem.py`: representação, decodificação, reparo, avaliação e solução de referência.
- `genetic_algorithm.py`: operadores e execução do AG.
- `particle_swarm.py`: PSO com decodificação por chaves aleatórias.
- `clonal_selection.py`: seleção clonal, clonagem e hipermutação do CLONALG.
- `experiment.py`: execuções independentes, métricas, CSV, JSON e gráfico de convergência.
- `main.py`: interface de linha de comando.


## 4. Instalação e execução

Requer Python 3.10 ou superior.

```bash
# Criar e ativar um ambiente virtual (opcional, mas recomendado)
python -m venv .venv
source .venv/bin/activate        # Linux
# .venv\Scripts\activate       # Windows

# Instalar dependências
pip install -r requirements.txt
```

Executar os três algoritmos, com 10 execuções independentes e 5.000 avaliações objetivas por execução:

```bash
python -m src.main
```

Executar somente um algoritmo:

```bash
python -m src.main --algorithm ga
python -m src.main --algorithm pso
python -m src.main --algorithm clonalg
```

Alterar os parâmetros:

```bash
python -m src.main --algorithm all --runs 10 --budget 5000 --population 40 --seed 42 --output results
```

O orçamento é contado em **avaliações da função objetivo**, e não em gerações. Isso permite comparar os algoritmos com o mesmo limite de avaliações. Para a comparação final, mantenha iguais o orçamento, o número de execuções e o tamanho inicial da população/enxame. Os parâmetros específicos de cada meta-heurística permanecem fixos e são gravados em `experiment_config.json`.

## 5. Arquivos gerados

A execução cria o diretório `results/` com:

| Arquivo | Conteúdo |
|---|---|
| `runs.csv` | Uma linha por execução: semente, melhor objetivo, média de perguntas, pior caso, nós, viabilidade, tempo e avaliações. |
| `summary.csv` | Melhor, média, desvio-padrão, mediana, quartis, taxa de viabilidade, tempo e avaliações por algoritmo. |
| `convergence.csv` | Histórico do melhor objetivo em função do número de avaliações, por execução. |
| `convergencia_comparacao.png` | Curvas médias de convergência, com faixa de desvio-padrão. |
| `experiment_config.json` | Parâmetros do experimento e dos algoritmos, métricas da referência balanceada e informações de hardware/runtime. |
| `best_solutions/ga.json` | Melhor árvore encontrada pelo AG, com candidato, métricas e árvore decodificada. |
| `best_solutions/pso.json` | Melhor árvore encontrada pelo PSO, com candidato, métricas e árvore decodificada. |
| `best_solutions/clonalg.json` | Melhor árvore encontrada pelo CLONALG, com candidato, métricas e árvore decodificada. |

O gráfico de convergência usa o número de avaliações objetivas no eixo horizontal, permitindo visualizar o progresso sob o mesmo orçamento computacional.

Executar os testes automatizados do modelo e do avaliador:

```bash
python -m unittest discover -s tests -v
```