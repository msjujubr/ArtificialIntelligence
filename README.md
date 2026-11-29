# Aprendizado de Máquina e Computação Natural

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Classifica%C3%A7%C3%A3o-2E8B57?style=for-the-badge)
![Computação Natural](https://img.shields.io/badge/Computa%C3%A7%C3%A3o%20Natural-AG%20%7C%20PSO%20%7C%20CLONALG-6A5ACD?style=for-the-badge)


Este projeto reúne duas aplicações independentes: uma ferramenta genérica para comparação de classificadores supervisionados (`parte 1`) e um estudo de otimização de árvores de decisão para um jogo de adivinhação de números (`parte 2`).

## Visão geral

| Parte | Objetivo | Métodos |
|---|---|---|
| **Parte 1 — Aprendizado supervisionado** | Carregar uma base tabular escolhida pelo usuário e comparar classificadores com um protocolo experimental comum. | Árvore de Decisão, KNN, SVM, Random Forest e AdaBoost. |
| **Parte 2 — Computação Natural (Tema 22)** | Construir uma árvore de perguntas para identificar um número inteiro entre 1 e 16, buscando reduzir a quantidade média de perguntas. | Algoritmo Genético (AG), Otimização por Enxame de Partículas (PSO) e Sistema Imunológico Artificial (CLONALG). |

As partes têm domínios e objetivos distintos. A Parte 1 foi desenvolvida de forma genérica: o código não fixa os nomes das colunas, as classes ou o domínio do conjunto de dados. A Parte 2 utiliza o problema de otimização definido no Tema 22.

## Estrutura do repositório

```text
ArtificialIntelligence/
├── README.md
├── requirements.txt
├── main.py
├── data/
│   ├── fichas/
│   │   └── ficha_template.md
│   ├── raw/
│   ├── processed/
│   ├── iris.data
│   └── Maternal Health Risk Data Set.csv
├── reports/
│   └── README.md
├── results/
│   ├── iris/
│   └── Maternal Health Risk Data Set/
├── src/
│   ├── supervised/
│   │   ├── data_loader.py
│   │   ├── eda.py
│   │   ├── models.py
│   │   └── train.py
│   └── optimization/
│       ├── problem.py
│       ├── genetic.py
│       ├── swarm.py
│       ├── immune.py
│       └── experiment.py
└── tests/
    ├── test_supervised.py
    └── test_problem.py
```

**Parte 1 — `src/supervised/`**

| Arquivo | Responsabilidade |
|---|---|
| `data_loader.py` | Descoberta e leitura das bases `.csv` e `.data`, com interpretação de cabeçalho, separador e valores ausentes. |
| `eda.py` | Análise exploratória, estatísticas descritivas e geração de tabelas e gráficos para caracterizar a base. |
| `models.py` | Preparação dos dados, pipelines e definição dos cinco classificadores e de suas configurações. |
| `train.py` | Treinamento, busca de hiperparâmetros, avaliação e gravação dos resultados da classificação. |

**Parte 2 — `src/optimization/`**

| Arquivo | Responsabilidade |
|---|---|
| `problem.py` | Representação da árvore, decodificação dos cromossomos, simulação das perguntas e cálculo da função objetivo. |
| `genetic.py` | Implementação do Algoritmo Genético. |
| `swarm.py` | Implementação do PSO. |
| `immune.py` | Implementação do método imune CLONALG. |
| `experiment.py` | Execuções independentes, coleta de métricas, gravação de tabelas e geração de gráficos comparativos. |

O lançador `main.py` fica na raiz e encaminha a execução para a Parte 1 ou para a Parte 2. Os testes estão organizados em `tests/`. Os resultados de cada base da Parte 1 são separados por dataset em `results/`; os resultados da Parte 2 são gravados em `results/tables/`, `results/figures/` e `results/histories.json`.

## Requisitos e instalação

- Python **3.10 ou superior**;
- dependências listadas em `requirements.txt`;

Recomenda-se utilizar um ambiente virtual. Na raiz do repositório:

```bash
python -m venv .venv

# Linux/macOS
source .venv/bin/activate

# Windows (PowerShell)
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

## Execução do sistema

O lançador unificado recebe o nome da parte como primeiro argumento. Para consultar a ajuda geral ou as opções específicas de cada parte:

```bash
python main.py --help
python main.py supervised --help
python main.py optimization --help
```

### Parte 1 — Classificação Supervisionada

Na execução interativa, o programa procura arquivos `.csv` e `.data` em `data/`. Se houver somente uma base, ela é selecionada automaticamente; se houver mais de uma, o usuário escolhe uma opção e, em seguida, informa a coluna-alvo.

```bash
python main.py supervised
```

Também é possível informar a base e a variável-alvo diretamente:

```bash
python main.py supervised --file "nome.csv" --target coluna
```

O índice da coluna-alvo começa em `1`. Os demais parâmetros da classificação, como `--header`, `--separator`, `--drop-cols`, `--categorical-cols`, `--test-size`, `--seed`, `--cv-folds`, `--jobs` e `--output`, são informados após `supervised`. Por exemplo:

```bash
python main.py supervised \
    --file "meu_dataset.csv" \
    --target classe \
    --header present \
    --separator semicolon \
    --categorical-cols sexo,regiao \
    --drop-cols id \
    --test-size 0.20 \
    --seed 42 \
    --cv-folds 5 \
    --jobs 1
```

Por padrão, os resultados da base são salvos em `results/<nome-do-dataset>/`. O diretório pode ser alterado com `--output`.

### Executar a Parte 2 — Jogo de Adivinhação

Para executar AG, PSO e CLONALG nas instâncias `4`, `8` e `16`, com 10 execuções independentes e orçamento de 3.000 avaliações por execução:

```bash
python main.py optimization
```

A configuração também pode ser explicitada ou modificada:

```bash
python main.py optimization \
    --instances 4 8 16 \
    --runs 10 \
    --budget 3000 \
    --seed 2026
```

Para visualizar a árvore equilibrada de referência da instância `N=16`, sem executar os experimentos:

```bash
python main.py optimization --demo
```

Os parâmetros aceitos por `optimization` são:

| Parâmetro | Descrição | Padrão |
|---|---|---:|
| `--instances` | Uma ou mais instâncias, informadas como inteiros. | `4 8 16` |
| `--runs` | Número de execuções independentes por algoritmo e instância. | `10` |
| `--budget` | Limite de avaliações da função objetivo por execução. | `3000` |
| `--seed` | Semente-base utilizada para derivar as sementes das execuções. | `2026` |
| `--demo` | Exibe a árvore equilibrada para `N=16` e encerra, sem iniciar os experimentos. | Desativado |


---

## Parte 1 — Classificação Supervisionada
A aplicação trabalha com bases tabulares nos formatos **`.csv` e `.data`**, sem depender de um domínio, de nomes fixos de atributos ou de uma variável-alvo predefinida. Em cada execução, o usuário escolhe o dataset e informa qual coluna contém a classe que deverá ser prevista.

Os cinco classificadores comparados são:

1. **Árvore de Decisão** (`DecisionTreeClassifier`);
2. **K-Nearest Neighbors — KNN** (`KNeighborsClassifier`);
3. **Support Vector Machine — SVM** (`SVC`);
4. **Random Forest** (`RandomForestClassifier`);
5. **AdaBoost** (`AdaBoostClassifier`).

O fluxo inclui carregamento dos dados, análise exploratória, pré-processamento, seleção de hiperparâmetros por validação cruzada e avaliação final em um conjunto de teste reservado.

### Bases de dados
Os arquivos de dados são armazenados em `data/`. Como padrão, adota-se as seguintes convenções de leitura:

| Formato/opção | Comportamento |
|---|---|
| `.csv` | A primeira linha é interpretada como cabeçalho. |
| `.data` | É interpretado sem cabeçalho; as colunas recebem nomes como `atributo_1`, `atributo_2` etc. |
| Separador | Detecção automática de vírgula, ponto e vírgula, TAB ou barra vertical (`|`). |
| Valores ausentes | Tokens como campo vazio, `?`, `NA`, `N/A` e `null` são reconhecidos como ausentes. |

Quando a convenção do arquivo for diferente, o formato pode ser informado pelos parâmetros de cabeçalho e separador da interface de classificação. O sistema apresenta uma prévia dos dados antes da escolha da variável-alvo.

**A variável-alvo não é escolhida automaticamente.** Ela deve ser indicada pelo usuário. A coluna selecionada precisa conter pelo menos duas classes para uma tarefa de classificação.

#### Registro da origem do dataset
Para cada dataset adicionado, registre em uma ficha:

- nome e endereço de origem (UCI Machine Learning Repository ou Kaggle);
- autoria, quando disponível;
- licença e condições de uso;
- domínio e descrição do problema;
- quantidade de instâncias e atributos;
- significado dos atributos e da variável-alvo;
- justificativa da escolha e limitações conhecidas.

O arquivo `data/fichas/ficha_template.md` serve como modelo para esse registro. Assim, não é submetido ao repositório nenhum banco de dados.

### Parâmetros da classificação
| Parâmetro | Descrição |
|---|---|
| `--file` | Nome ou caminho do dataset `.csv` ou `.data`. Se omitido, a aplicação seleciona a única base disponível ou apresenta as opções. |
| `--target` | Nome ou índice (a partir de 1) da coluna-alvo. Se omitido, a aplicação solicita a escolha durante a execução. |
| `--header` | `auto`, `present` ou `absent`. Por padrão, `.csv` é tratado com cabeçalho e `.data` sem cabeçalho. |
| `--separator` | `auto`, `comma`, `semicolon`, `tab`, `pipe` ou `whitespace`. |
| `--drop-cols` | Colunas que devem ser ignoradas, separadas por vírgula. Exemplo: `id,codigo`. |
| `--categorical-cols` | Colunas que devem ser categóricas mesmo quando armazenadas como números. |
| `--test-size` | Proporção reservada para teste. Padrão: `0.20`. |
| `--seed` | Semente aleatória. Padrão: `42`. |
| `--cv-folds` | Número desejado de folds da validação cruzada. Padrão: `5`; pode ser reduzido quando uma classe tem poucas amostras. |
| `--jobs` | Número de processos paralelos usados pelo `GridSearchCV`. Padrão: `1`. |
| `--output` | Diretório personalizado para salvar os resultados. |

Todos esses parâmetros são passados após o subcomando `supervised`; consulte `python main.py supervised --help` para ver a interface disponibilizada pelo lançador.

### Análise exploratória e pré-processamento
A análise exploratória considera, no mínimo, a quantidade de amostras e atributos, os tipos de variáveis, a distribuição das classes, os valores ausentes, as duplicidades e as estatísticas descritivas. Também são produzidos gráficos para apoiar a interpretação da base. 

Para esta parte, o pré-processamento é definido como:

- **Atributos numéricos:** valores ausentes são imputados pela mediana.
- **Atributos categóricos:** valores ausentes são imputados pela categoria mais frequente e as categorias são convertidas por One-Hot Encoding.
- **Códigos categóricos numéricos:** podem ser indicados por `--categorical-cols`, evitando que códigos como `1`, `2` e `3` sejam interpretados como medidas contínuas.
- **KNN e SVM:** são avaliados com e sem `StandardScaler`.
- **Árvore de Decisão, Random Forest e AdaBoost:** utilizam imputação e codificação, sem escalonamento adicional.
- **Registros sem classe conhecida:** são removidos, pois não podem ser utilizados no treinamento supervisionado.
- **Colunas inteiramente vazias:** são removidas por não fornecerem informação para imputação.
- **Duplicidades:** são contabilizadas na análise exploratória, mas não são removidas automaticamente.

Colunas identificadoras, como `id`, não são removidas automaticamente; quando não forem relevantes para a previsão, devem ser informadas em `--drop-cols`.

### Modelos e hiperparâmetros

| Modelo | Configurações avaliadas |
|---|---|
| Árvore de Decisão | `criterion`: `gini`/`entropy`; `max_depth`: `None`/`5`; `min_samples_leaf`: `1`/`2`. |
| KNN | Pelo menos três valores de `k`, adaptados ao tamanho do conjunto de treino; distâncias Manhattan/Euclidiana; com e sem escalonamento. |
| SVM | Kernels linear/RBF; `C`: `0.1`/`1`; `gamma=scale` para RBF; com e sem escalonamento. |
| Random Forest | `n_estimators`: `50`/`100`/`200`; `max_depth`: `None`/`5`/`10`; `min_samples_leaf`: `1`/`2`. |
| AdaBoost | `n_estimators`: `50`/`100`/`200`; `learning_rate`: `0.01`/`0.1`/`1.0`. |

Os cinco modelos utilizam o mesmo particionamento dos dados e o mesmo esquema de validação cruzada. A seleção de hiperparâmetros é feita com `GridSearchCV`, utilizando `f1_macro`. O conjunto de teste não deve ser utilizado para selecionar modelos, atributos ou parâmetros.

O **Random Forest** treina múltiplas árvores com aleatoriedade e agrega suas previsões por votação. O **AdaBoost** treina estimadores sequencialmente, aumentando a influência relativa dos exemplos classificados incorretamente pelos estimadores anteriores.

### Protocolo experimental e métricas
A configuração padrão para a classificação é:

- divisão estratificada em **80% para treino** e **20% para teste**;
- validação cruzada estratificada no conjunto de treino, com até **5 folds**;
- seleção de hiperparâmetros por `GridSearchCV`, usando **F1 macro**;
- imputação, codificação e escalonamento dentro dos pipelines, prevenindo *data leakage*;
- avaliação final no conjunto de teste reservado, após a seleção dos modelos.

São reportadas **acurácia, precisão macro, revocação macro e F1 macro**, além de matrizes de confusão e relatórios de classificação. Em bases desbalanceadas, a acurácia não deve ser interpretada isoladamente.

Bases muito pequenas ou com classes raras podem não permitir uma divisão estratificada ou a quantidade solicitada de folds. Nesses casos, a aplicação pode reduzir o número de folds ou interromper a execução com uma mensagem de diagnóstico.

### Resultados da classificação

Para cada dataset, os resultados são separados em `results/<dataset>/`:

```text
results/<dataset>/
├── eda/
│   ├── perfil_base.txt
│   ├── distribuicao_classes.csv
│   ├── valores_ausentes.csv
│   ├── tipos_variaveis.csv
│   ├── estatisticas_descritivas.csv
│   └── *.png
├── tables/
│   ├── cv_resumo.csv
│   ├── cv_resultados_<modelo>.csv
│   ├── metricas_teste.csv
│   ├── relatorio_classificacao_<modelo>.csv
│   ├── matriz_confusao_<modelo>.csv
│   └── avisos_convergencia.txt
├── figures/
│   ├── comparacao_modelos_teste.png
│   ├── matrizes de confusão (*.png)
│   ├── arvore_decisao_otima.png
│   └── importâncias de atributos (*.png)
├── models/
│   ├── <modelo>.joblib
│   ├── melhor_modelo.joblib
│   └── melhor_modelo.json
└── protocolo_experimental.json
```

O arquivo `avisos_convergencia.txt` é gerado quando há avisos relevantes. Para alvos com mais de 30 classes, as matrizes completas podem ser mantidas em CSV sem gerar uma figura pouco legível. A árvore é apresentada com profundidade limitada para facilitar a visualização, e suas regras são exportadas em arquivo de texto.

---

## Parte 2 — Computação Natural
Esta parte consiste em construir uma árvore de decisão para o jogo de adivinhação de números. O computador deve identificar um número inteiro do intervalo de **1 a 16**, realizando perguntas binárias do tipo:

> O número é menor ou igual a `k`?

Para um nó que representa o intervalo `[mínimo, máximo]`, uma resposta positiva conduz ao intervalo esquerdo `[mínimo, k]`, enquanto uma resposta negativa conduz ao intervalo direito `[k+1, máximo]`. O limiar `k` precisa pertencer ao intervalo de decisões válido para aquele nó. O processo continua até que cada número seja identificado.

A implementação generaliza o tamanho da instância para `N >= 2`. O protocolo experimental está configurado, por padrão, para avaliar as instâncias **N = 4, 8 e 16**; a instância N = 16 corresponde ao intervalo completo proposto para o tema.


Um candidato é representado por um vetor de **N-1 números reais no intervalo [0, 1]**, organizado em pré-ordem. Cada gene é convertido em um limiar inteiro válido para o intervalo associado ao nó da árvore. A decodificação é recursiva: o primeiro gene define a pergunta da raiz; os genes seguintes definem as perguntas dos subintervalos esquerdo e direito.

Assim, os três algoritmos trabalham com vetores de mesma dimensão para uma mesma instância. 

A avaliação simula o jogo para todos os números de `1` a `N` e conta quantas perguntas são necessárias para identificar cada um. A função objetivo é a **média de perguntas**:

$$
f(x) = \frac{1}{N}\sum_{i=1}^{N} d_i
$$

em que `d_i` é a quantidade de perguntas realizada para identificar o número `i`. O problema é de **minimização**. Também são calculados o maior e o menor número de perguntas, a viabilidade e a quantidade de nós da árvore.

O decodificador limita cada gene ao intervalo `[0, 1]` e escolhe um limiar válido dentro do intervalo do nó. Dessa forma, para um cromossomo com dimensão correta, cada divisão produz dois intervalos não vazios e a recursão termina em folhas que representam números individuais. Portanto, a representação atual constrói árvores válidas para o problema; a taxa de viabilidade tende a ser 100% e, isoladamente, não diferencia o desempenho dos algoritmos.

A árvore é sempre binária completa, com `N` folhas e `N-1` nós de decisão, totalizando **`2N-1` nós**. Consequentemente, a quantidade de nós é fixa para uma instância e não é otimizada pela função objetivo atual. A comparação entre os métodos deve concentrar-se principalmente no custo médio de perguntas e na convergência. Para otimizar também a complexidade estrutural, seria necessário estender a representação para permitir remover ou desativar nós sem perder a capacidade de identificar todos os números.

### Algoritmos implementados

Os três métodos possuem implementação própria no repositório. As funções de otimização não são chamadas de bibliotecas prontas de meta-heurísticas.

#### Algoritmo Genético (AG)

- **Indivíduo:** vetor real de dimensão `N-1`, com genes em `[0, 1]`.
- **Inicialização:** indivíduos gerados aleatoriamente.
- **Seleção:** torneio com até três candidatos.
- **Cruzamento:** cruzamento uniforme por gene; quando aplicado, cada posição do filho é escolhida de um dos pais.
- **Mutação:** perturbação gaussiana independente por gene, seguida de limitação ao intervalo `[0, 1]`.
- **Substituição:** preservação dos melhores indivíduos por elitismo.

Parâmetros padrão no código: população de `30` indivíduos, elitismo de `2`, taxa de cruzamento `0.85`, taxa de mutação `0.08` e desvio-padrão `0.18` para a perturbação gaussiana.

#### Otimização por Enxame de Partículas (PSO)

- **Partícula:** vetor real de dimensão `N-1`, com posições em `[0, 1]`.
- **Velocidade:** cada dimensão é atualizada com termos de inércia, cognitivo e social.
- **Memória individual:** cada partícula mantém sua melhor posição (`pbest`).
- **Memória coletiva:** o enxame mantém a melhor posição encontrada (`gbest`).
- **Limites:** as velocidades são limitadas a `[-0.25, 0.25]` e as posições a `[0, 1]`.

Parâmetros padrão no código: enxame de `20` partículas, inércia `0.65` e coeficientes cognitivo e social `1.4`. As velocidades iniciais são sorteadas no intervalo `[-0.15, 0.15]`.

#### Sistema Imunológico Artificial — CLONALG

- **Anticorpo:** vetor real de dimensão `N-1`, com genes em `[0, 1]`.
- **Afinidade:** anticorpos com menor custo da função objetivo são considerados melhores.
- **Seleção:** são selecionados os melhores anticorpos da população.
- **Clonagem:** a quantidade de clones depende da posição do anticorpo no ranking; os mais bem avaliados recebem mais clones.
- **Hipermutação:** os genes dos clones podem sofrer perturbações gaussianas, com intensidade dependente do ranking, respeitando os limites `[0, 1]`.
- **Atualização:** população e clones são reunidos, ordenados pelo custo e truncados para manter o tamanho definido.

Parâmetros padrão no código: população de `20` anticorpos e seleção de até `5` pais. A intensidade da mutação varia com o ranking dos pais, e a probabilidade de mutação por gene também depende dessa intensidade.

### Protocolo experimental

A função `run_experiments` em `src/optimization/experiment.py` define a configuração padrão:

| Parâmetro | Valor padrão |
|---|---:|
| Instâncias | `4`, `8` e `16` |
| Execuções independentes por algoritmo e instância | `10` |
| Orçamento por execução | `3000` avaliações da função objetivo |
| Semente-base | `2026` |

Cada execução recebe uma semente derivada da semente-base, do tamanho da instância, do algoritmo e do número da execução. O número de avaliações é contado durante a inicialização e a produção de candidatos, permitindo acompanhar o progresso em função do orçamento efetivamente consumido, e não apenas do número de iterações.

O experimento registra por execução o melhor custo, a média e o máximo de perguntas, a quantidade de nós, a viabilidade, o número de avaliações, o tempo de execução e a semente utilizada. Para cada combinação de instância e algoritmo, também calcula melhor valor, média, desvio-padrão e taxa de viabilidade.

A comparação deve utilizar o mesmo conjunto de instâncias, a mesma função objetivo e o mesmo orçamento de avaliações para os três métodos. O mínimo de **10 execuções independentes** deve ser mantido na avaliação final; valores menores são adequados apenas para testes rápidos e geram um aviso no experimento.

### Resultados da otimização

A execução do experimento gera a seguinte organização:

```text
results/
├── tables/
│   ├── runs.csv
│   └── summary.csv
├── figures/
│   ├── comparacao_n4.png
│   ├── comparacao_n8.png
│   ├── comparacao_n16.png
│   ├── convergencia_n4.png
│   ├── convergencia_n8.png
│   └── convergencia_n16.png
└── histories.json
```

| Arquivo | Conteúdo |
|---|---|
| `tables/runs.csv` | Uma linha por execução: instância, algoritmo, execução, semente, melhor custo, média e máximo de perguntas, nós, viabilidade, avaliações e tempo. |
| `tables/summary.csv` | Melhor custo, média, desvio-padrão e taxa de viabilidade por instância e algoritmo. |
| `histories.json` | Histórico do custo por avaliação para cada execução, utilizado na geração das curvas de convergência. |
| `figures/comparacao_nN.png` | Comparação das médias do custo por algoritmo para a instância `N`, com barras de desvio-padrão. |
| `figures/convergencia_nN.png` | Curvas médias de convergência *best-so-far* em função das avaliações da função objetivo, com faixa de desvio-padrão. |

Os históricos existentes são mesclados com os novos resultados usando instância, algoritmo, número da execução e semente como identificadores. Assim, uma execução com a mesma identificação substitui a entrada anterior correspondente no arquivo de histórico.

## Testes automatizados

Os testes disponíveis na estrutura atual podem ser executados a partir da raiz do repositório:

```bash
python -m unittest discover -s tests -v
```

O arquivo `tests/test_supervised.py` contém testes da parte de classificação, enquanto `tests/test_problem.py` contém testes relacionados ao problema de otimização.

## Entrega

```bash
git tag v1.0-submissao
git push origin v1.0-submissao
```