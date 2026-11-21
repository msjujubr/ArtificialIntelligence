# Sistema de Classificação

![Python](https://img.shields.io/badge/Linguagem-Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![CSV](https://img.shields.io/badge/Formato-CSV-000000?style=for-the-badge&logo=csv&logoColor=white)
![DATA](https://img.shields.io/badge/Formato-DATA-000000?style=for-the-badge&logo=data&logoColor=white)



Este sistema consiste em utilizar **bases tabulares em `.csv` ou `.data`** para analise. Não há nomes de colunas, classes ou domínio fixos no código. A cada execução, o usuário escolhe o dataset e informa qual coluna representa a classe que o modelo deverá prever.

O programa compara cinco classificadores: Árvore de Decisão, KNN, SVM, Random Forest e AdaBoost.

## Pasta de bases de dados

Coloque na pasta `data/` os datasets tabulares que deseja analisar. O sistema reconhece datasets `.csv` e `.data`.

```text
.
└── data/
    ├── exemplo.data
    ├── meu_dataset.csv
    └── outro_dataset.data
```

### Convenções de leitura

| Opção | Comportamento padrão |
|---|---|
| dataset `.csv` | Primeira linha interpretada como cabeçalho. |
| dataset `.data` | Sem cabeçalho; colunas recebem nomes `atributo_1`, `atributo_2`, etc. |
| Separador | Detecção automática de vírgula, ponto e vírgula, TAB ou `|`. |
| Ausentes | Tokens comuns como vazio, `?`, `NA`, `N/A` e `null` são tratados como ausentes. |

_Se a convenção do dataset for diferente, utilize `--header` e `--separator` para informar o formato correto. O programa mostra uma prévia da tabela antes de solicitar a variável-alvo._


O sistema não identifica automaticamente qual coluna é a variável-alvo. Essa seleção deve ser informada pelo usuário durante a execução ou por `--target`.

Cada dataset usado neste projeto, há uma cópia do dataset `ficha_dataset_template.md`, com registros da origem, autoria, licença/condições de uso, domínio, quantidade de instâncias, atributos, variável-alvo e justificativa.


## Instalação e Execução

Para instalação das dependências (recomenda-se Python 3.10 ou superior):
```bash
python -m venv .venv
source .venv/bin/activate      # Linux/macOS
# .venv\Scripts\activate       # Windows
pip install -r requirements.txt
```

Para testar o sistema:

```bash
python -m unittest discover -s tests -v
```

### Execução interativa

Na raiz do projeto:

```bash
python run.py
```

O sistema:

1. procura datasets `.csv` e `.data` em `data/`;
2. se houver mais de um, permite escolher o dataset;
3. carrega os dados e exibe uma prévia;
4. lista as colunas e pede que o usuário selecione a variável-alvo;
5. executa a EDA, o pré-processamento, o ajuste dos modelos e a avaliação;
6. salva os resultados em `results/<nome-dataset>/`.

A coluna-alvo é a coluna que contém a resposta conhecida (classe) de cada registro. Por exemplo, em uma base de espécies de flores, é a coluna que contém o nome da espécie. O usuário precisa escolhê-la e conter pelo menos duas classes.

Cada coluna precisa ter amostras suficientes para a divisão estratificada e validação cruzada. Uma base pequena pode não ser adequada.

### Execução por parâmetros

Também é possível executar sem interação, informando dataset e alvo:

```bash
python run.py --file meu_dataset.csv --target classe
```

A coluna-alvo pode ser informada pelo nome ou pelo índice começando em 1.

Exemplos:

```bash
python run.py --file iris.data --target 5 --header absent --separator comma
python run.py --file clientes.csv --target inadimplente --header present --separator semicolon
```

Quando uma coluna contém códigos numéricos que representam categorias (por exemplo, `sexo` codificado como `0` e `1`), informe-a em `--categorical-cols` para que o sistema não trate esses códigos como uma escala numérica:

```bash
python run.py --file clientes.csv --target inadimplente --categorical-cols sexo,regiao
```

### **Parâmetros disponíveis:**
| Parâmetro | Descrição |
|---|---|
| `--file` | Nome/caminho do dataset `.csv` ou `.data`. Se omitido, seleciona automaticamente se houver um único dataset ou lista as opções. |
| `--target` | Nome ou índice (1-based) da coluna-alvo. Se omitido, pergunta durante a execução. |
| `--header` | `auto`, `present` ou `absent`. `auto` assume cabeçalho em `.csv` e ausência em `.data`. |
| `--separator` | `auto`, `comma`, `semicolon`, `tab`, `pipe` ou `whitespace`. |
| `--drop-cols` | Colunas que devem ser ignoradas, separadas por vírgula. Ex.: `--drop-cols id,codigo`. |
| `--categorical-cols` | Colunas que devem ser tratadas como categorias mesmo quando aparecem como números. Ex.: `--categorical-cols sexo,regiao`. |
| `--test-size` | Proporção separada para teste; padrão `0.20`. |
| `--seed` | Semente aleatória; padrão `42`. |
| `--cv-folds` | Número desejado de folds; padrão `5`. O sistema reduz esse valor se uma classe tiver poucas amostras. |
| `--jobs` | Processos paralelos do GridSearchCV; padrão `1`. |
| `--output` | Pasta de saída personalizada. |

## Pré-processamento e Experimentação

### Pré-processamento 
O sistema identifica tipos de atributos a partir dos dados carregados:

- **Atributos numéricos:** valores ausentes são preenchidos pela mediana, estimada dentro de cada fold de treino.
- **Atributos categóricos:** valores ausentes são preenchidos pela categoria mais frequente e as categorias são convertidas por One-Hot Encoding.
- **Códigos categóricos numéricos:** podem ser indicados manualmente com `--categorical-cols`; isso evita interpretar códigos como 1, 2 e 3 como medidas contínuas.
- **KNN e SVM:** são avaliados com e sem `StandardScaler`. O escalonamento está dentro do Pipeline e é ajustado somente nos dados de treino de cada fold. O SVM possui limite de iterações e os avisos de convergência são registrados, pois dados sem escala podem dificultar o ajuste.
- **Árvore, Random Forest e AdaBoost:** usam imputação/codificação, sem escalonamento adicional.
- **Valores ausentes no alvo:** registros sem classe conhecida são removidos, porque não podem ser usados em aprendizado supervisionado.
- **Colunas inteiramente vazias:** são removidas, pois não possuem informação para imputação.
- **Duplicatas:** são contabilizadas na EDA, mas não são removidas automaticamente.

Colunas identificadoras, como `id`, não são removidas automaticamente: dependendo do dataset, podem ou não ter valor preditivo. Quando não forem relevantes, informe-as em `--drop-cols`.

### Modelos e hiperparâmetros

| Modelo | Parâmetros avaliados |
|---|---|
| Decision Tree | `criterion`: gini/entropy; `max_depth`: None/5; `min_samples_leaf`: 1/2. |
| KNN | Três valores de `k` (adaptados ao tamanho do treino); distância Manhattan/Euclidiana; com e sem escalonamento. |
| SVM | kernels linear/RBF; `C`: 0.1/1; `gamma`: scale no RBF; com e sem escalonamento. |
| Random Forest | `n_estimators`: 50/100/200; `max_depth`: None/5/10; `min_samples_leaf`: 1/2. |
| AdaBoost | `n_estimators`: 50/100/200; `learning_rate`: 0.01/0.1/1.0. |

Os cinco métodos usam a mesma divisão treino/teste, o mesmo esquema de validação cruzada e F1 macro para selecionar hiperparâmetros. O AdaBoost treina estimadores sequencialmente, aumentando a influência relativa de exemplos anteriormente classificados incorretamente. Random Forest treina árvores com aleatoriedade e agrega suas previsões por votação.

### Protocolo Experimental

- Divisão estratificada em treino (80%) e teste reservado (20%), por padrão.
- Validação cruzada estratificada no treino, com até cinco folds.
- Hiperparâmetros selecionados com GridSearchCV e `f1_macro`.
- Imputação, codificação e escalonamento executados dentro de `Pipeline`, evitando vazamento entre folds.
- O conjunto de teste é utilizado uma única vez para avaliação final, depois do ajuste.
- São informadas acurácia, precisão macro, revocação macro e F1 macro.

_Para bases muito pequenas ou com classes raras, o programa pode reduzir o número de folds ou interromper a execução com uma mensagem explicando que não há amostras suficientes para uma divisão estratificada válida._ 


## Resultados e TestesGerados

Para cada base, os resultados são salvos numa pasta separada:

```text
results/<dataset>/
├── eda/
│   ├── perfil_base.txt
│   ├── distribuicao_classes.csv
│   ├── valores_ausentes.csv
│   ├── tipos_variaveis.csv
│   ├── estatisticas_descritivas.csv
│   └── gráficos exploratórios (.png)
├── tables/
│   ├── cv_resumo.csv
│   ├── avisos_convergencia.txt      # criado quando houver problemas 
│   ├── cv_resultados_<modelo>.csv
│   ├── metricas_teste.csv
│   ├── relatorio_classificacao_<modelo>.csv
│   └── matriz_confusao_<modelo>.csv
├── figures/
│   ├── comparacao_modelos_teste.png
│   ├── matrizes de confusão (.png, até 30 classes)
│   ├── arvore_decisao_otima.png
│   └── importâncias de atributos (.png)
├── models/
│   ├── <modelo>.joblib
│   ├── melhor_modelo.joblib
│   └── melhor_modelo.json
└── protocolo_experimental.json
```

_Se a variável-alvo tiver mais de 30 classes, as matrizes de confusão completas são salvas em CSV, mas a versão gráfica é omitida para evitar uma figura ilegível. A árvore é exibida com profundidade limitada para manter sua visualização compreensível; as regras são exportadas em TXT._


## Estrutura do projeto e Observações

```text
.
├── README.md
├── requirements.txt
├── run.py
├── data/
│   ├── README.md
│   └── dataset.data              # dataset-exemplo 
├── src/
│   └── supervised/
│       ├── data_loader.py        # descoberta e leitura .csv/.data
│       ├── eda.py                # EDA independente do domínio
│       ├── models.py             # pré-processamento e cinco modelos
│       └── train.py              # experimentação e resultados
├── results/
└── tests/
    └── test_supervised.py
```
- A inferência automática de tipos é baseada nos valores armazenados. Quando números representam categorias (em vez de medidas), configure `--categorical-cols`.
- Categorias com milhares de valores distintos podem gerar muitas colunas no One-Hot Encoding e aumentar memória/tempo.
- Colunas de data e hora são lidas conforme o parser do pandas; para usá-las como atributos numéricos temporais, pode ser necessário transformá-las previamente.