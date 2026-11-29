# Identificação do dataset

- **Nome da base:** Maternal Health Risk.

- **Origem (UCI/Kaggle) e link:** UCI Machine Learning Repository, dataset nº 863. Disponível em: https://archive.ics.uci.edu/dataset/863/maternal+health+risk.

- **Autoria, quando disponível:** Marzia Ahmed (2020). O artigo associado à base, intitulado *Review and Analysis of Risk Factor of Maternal Health in Remote Area Using the Internet of Things (IoT)*, também possui como coautores M. A. Kashem, Mostafijur Rahman e S. Khatun.

- **Licença/condições de uso:** Creative Commons Attribution 4.0 International (CC BY 4.0). Permite compartilhamento e adaptação dos dados, inclusive para fins comerciais, desde que a autoria original seja devidamente creditada.

- **Data de obtenção:** 29/11/2026 (data de referência desta ficha e consulta à fonte oficial). A data exata do download original do arquivo deve ser confirmada pelo grupo.

- **Domínio / problema representado:** Saúde e Medicina. O dataset representa informações relacionadas à saúde materna durante a gestação, com o objetivo de classificar o nível de risco associado às condições fisiológicas da gestante. Os dados foram coletados em hospitais, clínicas comunitárias e serviços de saúde materna de regiões rurais de Bangladesh, utilizando um sistema de monitoramento baseado em IoT.

- **Quantidade de instâncias:** 1.014 registros no arquivo CSV utilizado no projeto. A página oficial da UCI informa 1.013 instâncias, existindo uma divergência de uma observação entre os metadados e o arquivo local.

- **Quantidade e descrição dos atributos:** 7 colunas, sendo 6 atributos preditores numéricos e 1 variável-alvo categórica:

  1. **Age:** idade da gestante, em anos.
  2. **SystolicBP:** pressão arterial sistólica, em mmHg.
  3. **DiastolicBP:** pressão arterial diastólica, em mmHg.
  4. **BS:** nível de glicose sanguínea, em mmol/L.
  5. **BodyTemp:** temperatura corporal, em graus Fahrenheit.
  6. **HeartRate:** frequência cardíaca, em batimentos por minuto (bpm).
  7. **RiskLevel:** classificação categórica do nível de risco materno durante a gestação.

- **Variável-alvo (classe):** `RiskLevel`.

- **Classes e distribuição:**
  
  - **Low risk:** 406 registros (40,04%).
  - **Mid risk:** 336 registros (33,14%).
  - **High risk:** 272 registros (26,82%).

  A distribuição apresenta predominância da classe `low risk`, mas sem concentração excessiva em uma única categoria.

- **Tipo de tarefa:** Classificação multiclasse supervisionada, com três categorias de saída.

- **Justificativa da escolha:** A base foi escolhida por representar um problema real da área da saúde, possuir atributos numéricos de diferentes naturezas e apresentar uma variável-alvo com três categorias. Sua estrutura permite investigar e comparar o comportamento de diferentes classificadores supervisionados, incluindo métodos baseados em árvores, distância, separação de classes e ensembles. Além disso, a quantidade de registros e a disponibilidade pública dos dados tornam possível realizar experimentos reproduzíveis com validação cruzada e avaliação em conjunto de teste.

- **Limitações conhecidas da coleta/base:**
  
  - A base possui quantidade relativamente limitada de registros, contendo 1.014 observações no arquivo utilizado.
  - Foram identificadas 562 duplicatas exatas, restando 452 combinações distintas de linhas.
  - Foram identificados 35 perfis de atributos preditores associados a classificações diferentes, indicando possíveis inconsistências na variável-alvo.
  - Não existem identificadores individuais que permitam determinar se registros repetidos representam pacientes diferentes ou duplicações de observações.
  - A coleta está associada a serviços de saúde de regiões rurais de Bangladesh, o que limita a generalização dos resultados para outras populações.
  - Foi identificado um valor atípico de 7 bpm no atributo `HeartRate`, cuja origem não pode ser determinada apenas pelos dados disponíveis.
  - A documentação não fornece informações suficientes sobre o processo completo de definição e validação das classes de risco.

- **Decisões de pré-processamento:**
  
  - Inspeção dos tipos de dados e dos intervalos dos atributos.
  - Verificação de valores ausentes, não sendo identificadas ocorrências no arquivo utilizado.
  - Identificação e registro das duplicatas exatas, sem remoção na primeira campanha experimental.
  - Utilização dos seis atributos numéricos como variáveis preditoras.
  - Utilização de `RiskLevel` como variável-alvo, sem necessidade de codificação manual das classes.
  - Divisão dos dados em treinamento (80%) e teste (20%), com 811 e 203 registros, respectivamente.
  - Seleção de hiperparâmetros por validação cruzada exclusivamente no conjunto de treinamento.
  - Investigação de escalonamento para KNN e SVM, permitindo comparar configurações com e sem transformação dos atributos.
  - Utilização de métricas macro (precisão, revocação e F1) para comparar o desempenho entre as três classes.
  - Recomendação de experimentos complementares com dados deduplicados e validação agrupada pelos atributos preditores, para investigar o impacto das observações repetidas e das classificações contraditórias.