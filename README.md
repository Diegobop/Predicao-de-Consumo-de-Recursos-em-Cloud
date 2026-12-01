# Predição de Consumo de Recursos em Cloud

**Projeto Avaliativo da II Unidade — Inteligência Artificial (Ciência da Computação) — Grupo 7 — Tema 5**

Previsão do uso de **CPU** e de **memória** de tarefas executadas em um cluster de nuvem real do Google, com **Regressão Linear** e **Random Forest** em Python (Scikit-Learn).

![Python](https://img.shields.io/badge/Python-3.12%2B-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange)

---

## Sumário
- [O problema](#o-problema)
- [Dataset](#dataset)
- [Estrutura do repositório](#estrutura-do-repositório)
- [Como executar](#como-executar)
- [Metodologia](#metodologia)
- [Resultados](#resultados)
- [Conclusões e limitações](#conclusões-e-limitações)
- [Integrantes](#integrantes)
- [Referências](#referências)

## O problema
Em um cluster de nuvem, cada tarefa informa quanto de CPU e memória **solicita**, e o escalonador reserva esses recursos. Na prática, as tarefas usam bem menos do que pedem: neste dataset, **na mediana, uma tarefa usa só ~5% da CPU solicitada**. Prever o consumo **real** permite alocar mais tarefas por máquina com segurança, antecipar sobrecargas e reduzir custo e energia.

**Formulação:** regressão supervisionada. Para cada tarefa e janela de 5 minutos *t*, prever `cpu_rate(t)` e `mem_usage(t)` usando apenas informações disponíveis até *t−1*:
- histórico da tarefa (uso nas 3 janelas anteriores, médias e tendência);
- recursos solicitados, prioridade e classe de escalonamento;
- carga da máquina na janela anterior.

## Dataset
[Google Cluster Data](https://github.com/google/cluster-data), trace **clusterdata-2011-2** (29 dias, ~12.500 máquinas). Usamos a primeira partição (`part-00000-of-00500`) das tabelas:

| Tabela | Conteúdo | Linhas |
|---|---|---|
| `task_usage` | uso medido de cada tarefa a cada janela de 5 min | 2.520.773 |
| `task_events` | ciclo de vida das tarefas, prioridade e recursos solicitados | 450.146 |

A amostra cobre ~83 minutos do trace, com 4.852 jobs, 179.427 tarefas e 12.478 máquinas. Os valores de recursos são **normalizados** (0 a 1) pelo Google.

> Os dados **não estão no repositório**: o código baixa os arquivos (~96 MB) do Google Cloud Storage automaticamente na primeira execução e os salva em `data/`.

## Estrutura do repositório
```
.
├── notebooks/
│   └── Tema5_Consumo_Recursos_Cloud.ipynb   # notebook completo, já executado (gráficos e tabelas)
├── src/
│   └── tema5_consumo_cloud.py               # o mesmo fluxo como script Python
├── results/
│   ├── resultados_metricas.csv              # MAE, RMSE e R² de todos os modelos
│   ├── resultados_erro_por_faixa.csv        # erro por faixa de consumo de CPU
│   └── figuras/                             # 9 gráficos gerados
├── docs/
│   ├── Tema5_Grupo7_Documentacao.docx       # documentação do projeto
│   └── Tema5_Grupo7_Documentacao.pdf
├── data/                                    # criada na execução (ignorada pelo git)
├── requirements.txt
└── README.md
```

## Como executar

### Localmente
```bash
# 1. (opcional) criar um ambiente virtual
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/macOS

# 2. instalar as dependências
pip install -r requirements.txt

# 3a. rodar o script (a partir da raiz do repositório)
python src/tema5_consumo_cloud.py              # imprime as tabelas e salva os gráficos em results/figuras
python src/tema5_consumo_cloud.py --mostrar    # também abre cada gráfico em uma janela

# 3b. ou abrir o notebook
jupyter notebook notebooks/Tema5_Consumo_Recursos_Cloud.ipynb
```
A execução completa leva cerca de **4 minutos** (a maior parte é o treino do Random Forest).

### Google Colab
No Colab, use **Arquivo → Abrir notebook → GitHub**, cole o endereço deste repositório e abra `notebooks/Tema5_Consumo_Recursos_Cloud.ipynb`. Depois, use **Ambiente de execução → Executar tudo**. As bibliotecas já vêm instaladas no Colab.

## Metodologia
1. **Análise exploratória:** distribuições (muito assimétricas, com cauda longa), carga do cluster ao longo do tempo, correlações, consumo por prioridade e classe, solicitado × usado.
2. **Preparação:** filtragem das janelas padrão de 5 min (86,9% dos registros), agregação por tarefa e janela, criação de *lags* sem vazamento de informação (só se aceita a janela imediatamente anterior), contexto da máquina e junção com os recursos solicitados. Resultado: **1.696.946 exemplos com 24 atributos**.
3. **Divisão temporal:** treino nas janelas até o minuto 70 e teste nas posteriores, para não misturar passado e futuro.
4. **Modelos:**
   - **Persistência** (baseline): `ŷ(t) = y(t−1)`;
   - **Regressão Linear** com padronização: simples, rápida e interpretável;
   - **Random Forest** (100 árvores): captura relações não-lineares e interações e fornece a importância dos atributos.
5. **Métricas:** MAE, RMSE e R² no conjunto de teste.

## Resultados

| Alvo | Modelo | MAE | RMSE | R² |
|---|---|---|---|---|
| CPU | Persistência (t−1) | 0,00292 | 0,01204 | 0,856 |
| CPU | Regressão Linear | 0,00385 | 0,01170 | 0,864 |
| CPU | **Random Forest** | 0,00302 | **0,01096** | **0,881** |
| Memória | Persistência (t−1) | 0,00047 | 0,00389 | 0,988 |
| Memória | Regressão Linear | 0,00072 | 0,00360 | 0,990 |
| Memória | **Random Forest** | **0,00035** | **0,00213** | **0,996** |

- **Memória:** o Random Forest é o melhor em todas as métricas (MAE 24% menor e RMSE 45% menor que a persistência).
- **CPU:** o Random Forest tem o melhor RMSE e R² e reduz em ~21% o erro no 1% de tarefas com maior consumo, mas empata com a persistência no MAE geral, porque a maioria das tarefas quase não varia de uma janela para a outra.
- **Sem histórico** (só solicitação, prioridade e classe), a Regressão Linear explica pouco da CPU (R² = 0,24), enquanto o Random Forest chega a R² = 0,76.

<p align="center">
  <img src="results/figuras/07_previsto_vs_real.png" width="700" alt="Previsto x real">
</p>
<p align="center">
  <img src="results/figuras/08_importancia.png" width="800" alt="Importância dos atributos">
</p>

## Conclusões e limitações
- O **histórico recente** da tarefa é a informação mais importante para a previsão.
- A **memória** é muito mais previsível que a **CPU**.
- A **persistência** é um baseline forte em janelas de 5 min e deve ser sempre usada como comparação.

**Limitações:** usamos 1 de 500 partições (~83 min de 29 dias), sem sazonalidade diária; os valores são normalizados; o horizonte de previsão é de uma janela só; tarefas novas ficam sem histórico (*cold start*); e os hiperparâmetros não foram otimizados.

**Trabalhos futuros:** usar mais partições ou o trace de 2019 (BigQuery), validação cruzada temporal (`TimeSeriesSplit`), XGBoost/LightGBM, LSTM e previsão de vários passos à frente.

A análise completa está em [`docs/Tema5_Grupo7_Documentacao.pdf`](docs/Tema5_Grupo7_Documentacao.pdf).

## Integrantes
| Nome |
|---|
| Carlos Audre Santos |
| Diego Barbosa de Oliveira Pereira |
| Franck Patrick Hora Vasconcelos |
| Rafael Menezes Gonçalves |


Professor(a): Carlos Gustaavo Pereria Moraes · Apresentação: 04/12/2026

## Referências
- Google. *Google Cluster Data*. https://github.com/google/cluster-data
- Reiss, C.; Wilkes, J.; Hellerstein, J. L. *Google cluster-usage traces: format + schema*. Google Inc., 2011.
- Reiss, C. et al. *Heterogeneity and dynamicity of clouds at scale: Google trace analysis*. ACM SoCC, 2012.
- Breiman, L. *Random Forests*. Machine Learning, 45(1), 5–32, 2001.
- Pedregosa, F. et al. *Scikit-learn: Machine Learning in Python*. JMLR 12, 2825–2830, 2011.
- Hyndman, R. J.; Athanasopoulos, G. *Forecasting: Principles and Practice*. 3. ed. OTexts, 2021.
