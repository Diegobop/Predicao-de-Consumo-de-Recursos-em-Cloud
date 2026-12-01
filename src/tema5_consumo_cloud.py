#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Tema 5 — Predição de Consumo de Recursos em Cloud (Grupo 7)
Projeto Avaliativo da II Unidade — Inteligência Artificial

Prevê o uso de CPU e de memória de tarefas do Google Cluster Data (trace 2011)
com Regressão Linear e Random Forest, comparando com um baseline de persistência.

Uso (a partir da raiz do repositório):
    python src/tema5_consumo_cloud.py            # salva os gráficos em results/figuras
    python src/tema5_consumo_cloud.py --mostrar  # também abre cada gráfico em uma janela

Este script tem o mesmo conteúdo do notebook notebooks/Tema5_Consumo_Recursos_Cloud.ipynb.
"""
import sys

MOSTRAR = "--mostrar" in sys.argv

if not MOSTRAR:
    import matplotlib
    matplotlib.use("Agg")   # gera os gráficos direto em arquivo, sem abrir janelas


def mostrar():
    """Exibe o gráfico atual (com --mostrar) ou só fecha a figura, que já foi salva em disco."""
    import matplotlib.pyplot as plt
    if MOSTRAR:
        plt.show()
    plt.close("all")


# ============================================================================
# 1. Configuração e download dos dados
# ============================================================================

# Bibliotecas usadas no projeto
import os, time, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sns.set_theme(style="whitegrid")
pd.set_option("display.float_format", lambda v: f"{v:,.5f}")
RANDOM_STATE = 42   # semente fixa para reprodutibilidade

# Pastas do repositório: dados baixados, figuras e tabelas de resultado
ROOT = Path(__file__).resolve().parent.parent   # raiz do repositório
DATA = ROOT / "data"
RES  = ROOT / "results"
FIG  = RES / "figuras"
for pasta in (DATA, FIG):
    pasta.mkdir(parents=True, exist_ok=True)

# O trace está publicamente disponível no Google Cloud Storage (bucket clusterdata-2011-2).
# Baixamos apenas a primeira partição de cada tabela (~95 MB no total).
BASE = "https://commondatastorage.googleapis.com/clusterdata-2011-2"
ARQUIVOS = {
    DATA / "task_usage_00000.csv.gz":  f"{BASE}/task_usage/part-00000-of-00500.csv.gz",
    DATA / "task_events_00000.csv.gz": f"{BASE}/task_events/part-00000-of-00500.csv.gz",
}
for destino, url in ARQUIVOS.items():
    if not os.path.exists(destino):          # evita baixar de novo
        print("Baixando", url)
        urllib.request.urlretrieve(url, destino)
    print(destino.relative_to(ROOT), f"{os.path.getsize(destino)/1e6:.1f} MB")


# ============================================================================
# 2. Carga e entendimento do dataset
# ============================================================================

COLS_USAGE = ["start_time", "end_time", "job_id", "task_index", "machine_id",
              "cpu_rate", "mem_usage", "assigned_mem", "unmapped_cache", "page_cache",
              "max_mem", "disk_io_time", "disk_space", "max_cpu", "max_disk_io",
              "cpi", "mai", "sample_portion", "agg_type", "sampled_cpu"]
COLS_EVENTS = ["time", "missing_info", "job_id", "task_index", "machine_id", "event_type",
               "user", "sched_class", "priority", "cpu_request", "mem_request",
               "disk_request", "diff_machine"]

usage  = pd.read_csv(DATA / "task_usage_00000.csv.gz",  header=None, names=COLS_USAGE)
events = pd.read_csv(DATA / "task_events_00000.csv.gz", header=None, names=COLS_EVENTS)
print("task_usage :", usage.shape)
print("task_events:", events.shape)
print(usage.head(), end='\n\n')

# Tempos estão em microssegundos. Convertemos para minutos desde o início do trace
usage["inicio_min"] = usage["start_time"] / 60e6
usage["duracao_s"]  = (usage["end_time"] - usage["start_time"]) / 1e6
print(f"Período coberto: {usage.inicio_min.min():.1f} a {usage.inicio_min.max():.1f} min")
print("Jobs distintos   :", usage.job_id.nunique())
print("Tarefas distintas:", usage.groupby(['job_id','task_index']).ngroups)
print("Máquinas         :", usage.machine_id.nunique())
print(usage["duracao_s"].describe(), end='\n\n')

# Valores ausentes por coluna (%)
print((usage.isna().mean() * 100).round(3).to_frame("% ausente").T, end='\n\n')


# ============================================================================
# 3. Análise exploratória (EDA)
# ============================================================================


# ----------------------------------------------------------------------------
# 3.1 Distribuição das variáveis-alvo
# ----------------------------------------------------------------------------

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(usage["cpu_rate"], bins=100, ax=ax[0], color="tab:blue")
ax[0].set(title="Uso médio de CPU por medição", xlabel="CPU (núcleos normalizados)", yscale="log")
sns.histplot(usage["mem_usage"], bins=100, ax=ax[1], color="tab:orange")
ax[1].set(title="Uso de memória por medição", xlabel="Memória (normalizada)", yscale="log")
plt.tight_layout(); plt.savefig(FIG / "01_distribuicao_alvos.png", dpi=120); mostrar()

print(usage[["cpu_rate", "mem_usage", "max_cpu", "max_mem", "page_cache", "cpi"]].describe(
    percentiles=[.5, .9, .99]).T, end='\n\n')


# ----------------------------------------------------------------------------
# 3.2 Carga agregada do cluster ao longo do tempo
# ----------------------------------------------------------------------------

# Soma do uso de todas as tarefas em cada janela de 5 min = carga total observada nessa partição
usage["janela"] = (usage["start_time"] // 300e6).astype(int)   # índice da janela de 5 min
carga = usage.groupby("janela")[["cpu_rate", "mem_usage"]].sum()
carga.index = carga.index * 5   # minutos

fig, ax1 = plt.subplots(figsize=(11, 4))
ax1.plot(carga.index, carga.cpu_rate, marker="o", label="CPU total")
ax1.set(xlabel="Minutos desde o início do trace", ylabel="CPU total (normalizada)")
ax2 = ax1.twinx()
ax2.plot(carga.index, carga.mem_usage, marker="s", color="tab:orange", label="Memória total")
ax2.set_ylabel("Memória total (normalizada)")
fig.legend(loc="lower left", bbox_to_anchor=(0.07, 0.15)); plt.title("Carga agregada por janela de 5 minutos")
plt.tight_layout(); plt.savefig(FIG / "02_carga_temporal.png", dpi=120); mostrar()


# ----------------------------------------------------------------------------
# 3.3 Correlação entre as métricas de uso
# ----------------------------------------------------------------------------

cols_corr = ["cpu_rate", "max_cpu", "sampled_cpu", "mem_usage", "assigned_mem", "max_mem",
             "page_cache", "unmapped_cache", "disk_io_time", "disk_space", "cpi", "mai"]
corr = usage[cols_corr].corr(method="spearman")
plt.figure(figsize=(9, 7))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Correlação de Spearman entre métricas de uso")
plt.tight_layout(); plt.savefig(FIG / "03_correlacao.png", dpi=120); mostrar()


# ----------------------------------------------------------------------------
# 3.4 Consumo por prioridade e classe de escalonamento
# ----------------------------------------------------------------------------

# Pegamos, para cada tarefa, o último registro com recursos solicitados (evento SUBMIT/SCHEDULE etc.)
req = (events.dropna(subset=["cpu_request", "mem_request"])
             .sort_values("time")
             .groupby(["job_id", "task_index"], as_index=False)
             .last()[["job_id", "task_index", "priority", "sched_class",
                      "cpu_request", "mem_request", "disk_request"]])
print("Tarefas com informação de solicitação:", len(req))

u_req = usage.merge(req, on=["job_id", "task_index"], how="inner")
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
sns.boxplot(data=u_req, x="priority", y="cpu_rate", ax=ax[0], showfliers=False)
ax[0].set(title="CPU por prioridade (sem outliers)", ylabel="CPU")
sns.boxplot(data=u_req, x="sched_class", y="mem_usage", ax=ax[1], showfliers=False)
ax[1].set(title="Memória por classe de escalonamento (sem outliers)", ylabel="Memória")
plt.tight_layout(); plt.savefig(FIG / "04_prioridade_classe.png", dpi=120); mostrar()


# ----------------------------------------------------------------------------
# 3.5 Solicitado × usado
# ----------------------------------------------------------------------------

amostra = u_req.sample(20000, random_state=RANDOM_STATE)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].scatter(amostra.cpu_request, amostra.cpu_rate, s=3, alpha=.3)
ax[0].plot([0, .5], [0, .5], "r--", label="usado = solicitado"); ax[0].legend()
ax[0].set(xlabel="CPU solicitada", ylabel="CPU usada", xlim=(0, .5), ylim=(0, .5), title="CPU")
ax[1].scatter(amostra.mem_request, amostra.mem_usage, s=3, alpha=.3, color="tab:orange")
ax[1].plot([0, .2], [0, .2], "r--"); ax[1].set(xlabel="Memória solicitada", ylabel="Memória usada",
                                             xlim=(0, .2), ylim=(0, .2), title="Memória")
plt.tight_layout(); plt.savefig(FIG / "05_solicitado_vs_usado.png", dpi=120); mostrar()

razao = (u_req.cpu_rate / u_req.cpu_request.replace(0, np.nan)).median()
print(f"Mediana de (CPU usada / CPU solicitada): {razao:.2f}")


# ============================================================================
# 4. Preparação dos dados e engenharia de atributos
# ============================================================================

df = usage[(usage.duracao_s >= 290) & (usage.duracao_s <= 310)].copy()   # janelas padrão de 5 min
df = df.dropna(subset=["cpu_rate", "mem_usage"])
print("Medições após filtro de janela:", len(df), f"({len(df)/len(usage):.1%} do total)")

METRICAS = ["cpu_rate", "max_cpu", "mem_usage", "max_mem", "assigned_mem",
            "page_cache", "cpi", "disk_io_time"]
df = (df.groupby(["job_id", "task_index", "janela"], as_index=False)
        .agg({**{m: "mean" for m in METRICAS}, "machine_id": "last"}))
df = df.sort_values(["job_id", "task_index", "janela"]).reset_index(drop=True)
print("Linhas (tarefa × janela):", len(df))

g = df.groupby(["job_id", "task_index"])

# Lags: valores das janelas anteriores da MESMA tarefa
for k in (1, 2, 3):
    gap = df["janela"] - g["janela"].shift(k)          # distância real em janelas
    for m in (METRICAS if k == 1 else ["cpu_rate", "mem_usage"]):
        col = g[m].shift(k)
        df[f"{m}_lag{k}"] = col.where(gap == k)       # só aceita se a janela é a k-ésima anterior

# Estatísticas do histórico recente
df["cpu_media3"] = df[["cpu_rate_lag1", "cpu_rate_lag2", "cpu_rate_lag3"]].mean(axis=1)
df["mem_media3"] = df[["mem_usage_lag1", "mem_usage_lag2", "mem_usage_lag3"]].mean(axis=1)
df["cpu_delta"]  = df["cpu_rate_lag1"] - df["cpu_rate_lag2"]
df["mem_delta"]  = df["mem_usage_lag1"] - df["mem_usage_lag2"]

# Contexto da máquina na janela anterior (quantas tarefas e quanta CPU total)
maq = (df.groupby(["machine_id", "janela"])
         .agg(maq_n_tarefas=("cpu_rate", "size"), maq_cpu_total=("cpu_rate", "sum"))
         .reset_index())
maq["janela"] += 1   # valor de t-1 fica disponível em t
df = df.merge(maq, on=["machine_id", "janela"], how="left")

# Recursos solicitados, prioridade e classe
df = df.merge(req, on=["job_id", "task_index"], how="left")
df["minuto"] = df["janela"] * 5

FEATURES = ([f"{m}_lag1" for m in METRICAS]
            + ["cpu_rate_lag2", "cpu_rate_lag3", "mem_usage_lag2", "mem_usage_lag3",
               "cpu_media3", "mem_media3", "cpu_delta", "mem_delta",
               "maq_n_tarefas", "maq_cpu_total",
               "cpu_request", "mem_request", "disk_request", "priority", "sched_class",
               "minuto"])
ALVOS = ["cpu_rate", "mem_usage"]

# Exigimos ao menos 3 janelas de histórico completo da tarefa e dados de solicitação
base = df.dropna(subset=["cpu_rate_lag3", "mem_usage_lag3", "cpu_request"]).copy()
base[FEATURES] = base[FEATURES].fillna(0)      # poucos NaN restantes (ex.: CPI ausente)
print("Exemplos para modelagem:", len(base), "| atributos:", len(FEATURES))
print(base[FEATURES + ALVOS].describe().T[["mean", "std", "min", "50%", "max"]], end='\n\n')


# ----------------------------------------------------------------------------
# Divisão treino/teste temporal
# ----------------------------------------------------------------------------

corte = base["minuto"].quantile(0.70)
treino = base[base.minuto <= corte]
teste  = base[base.minuto > corte]
print(f"Corte temporal: minuto {corte:.0f}")
print(f"Treino: {len(treino):,} linhas | Teste: {len(teste):,} linhas")

# Para manter o tempo de execução baixo (ex.: no Colab), usamos uma amostra do treino
treino_s = treino.sample(min(300_000, len(treino)), random_state=RANDOM_STATE)
X_tr, X_te = treino_s[FEATURES], teste[FEATURES]


# ============================================================================
# 5. Modelagem
# ============================================================================

def avaliar(nome, alvo, y_true, y_pred):
    # Calcula as métricas de regressão e devolve um dicionário (uma linha da tabela)
    return {"alvo": alvo, "modelo": nome,
            "MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
            "R2": r2_score(y_true, y_pred)}

resultados, modelos, previsoes = [], {}, {}
LAG_DO_ALVO = {"cpu_rate": "cpu_rate_lag1", "mem_usage": "mem_usage_lag1"}

for alvo in ALVOS:
    y_tr, y_te = treino_s[alvo], teste[alvo]

    # 1) Baseline de persistência
    resultados.append(avaliar("Persistência (t-1)", alvo, y_te, teste[LAG_DO_ALVO[alvo]]))

    # 2) Regressão Linear
    t0 = time.time()
    lr = make_pipeline(StandardScaler(), LinearRegression()).fit(X_tr, y_tr)
    p = lr.predict(X_te)
    resultados.append(avaliar("Regressão Linear", alvo, y_te, p) | {"tempo_s": time.time() - t0})
    modelos[(alvo, "lr")], previsoes[(alvo, "lr")] = lr, p

    # 3) Random Forest
    t0 = time.time()
    rf = RandomForestRegressor(n_estimators=100, min_samples_leaf=5, max_features=0.5,
                               n_jobs=-1, random_state=RANDOM_STATE).fit(X_tr, y_tr)
    p = rf.predict(X_te)
    resultados.append(avaliar("Random Forest", alvo, y_te, p) | {"tempo_s": time.time() - t0})
    modelos[(alvo, "rf")], previsoes[(alvo, "rf")] = rf, p

tabela = pd.DataFrame(resultados)
print(tabela, end='\n\n')


# ----------------------------------------------------------------------------
# 5.1 Cenário sem histórico (apenas o que é conhecido na submissão)
# ----------------------------------------------------------------------------

F_SUB = ["cpu_request", "mem_request", "disk_request", "priority", "sched_class", "minuto"]
res_sub = []
for alvo in ALVOS:
    y_tr, y_te = treino_s[alvo], teste[alvo]
    lr0 = make_pipeline(StandardScaler(), LinearRegression()).fit(treino_s[F_SUB], y_tr)
    rf0 = RandomForestRegressor(n_estimators=100, min_samples_leaf=5, n_jobs=-1,
                                random_state=RANDOM_STATE).fit(treino_s[F_SUB], y_tr)
    res_sub.append(avaliar("Regressão Linear (sem histórico)", alvo, y_te, lr0.predict(teste[F_SUB])))
    res_sub.append(avaliar("Random Forest (sem histórico)",    alvo, y_te, rf0.predict(teste[F_SUB])))
print(pd.DataFrame(res_sub), end='\n\n')


# ============================================================================
# 6. Avaliação e interpretação dos resultados
# ============================================================================


# ----------------------------------------------------------------------------
# 6.1 Comparação das métricas
# ----------------------------------------------------------------------------

todas = pd.concat([tabela, pd.DataFrame(res_sub)], ignore_index=True)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
for i, alvo in enumerate(ALVOS):
    t = todas[todas.alvo == alvo].sort_values("MAE", ascending=False)
    ax[i].barh(t.modelo, t.MAE, color="tab:blue" if alvo == "cpu_rate" else "tab:orange")
    for y, v in enumerate(t.MAE): ax[i].text(v, y, f" {v:.5f}", va="center", fontsize=8)
    ax[i].set(title=f"MAE no teste — {alvo}", xlabel="MAE (menor é melhor)")
plt.tight_layout(); plt.savefig(FIG / "06_comparacao_mae.png", dpi=120); mostrar()

# Variação do erro do Random Forest em relação à persistência (negativo = RF erra menos)
for alvo in ALVOS:
    t = tabela[tabela.alvo == alvo].set_index("modelo")
    for met in ("MAE", "RMSE"):
        var = t.loc["Random Forest", met] / t.loc["Persistência (t-1)", met] - 1
        print(f"{alvo:9s} {met:4s}: Random Forest {var:+.1%} em relação à persistência")


# ----------------------------------------------------------------------------
# 6.2 Previsto × real (conjunto de teste)
# ----------------------------------------------------------------------------

idx = np.random.RandomState(RANDOM_STATE).choice(len(teste), 15000, replace=False)
fig, ax = plt.subplots(2, 2, figsize=(11, 9))
for i, alvo in enumerate(ALVOS):
    y = teste[alvo].values[idx]
    for j, (k, nome) in enumerate([("lr", "Regressão Linear"), ("rf", "Random Forest")]):
        p = previsoes[(alvo, k)][idx]
        lim = np.quantile(y, 0.995)
        ax[i, j].scatter(y, p, s=3, alpha=.3)
        ax[i, j].plot([0, lim], [0, lim], "r--")
        ax[i, j].set(xlim=(0, lim), ylim=(0, lim), xlabel="Real", ylabel="Previsto",
                     title=f"{nome} — {alvo}  (R²={r2_score(teste[alvo], previsoes[(alvo,k)]):.3f})")
plt.tight_layout(); plt.savefig(FIG / "07_previsto_vs_real.png", dpi=120); mostrar()


# ----------------------------------------------------------------------------
# 6.3 Importância dos atributos (Random Forest)
# ----------------------------------------------------------------------------

fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
for i, alvo in enumerate(ALVOS):
    imp = pd.Series(modelos[(alvo, "rf")].feature_importances_, index=FEATURES).nlargest(12)
    imp.sort_values().plot.barh(ax=ax[i], color="tab:green")
    ax[i].set(title=f"Importância (impureza) — {alvo}", xlabel="importância")
plt.tight_layout(); plt.savefig(FIG / "08_importancia.png", dpi=120); mostrar()


# ----------------------------------------------------------------------------
# 6.4 Coeficientes da Regressão Linear (atributos padronizados)
# ----------------------------------------------------------------------------

coef = pd.DataFrame({alvo: modelos[(alvo, "lr")][-1].coef_ for alvo in ALVOS}, index=FEATURES)
print(coef.reindex(coef["cpu_rate"].abs().sort_values(ascending=False).index).head(10), end='\n\n')


# ----------------------------------------------------------------------------
# 6.5 Erro por faixa de consumo
# ----------------------------------------------------------------------------

# Onde os modelos erram mais? Agrupamos o teste por quantis do uso real de CPU
faixa = pd.qcut(teste["cpu_rate"], q=[0, .5, .9, .99, 1],
                labels=["0–50%", "50–90%", "90–99%", "99–100%"])
erro = pd.DataFrame({
    "Persistência": (teste["cpu_rate"] - teste["cpu_rate_lag1"]).abs(),
    "Regressão Linear": np.abs(teste["cpu_rate"] - previsoes[("cpu_rate", "lr")]),
    "Random Forest": np.abs(teste["cpu_rate"] - previsoes[("cpu_rate", "rf")]),
}).groupby(faixa, observed=True).mean()
print(erro, end='\n\n')


# ----------------------------------------------------------------------------
# 6.6 Previsão para a carga total do cluster
# ----------------------------------------------------------------------------

# Somando as previsões por janela, obtemos a previsão da carga total (visão do operador do cluster)
agg = teste.assign(prev_rf=previsoes[("cpu_rate", "rf")],
                   prev_lr=previsoes[("cpu_rate", "lr")]).groupby("minuto")[
                   ["cpu_rate", "prev_rf", "prev_lr", "cpu_rate_lag1"]].sum()
ax = agg.plot(marker="o", figsize=(10, 4), style=["-", "-", "-", ":"])
ax.set(title="CPU total no período de teste: real × previsto", xlabel="minuto", ylabel="CPU total")
ax.legend(["Real", "Random Forest", "Regressão Linear", "Persistência (t-1)"])
plt.tight_layout(); plt.savefig(FIG / "09_carga_total_prevista.png", dpi=120); mostrar()
erro_rel = (agg.prev_rf - agg.cpu_rate).abs() / agg.cpu_rate
print(f"Erro relativo médio na carga total (RF): {erro_rel.mean():.2%}")
erro_pers = (agg.cpu_rate_lag1 - agg.cpu_rate).abs() / agg.cpu_rate
print(f"Erro relativo médio na carga total (persistência): {erro_pers.mean():.2%}")

# Salva as tabelas de resultado para uso na documentação
todas.to_csv(RES / "resultados_metricas.csv", index=False)
erro.to_csv(RES / "resultados_erro_por_faixa.csv")
print("Tabelas salvas em results/ e gráficos em results/figuras/")


# ============================================================================
# 7. Conclusões, vantagens e limitações
# ============================================================================
