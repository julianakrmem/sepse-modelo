"""Modelo de alerta precoce de sepse em UTI — fase 1, com a base aberta.

Roda igual na base de demonstração (aberta, 100 pacientes) e na base
completa do MIMIC-IV, que Juliana baixa depois do credenciamento no
PhysioNet. O termo de uso da base completa proíbe compartilhar o dado,
então o código é dela e roda no computador dela.

Desenho, seguindo a proposta do trabalho:
- adultos em UTI, primeiras 24 horas de internação;
- variáveis: sinais vitais e exames, com valor, variação e tendência;
- desfecho: diagnóstico de sepse na internação (CID-9 038, 995.91,
  995.92, 785.52; CID-10 A40, A41, R65.2);
- modelos: Regressão Logística, Random Forest e Gradient Boosting;
- comparadores clínicos: qSOFA e SOFA simplificado, calculados das
  mesmas primeiras 24 horas;
- métricas: AUROC, sensibilidade, especificidade, valor preditivo
  positivo e calibração, com validação cruzada estratificada;
- explicabilidade: SHAP no modelo de árvores.

Limite declarado: a base aberta tem 100 pacientes e 140 internações de
UTI. O resultado é prova de conceito do encanamento, não desempenho
clínico. O desfecho por CID é o diagnóstico registrado na alta, não o
momento do início da sepse, então isto classifica a internação, e não
prediz com antecedência de horas como a proposta descreve.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).parent / "dados" / "mimic-iv-clinical-database-demo-2.2"
JANELA_HORAS = 24

# itemid do chartevents -> nome da variável
SINAIS = {
    220045: "frequencia_cardiaca",
    220210: "frequencia_respiratoria",
    220277: "saturacao_o2",
    220179: "pressao_sistolica",
    220181: "pressao_media",
    223761: "temperatura_f",
    223762: "temperatura_c",
}

# itemid do labevents -> nome da variável
EXAMES = {
    50813: "lactato",
    50912: "creatinina",
    51265: "plaquetas",
    51301: "leucocitos",
    50885: "bilirrubina",
    51006: "ureia",
    50983: "sodio",
    50971: "potassio",
    50931: "glicose",
    51222: "hemoglobina",
}

# faixas fisiologicamente plausíveis; fora disso é erro de registro
FAIXAS = {
    "frequencia_cardiaca": (20, 250),
    "frequencia_respiratoria": (4, 60),
    "saturacao_o2": (50, 100),
    "pressao_sistolica": (40, 300),
    "pressao_media": (20, 200),
    "temperatura": (30, 43),
    "lactato": (0.1, 30),
    "creatinina": (0.1, 20),
    "plaquetas": (5, 2000),
    "leucocitos": (0.1, 200),
    "bilirrubina": (0.1, 60),
    "ureia": (1, 300),
    "sodio": (100, 180),
    "potassio": (1.5, 9),
    "glicose": (20, 1000),
    "hemoglobina": (3, 25),
}


def eh_sepse(codigo: str, versao: int) -> bool:
    if versao == 10:
        return codigo.startswith(("A40", "A41", "R652"))
    return codigo.startswith(("038", "99591", "99592", "78552"))


def carregar_coorte() -> pd.DataFrame:
    icu = pd.read_csv(BASE / "icu" / "icustays.csv.gz", parse_dates=["intime", "outtime"])
    pacientes = pd.read_csv(BASE / "hosp" / "patients.csv.gz")
    diag = pd.read_csv(BASE / "hosp" / "diagnoses_icd.csv.gz", dtype={"icd_code": str})
    diag["sepse"] = [eh_sepse(c, v) for c, v in zip(diag["icd_code"], diag["icd_version"])]
    hadm_sepse = set(diag.loc[diag["sepse"], "hadm_id"])

    coorte = icu.merge(pacientes[["subject_id", "gender", "anchor_age"]], on="subject_id")
    coorte["sepse"] = coorte["hadm_id"].isin(hadm_sepse).astype(int)
    # adultos, e internação longa o bastante para ter janela de observação
    coorte = coorte[(coorte["anchor_age"] >= 18) & (coorte["los"] >= 0.5)].copy()
    return coorte.reset_index(drop=True)


def resumir(serie: pd.Series) -> dict[str, float]:
    """Valor, variação e tendência de uma variável na janela."""
    if serie.empty:
        return {"media": np.nan, "minimo": np.nan, "maximo": np.nan,
                "variacao": np.nan, "tendencia": np.nan, "n": 0}
    valores = serie.to_numpy(dtype=float)
    tendencia = np.polyfit(np.arange(len(valores)), valores, 1)[0] if len(valores) > 2 else 0.0
    return {
        "media": float(np.mean(valores)),
        "minimo": float(np.min(valores)),
        "maximo": float(np.max(valores)),
        "variacao": float(valores[-1] - valores[0]),
        "tendencia": float(tendencia),
        "n": int(len(valores)),
    }


def montar_variaveis(coorte: pd.DataFrame) -> pd.DataFrame:
    chart = pd.read_csv(
        BASE / "icu" / "chartevents.csv.gz",
        usecols=["stay_id", "charttime", "itemid", "valuenum"],
        parse_dates=["charttime"],
    )
    chart = chart[chart["itemid"].isin(SINAIS)].copy()
    chart["variavel"] = chart["itemid"].map(SINAIS)
    # temperatura em Celsius, venha em Fahrenheit ou não
    fahrenheit = chart["variavel"] == "temperatura_f"
    chart.loc[fahrenheit, "valuenum"] = (chart.loc[fahrenheit, "valuenum"] - 32) * 5 / 9
    chart["variavel"] = chart["variavel"].replace(
        {"temperatura_f": "temperatura", "temperatura_c": "temperatura"}
    )

    labs = pd.read_csv(
        BASE / "hosp" / "labevents.csv.gz",
        usecols=["hadm_id", "charttime", "itemid", "valuenum"],
        parse_dates=["charttime"],
    )
    labs = labs[labs["itemid"].isin(EXAMES)].copy()
    labs["variavel"] = labs["itemid"].map(EXAMES)

    linhas = []
    for _, internacao in coorte.iterrows():
        inicio = internacao["intime"]
        fim = inicio + pd.Timedelta(hours=JANELA_HORAS)
        linha: dict[str, float] = {
            "stay_id": internacao["stay_id"],
            "idade": internacao["anchor_age"],
            "sexo_feminino": int(internacao["gender"] == "F"),
            "sepse": internacao["sepse"],
        }
        sinais = chart[
            (chart["stay_id"] == internacao["stay_id"])
            & (chart["charttime"] >= inicio)
            & (chart["charttime"] <= fim)
        ]
        exames = labs[
            (labs["hadm_id"] == internacao["hadm_id"])
            & (labs["charttime"] >= inicio)
            & (labs["charttime"] <= fim)
        ]
        for nome in sorted(set(SINAIS.values()) | set(EXAMES.values())):
            nome = "temperatura" if nome.startswith("temperatura") else nome
            fonte = sinais if nome in set(sinais["variavel"]) else exames
            valores = fonte.loc[fonte["variavel"] == nome, "valuenum"].dropna()
            faixa = FAIXAS.get(nome)
            if faixa:
                valores = valores[(valores >= faixa[0]) & (valores <= faixa[1])]
            for estatistica, valor in resumir(valores.sort_index()).items():
                linha[f"{nome}_{estatistica}"] = valor
        linhas.append(linha)

    dados = pd.DataFrame(linhas)
    return dados.loc[:, ~dados.columns.duplicated()]


def qsofa(dados: pd.DataFrame) -> pd.Series:
    """qSOFA das primeiras 24 horas, sem a escala de Glasgow, que a base
    de demonstração não traz. Fica com dois critérios: frequência
    respiratória >= 22 e pressão sistólica <= 100."""
    pontos = (dados["frequencia_respiratoria_maximo"] >= 22).astype(int)
    pontos += (dados["pressao_sistolica_minimo"] <= 100).astype(int)
    return pontos


def sofa_simplificado(dados: pd.DataFrame) -> pd.Series:
    """SOFA parcial: plaquetas, bilirrubina, creatinina e pressão média.
    Faltam respiração, coagulação completa e Glasgow."""
    def pontos_plaquetas(v):
        return np.select([v < 20, v < 50, v < 100, v < 150], [4, 3, 2, 1], default=0)

    def pontos_bilirrubina(v):
        return np.select([v >= 12, v >= 6, v >= 2, v >= 1.2], [4, 3, 2, 1], default=0)

    def pontos_creatinina(v):
        return np.select([v >= 5, v >= 3.5, v >= 2, v >= 1.2], [4, 3, 2, 1], default=0)

    total = (
        pontos_plaquetas(dados["plaquetas_minimo"].fillna(200))
        + pontos_bilirrubina(dados["bilirrubina_maximo"].fillna(0.5))
        + pontos_creatinina(dados["creatinina_maximo"].fillna(0.8))
        + (dados["pressao_media_minimo"].fillna(80) < 70).astype(int)
    )
    return pd.Series(total, index=dados.index)


def avaliar(y: np.ndarray, probabilidade: np.ndarray, limiar: float = 0.5) -> dict:
    previsto = (probabilidade >= limiar).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, previsto, labels=[0, 1]).ravel()
    return {
        "auroc": round(float(roc_auc_score(y, probabilidade)), 3),
        "precisao_media": round(float(average_precision_score(y, probabilidade)), 3),
        "brier": round(float(brier_score_loss(y, probabilidade)), 3),
        "sensibilidade": round(float(tp / (tp + fn)) if tp + fn else 0, 3),
        "especificidade": round(float(tn / (tn + fp)) if tn + fp else 0, 3),
        "valor_preditivo_positivo": round(float(tp / (tp + fp)) if tp + fp else 0, 3),
        "alertas": int(tp + fp),
        "casos_encontrados": int(tp),
        "casos_perdidos": int(fn),
        "alarmes_falsos": int(fp),
    }


def main() -> None:
    coorte = carregar_coorte()
    dados = montar_variaveis(coorte)
    variaveis = [c for c in dados.columns if c not in ("stay_id", "sepse")]
    X, y = dados[variaveis], dados["sepse"].to_numpy()

    print(f"Internações de UTI na coorte: {len(dados)}")
    print(f"Com diagnóstico de sepse: {y.sum()} ({y.mean() * 100:.1f}%)")
    print(f"Variáveis: {len(variaveis)}")
    print(f"Valores faltantes: {X.isna().mean().mean() * 100:.1f}% das células")

    modelos = {
        "Regressão Logística": Pipeline([
            ("imputar", SimpleImputer(strategy="median")),
            ("escalar", StandardScaler()),
            ("modelo", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]),
        "Random Forest": Pipeline([
            ("imputar", SimpleImputer(strategy="median")),
            ("modelo", RandomForestClassifier(
                n_estimators=500, min_samples_leaf=3,
                class_weight="balanced_subsample", random_state=42)),
        ]),
        "Gradient Boosting": Pipeline([
            ("imputar", SimpleImputer(strategy="median")),
            ("modelo", HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.05, max_depth=3, random_state=42)),
        ]),
    }

    validacao = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    resultados: dict[str, dict] = {}
    curvas: dict[str, dict] = {}

    for nome, modelo in modelos.items():
        probabilidade = cross_val_predict(modelo, X, y, cv=validacao, method="predict_proba")[:, 1]
        resultados[nome] = avaliar(y, probabilidade)
        fpr, tpr, _ = roc_curve(y, probabilidade)
        curvas[nome] = {"fpr": [round(float(v), 4) for v in fpr],
                        "tpr": [round(float(v), 4) for v in tpr]}
        print(nome, resultados[nome])

    for nome, escore in [("qSOFA (2 critérios)", qsofa(dados)),
                         ("SOFA simplificado", sofa_simplificado(dados))]:
        probabilidade = (escore - escore.min()) / max(escore.max() - escore.min(), 1)
        resultados[nome] = avaliar(y, probabilidade.to_numpy(), limiar=0.5)
        fpr, tpr, _ = roc_curve(y, escore)
        curvas[nome] = {"fpr": [round(float(v), 4) for v in fpr],
                        "tpr": [round(float(v), 4) for v in tpr]}
        print(nome, resultados[nome])

    # SHAP no Random Forest treinado com tudo, só para explicar o modelo
    floresta = modelos["Random Forest"].fit(X, y)
    import shap

    explicador = shap.TreeExplainer(floresta.named_steps["modelo"])
    valores_shap = explicador.shap_values(
        floresta.named_steps["imputar"].transform(X), check_additivity=False
    )
    if isinstance(valores_shap, list):
        valores_shap = valores_shap[1]
    elif valores_shap.ndim == 3:
        valores_shap = valores_shap[:, :, 1]
    importancia = pd.Series(np.abs(valores_shap).mean(axis=0), index=variaveis)
    importancia = importancia.sort_values(ascending=False)

    saida = {
        "coorte": {
            "internacoes_uti": int(len(dados)),
            "pacientes": int(coorte["subject_id"].nunique()),
            "casos_sepse": int(y.sum()),
            "prevalencia": round(float(y.mean()), 4),
            "janela_horas": JANELA_HORAS,
            "variaveis": len(variaveis),
            "faltantes_percentual": round(float(X.isna().mean().mean() * 100), 1),
        },
        "resultados": resultados,
        "curvas_roc": curvas,
        "shap_importancia": [
            {"variavel": nome, "importancia": round(float(valor), 4)}
            for nome, valor in importancia.head(15).items()
        ],
    }
    Path("resultados.json").write_text(
        json.dumps(saida, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    dados.to_csv("coorte_variaveis.csv", index=False)
    print("\nresultados.json e coorte_variaveis.csv gravados")
    print(importancia.head(10).round(4).to_string())


if __name__ == "__main__":
    main()
