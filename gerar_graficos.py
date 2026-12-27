"""Gráficos do modelo de sepse, a partir de resultados.json."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.dpi": 150,
})

CORES = {
    "Regressão Logística": "#3b5f8f",
    "Random Forest": "#2f6f62",
    "Gradient Boosting": "#a5522c",
    "qSOFA (2 critérios)": "#8a8a8a",
    "SOFA simplificado": "#c0a062",
}

ROTULOS = {
    "temperatura_maximo": "Temperatura máxima",
    "temperatura_media": "Temperatura média",
    "frequencia_respiratoria_minimo": "Frequência respiratória mínima",
    "frequencia_respiratoria_media": "Frequência respiratória média",
    "frequencia_respiratoria_maximo": "Frequência respiratória máxima",
    "frequencia_cardiaca_minimo": "Frequência cardíaca mínima",
    "sodio_minimo": "Sódio mínimo",
    "glicose_n": "Número de dosagens de glicose",
    "lactato_n": "Número de dosagens de lactato",
    "leucocitos_maximo": "Leucócitos, valor máximo",
}


def main() -> None:
    dados = json.loads(Path("resultados.json").read_text(encoding="utf-8"))
    Path("graficos").mkdir(exist_ok=True)

    # Curvas ROC
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    for nome, curva in dados["curvas_roc"].items():
        auroc = dados["resultados"][nome]["auroc"]
        ax.plot(curva["fpr"], curva["tpr"], color=CORES.get(nome), linewidth=2.2,
                label=f"{nome} (AUROC {auroc:.3f})")
    ax.plot([0, 1], [0, 1], color="#999999", linestyle="--", linewidth=1.2,
            label="Acaso (AUROC 0,500)")
    ax.set_xlabel("1 − especificidade (alarmes falsos)")
    ax.set_ylabel("Sensibilidade (casos encontrados)")
    ax.set_title("Modelo de sepse contra os escores clínicos\n134 internações de UTI, validação cruzada de 5 dobras",
                 fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig("graficos/curvas_roc.png", bbox_inches="tight")
    plt.close(fig)

    # Importância SHAP
    itens = dados["shap_importancia"][:10][::-1]
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.barh([ROTULOS.get(i["variavel"], i["variavel"]) for i in itens],
            [i["importancia"] for i in itens], color="#2f6f62")
    ax.set_xlabel("Importância média no SHAP (Random Forest)")
    ax.set_title("O que o modelo mais olha nas primeiras 24 horas",
                 fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig("graficos/shap_importancia.png", bbox_inches="tight")
    plt.close(fig)

    print("graficos/curvas_roc.png e graficos/shap_importancia.png")


if __name__ == "__main__":
    main()
