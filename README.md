# Sepse: o modelo treinado

🔗 **Acesse:** https://julianakrmem.github.io/sepse-modelo/

Modelo de alerta precoce de sepse em UTI treinado com dados reais e abertos, comparado com
qSOFA e SOFA, com explicabilidade por SHAP e o limite da evidência declarado na página.

> ⚠️ Prova de conceito com 100 pacientes. Não é ferramenta clínica e não deve orientar conduta.

## O que foi feito

- **Base:** MIMIC-IV Clinical Database Demo 2.2, a versão aberta do banco de UTI do Beth
  Israel Deaconess Medical Center. 100 pacientes, 140 internações de UTI, das quais 134 de
  adultos com pelo menos 12 horas de permanência entraram na coorte.
- **Desfecho:** diagnóstico de sepse registrado na internação (CID-9 038, 995.91, 995.92,
  785.52; CID-10 A40, A41, R65.2). 26 casos, prevalência de 19,4%.
- **Variáveis:** sinais vitais (frequência cardíaca e respiratória, saturação, pressão
  sistólica e média, temperatura) e exames (lactato, creatinina, plaquetas, leucócitos,
  bilirrubina, ureia, sódio, potássio, glicose, hemoglobina) das primeiras 24 horas, cada um
  como média, mínimo, máximo, variação e tendência. 98 variáveis, 6,2% de valores faltantes.
- **Modelos:** Regressão Logística, Random Forest e Gradient Boosting, com imputação pela
  mediana dentro de cada dobra.
- **Comparadores:** qSOFA com dois critérios (a base de demonstração não traz a escala de
  Glasgow) e SOFA simplificado (plaquetas, bilirrubina, creatinina e pressão média).
- **Avaliação:** validação cruzada estratificada de cinco dobras, com AUROC, precisão média,
  Brier, sensibilidade, especificidade e valor preditivo positivo.
- **Explicabilidade:** SHAP no Random Forest.

## Resultado

| Modelo ou escore | AUROC | Sensibilidade | Especificidade | VPP | Alertas |
|---|---|---|---|---|---|
| Random Forest | 0,713 | 7,7% | 98,1% | 50,0% | 4 |
| Regressão Logística | 0,666 | 42,3% | 79,6% | 33,3% | 33 |
| Gradient Boosting | 0,662 | 15,4% | 94,4% | 40,0% | 10 |
| qSOFA, 2 critérios | 0,630 | 100% | 7,4% | 20,6% | 126 |
| SOFA simplificado | 0,605 | 15,4% | 93,5% | 36,4% | 11 |

O Random Forest discrimina melhor que os escores clínicos e, no limiar padrão, encontra só
2 dos 26 casos. AUROC não é alerta útil. E duas das variáveis mais importantes no SHAP são o
número de dosagens de glicose e de lactato: o modelo aprende o comportamento da equipe, não
só a fisiologia.

## Limites

- 100 pacientes: prova de conceito do encanamento, não desempenho clínico.
- O desfecho é o diagnóstico da alta, não o início da sepse. Isto classifica a internação;
  ainda não prediz com antecedência de horas.
- qSOFA e SOFA incompletos, sem Glasgow.
- Um hospital só, nos Estados Unidos, sem validação em paciente brasileiro.

## Como rodar

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
# baixe a base aberta em https://physionet.org/content/mimic-iv-demo/2.2/
# e descompacte em dados/
.venv/bin/python treinar_modelo.py
.venv/bin/python gerar_graficos.py
```

O mesmo código roda na base completa do MIMIC-IV, que pede credenciamento no PhysioNet,
curso CITI de ética em pesquisa e assinatura do termo de uso. O termo proíbe compartilhar o
dado com terceiros, inclusive por API ou plataforma online, então essa etapa roda no
computador da autora e só os resultados agregados são publicados. Os dados não estão neste
repositório.

## Estrutura

```
sepse-modelo/
├── index.html            # página publicada
├── treinar_modelo.py     # coorte, variáveis, modelos, métricas e SHAP
├── gerar_graficos.py     # curvas ROC e importância SHAP
├── resultados.json       # métricas e curvas, gerados pelo treino
├── coorte_variaveis.csv  # variáveis agregadas por internação, sem dado bruto
├── graficos/             # imagens da página
└── requirements.txt
```

## Referências

- Johnson AEW, et al. MIMIC-IV, a freely accessible electronic health record dataset.
  *Scientific Data*. 2023;10:1.
- Singer M, et al. The Third International Consensus Definitions for Sepsis and Septic
  Shock (Sepsis-3). *JAMA*. 2016;315(8):801-810.
- Wong A, et al. External validation of a widely implemented proprietary sepsis prediction
  model in hospitalized patients. *JAMA Internal Medicine*. 2021;181(8):1065-1070.
- Lundberg SM, Lee SI. A unified approach to interpreting model predictions. *Advances in
  Neural Information Processing Systems*. 2017;30.

Projeto relacionado: [Sepse em Números](https://julianakrmem.github.io/sepse-em-numeros/),
o painel epidemiológico da sepse no SUS.

## Autoria

Juliana Carmem Costa, estudante de Medicina (FAG) e de Terapia Ocupacional (UniFatecie).
ORCID: [0009-0007-8636-3695](https://orcid.org/0009-0007-8636-3695)

Licença MIT. Os dados do MIMIC-IV Demo são distribuídos sob a Open Data Commons Open
Database License v1.0 e não fazem parte deste repositório.
