# Energy Volatility Forecasting With Deep Learning

> Estudo de previsão do fechamento ajustado de PBR com LSTM e GRU, comparado com a regra de repetir o último preço.

**Resultado:** nenhuma das 36 configurações salvas superou o baseline no RMSE. Esta é a versão de referência do projeto. O [repositório anterior](https://github.com/luis7gustavo/Energy-Volatility-Forecasting-with-Deep-Learning) preserva o código histórico.

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Deep Learning](https://img.shields.io/badge/Deep%20Learning-PyTorch-orange)
![App](https://img.shields.io/badge/App-Streamlit-red)

---

## Visão Geral

Este projeto investiga uma pergunta prática de machine learning financeiro:

> Redes recorrentes realmente agregam valor preditivo em séries financeiras ou apenas parecem sofisticadas enquanto perdem para um baseline simples?

A análise compara LSTM e GRU em dois regimes de mercado:

- Pré-pandemia: 2017 a 2019.
- Pós-pandemia: 2021 a 2023.

O diferencial do projeto é tratar previsão financeira como problema de avaliação, não apenas como treino de modelo.

---

## Por Que O Resultado Negativo Importa

O principal achado salvo neste projeto é negativo: nenhuma das 36 configurações de LSTM/GRU superou o Random Walk.

Isso não enfraquece o projeto. Em séries financeiras de curto prazo, esse é um resultado esperado e analiticamente correto quando o sinal é fraco, o ruído é alto e o preço de ontem já é um benchmark extremamente competitivo.

O valor do projeto está em demonstrar maturidade analítica: o modelo não é promovido como útil só porque usa deep learning. Ele precisa vencer uma referência simples, barata e operacionalmente plausível.

---

## Problema De Negócio

Analistas e gestores podem tomar decisões ruins quando avaliam modelos financeiros apenas por erro absoluto. Um RMSE baixo pode parecer bom, mas não significa nada se repetir o preço anterior produz erro menor.

Este projeto responde:

- LSTM/GRU superam um Random Walk?
- O regime de volatilidade muda essa resposta?
- A escolha entre LSTM e GRU importa mais que a condição de mercado?

---

## Dataset

O alvo definido no [código](src/data.py) é o próximo fechamento ajustado de `PBR`. Os fechamentos das cinco empresas são entradas. A volatilidade é usada para caracterizar os regimes, não é o alvo previsto:

- Petrobras: `PBR`
- ExxonMobil: `XOM`
- Chevron: `CVX`
- Shell: `SHEL`
- TotalEnergies: `TTE`

Os dados são obtidos com `yfinance`. O pipeline cria retornos, volatilidade móvel, indicadores técnicos e janelas sequenciais para treinamento das redes.

---

## Metodologia

1. Coletar preços diários.
2. Separar regimes pré e pós-pandemia.
3. Dividir cronologicamente cada regime e ajustar o escalonador apenas no treino. O CLI monta janelas dos preços ajustados.
4. Treinar LSTM e GRU com janelas de 30, 60 e 90 dias.
5. Testar perdas MSE, MAE e Huber.
6. Comparar cada configuração com Random Walk lag-1.
7. Consolidar métricas em `data/results_grid.csv`.
8. Apresentar diagnóstico visual no Streamlit.

---

## Baseline

O baseline é:

```text
y_hat_t = y_(t-1)
```

Esse baseline é difícil de superar em finanças porque preços líquidos frequentemente se comportam como passeio aleatório no curto prazo. Por isso, ele é o teste mínimo de utilidade do modelo.

---

## Resultados

O [CSV versionado](data/results_grid.csv) contém 36 configurações. O ganho foi conferido pela fórmula `100 × (RMSE_baseline − RMSE_modelo) / RMSE_baseline` e os indicadores de vitória são consistentes com o sinal desse ganho. Isso audita os resultados gravados; não é uma nova execução do treino nem uma verificação independente de sua origem ou escala.

| Período | Configurações | Configurações com ganho positivo | Melhor ganho vs baseline |
|---|---:|---:|---:|
| Pré-pandemia | 18 | 0 | -62.17% |
| Pós-pandemia | 18 | 0 | -27.68% |

Melhor configuração salva pelo ganho relativo:

| Período | Janela | Arquitetura | Loss | RMSE modelo | RMSE baseline | Ganho |
|---|---:|---|---|---:|---:|---:|
| Pós-pandemia | 90 | GRU | Huber | 0.2526 | 0.1979 | -27.68% |

Interpretação: o menor excesso relativo de RMSE da rede sobre o baseline foi de 27,68%. A conclusão correta é que, neste desenho experimental, a complexidade não foi justificada.

---

## App Streamlit

O projeto inclui um dashboard em `app/streamlit_app.py`.

Ele carrega `data/predictions.pkl`, um artefato pequeno com previsões pré-computadas, para evitar retreinar redes durante a navegação.

---

## Reprodutibilidade Via CLI

O projeto agora inclui `src/train.py`.

Por padrão, ele resume os resultados salvos:

```bash
python -m src.train
```

Para reproduzir a grade completa:

```bash
python -m src.train --run-grid --output data/results_grid_rerun.csv
```

Também é possível reduzir o experimento para validação rápida:

```bash
python -m src.train --run-grid --windows 90 --archs GRU --losses Huber --periods post --epochs 20 --output data/results_grid_smoke.csv
```

---

## Estrutura

```text
energy-volatility-forecasting-dl/
|-- app/
|   `-- streamlit_app.py
|-- data/
|   |-- predictions.pkl
|   `-- results_grid.csv
|-- notebooks/
|   |-- energy_volatility_dl.ipynb
|   `-- figs/
|-- src/
|   |-- data.py
|   |-- evaluate.py
|   |-- models.py
|   |-- train.py
|   |-- utils.py
|   `-- visualize.py
|-- requirements.txt
`-- README.md
```

---

## Como Rodar

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m src.train
streamlit run app/streamlit_app.py
```

---

## Limitações

- A grade completa continua demorada porque treina 36 configurações de redes recorrentes.
- `data/predictions.pkl` é um artefato pré-computado usado pelo app.
- Dados de mercado podem mudar levemente ao atualizar via `yfinance`.
- O resultado negativo vale para este desenho experimental; ele não prova que deep learning nunca funciona em finanças.

---

## Próximos Passos

- Adicionar um teste rápido apenas do baseline.
- Exportar automaticamente as tabelas finais para atualizar o README.
- Avaliar métricas direcionais além de RMSE/MAE.
- Gerar `data/predictions.pkl` automaticamente ao final de um novo treino completo.

---

## Autor

Luis Gustavo  
GitHub: https://github.com/luis7gustavo
