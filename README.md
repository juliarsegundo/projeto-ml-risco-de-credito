# Projeto Final: Risco de Crédito

## Apresentação - Vídeo
Link para o vídeo do projeto no Drive: https://drive.google.com/file/d/18rtS3MgvJXQcXbngo-j2n4E4MROCsqLr/view?usp=sharing

## Contexto e objetivo de negócio
Prever se um cliente ficará inadimplente (`loan_status = 1`) ou pagará em dia (`0`), para apoiar a decisão de crédito. Aprovar um mau pagador gera perda do valor emprestado; barrar um bom pagador faz o banco deixar de ganhar juros.

## Principais descobertas da EDA
- Base com 32.581 linhas e 12 colunas; 21,8% de inadimplentes (desbalanceada).
- Nulos em `person_emp_length` (895) e `loan_int_rate` (3.116).
- 165 duplicatas e 7 registros impossíveis removidos; base final com 32.409 linhas.
- Maiores correlações com a inadimplência: `loan_percent_income` (0,38) e `loan_int_rate` (0,34).
- Outliers plausíveis mantidos: o KNN é sensível a eles; árvores são mais robustas.

## Dicionário de dados
| Coluna | Descrição |
|---|---|
| person_age | Idade do cliente |
| person_income | Renda anual |
| person_home_ownership | Situação de moradia |
| person_emp_length | Anos de emprego |
| loan_intent | Finalidade do empréstimo |
| loan_grade | Nota de risco do empréstimo (A a G) |
| loan_amnt | Valor do empréstimo |
| loan_int_rate | Taxa de juros (%) |
| loan_status | Alvo: 1 = inadimplente, 0 = pagou |
| loan_percent_income | Fração da renda (original; substituída no modelo) |
| cb_person_default_on_file | Histórico de calote (Y/N) |
| cb_person_cred_hist_length | Anos de histórico de crédito |
| **comprometimento_renda** | **Nova:** (loan_amnt / person_income) * 100 |

## Prevenção de data leakage
Split estratificado 80/20 antes dos ajustes; imputação, escala e codificação dentro do pipeline; SMOTE apenas no ajuste; hiperparâmetros e threshold escolhidos por validação cruzada no treino.

## Comparação dos modelos
Melhores configurações:
- **KNN:** `{'n_neighbors': 21, 'weights': 'uniform', 'p': 1, 'smote_k': 5}`
- **Random Forest:** `{'n_estimators': 100, 'max_depth': 14, 'min_samples_split': 20, 'min_samples_leaf': 1}`

| Modelo | Threshold | F1 | Recall | ROC-AUC | FP | FN | Lucro simulado (teste) |
|---|---|---|---|---|---|---|---|
| KNN | 0,530 | 0,696 | 0,745 | 0,891 | 562 | 362 | 2.417.777 |
| Random Forest | 0,440 | 0,771 | 0,800 | 0,934 | 390 | 283 | 2.916.277 |

## Diagnóstico de overfitting
**KNN.** No modelo mais simples (n_neighbors=151): F1 de treino 0,666, teste 0,661 (diferença 0,004). No mais complexo (n_neighbors=1): F1 de treino 1,000, teste 0,651 (diferença 0,349). Indo do simples ao complexo, a diferença passa de 0,10 pela primeira vez em **n_neighbors=11** (valores acima do limite: 11, 5, 3, 1). O ponto de equilíbrio escolhido foi a variação p=1: F1 de validação 0,675; F1 de treino 0,736, teste 0,669 (diferença 0,067). 

**Random Forest.** No modelo mais simples (max_depth=2): F1 de treino 0,648, teste 0,653 (diferença -0,004). No mais complexo (max_depth=None): F1 de treino 1,000, teste 0,823 (diferença 0,176). Indo do simples ao complexo, a diferença passa de 0,10 pela primeira vez em **max_depth=14** (valores acima do limite: 14, 20, None). O ponto de equilíbrio escolhido foi a variação min_samples_split=20: F1 de validação 0,790; F1 de treino 0,854, teste 0,796 (diferença 0,058). A variação max_depth=20 teve F1 de validação maior (0,812), mas F1 de treino 0,996, folga de 0,184 sobre a validação, acima do limite; por isso preferimos o modelo que generaliza de forma mais estável.

## Veredito
**Veredito: Random Forest, com threshold 0,440.** Foi o de maior lucro simulado na validação (11.752.424, contra 9.968.914 do KNN). No teste, o lucro simulado foi 2.916.277 no corte calibrado e 2.904.308 no corte 0,50, com 390 falsos positivos, 283 falsos negativos, recall 0,800, F1 0,771 e ROC-AUC 0,934. Pelas premissas, um calote aprovado custa em média cerca de 5.781, enquanto barrar um bom pagador deixa de render cerca de 1.085 (médias gerais dos pedidos de teste).

Premissas hipotéticas: ganho de um ano de juros por bom pagador aprovado e perda de 60% do valor por calote.

## Como rodar a API
```bash
git clone https://github.com/juliarsegundo/projeto-ml-risco-de-credito.git
cd projeto-ml-risco-de-credito
python -m venv .venv
.venv\Scripts\Activate.ps1      # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```
Abra http://127.0.0.1:8000/docs. Endpoints: `GET /health` e `POST /predict`.

Exemplo de entrada:
```json
{"person_age": 25, "person_income": 45000, "person_home_ownership": "RENT",
 "person_emp_length": 3, "loan_intent": "MEDICAL", "loan_grade": "C", "loan_amnt": 12000,
 "loan_int_rate": 13.5, "cb_person_default_on_file": "N", "cb_person_cred_hist_length": 4}
```

## Como reproduzir o treino
Baixe o CSV, salve como `data/credit_risk_dataset.csv` e execute `notebooks/01_eda.ipynb` e depois `notebooks/02_modelagem.ipynb`.
Use a base de risco de crédito disponibilizada no enunciado do projeto.

## Estrutura
`notebooks/` análises · `src/` engenharia de atributos · `models/` modelo salvo · `app/` API
