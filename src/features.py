"""Engenharia de atributos, usada de forma identica no treino e na API."""
import pandas as pd

# colunas que o usuario precisa informar (loan_percent_income fica de fora, pois sera recalculada)
COLUNAS_ENTRADA = [
    "person_age", "person_income", "person_home_ownership", "person_emp_length",
    "loan_intent", "loan_grade", "loan_amnt", "loan_int_rate",
    "cb_person_default_on_file", "cb_person_cred_hist_length",
]
# colunas numericas que entram no modelo (inclui a nova variavel)
COLUNAS_NUMERICAS = [
    "person_age", "person_income", "person_emp_length", "loan_amnt",
    "loan_int_rate", "cb_person_cred_hist_length", "comprometimento_renda",
]
# colunas de texto que entram no modelo
COLUNAS_CATEGORICAS = [
    "person_home_ownership", "loan_intent", "loan_grade", "cb_person_default_on_file",
]


def adicionar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Devolve uma copia dos dados com a coluna comprometimento_renda."""
    dados = df.copy()                                    # nao altera a tabela original
    for coluna in COLUNAS_NUMERICAS:                     # percorre as numericas
        if coluna in dados.columns:                      # a nova variavel ainda nao existe
            # converte para numero; vazios (None) viram NaN, tratados depois pelo pipeline
            dados[coluna] = pd.to_numeric(dados[coluna], errors="coerce")
    renda = dados["person_income"]                       # renda do cliente
    renda = renda.where(renda > 0)                       # renda zero ou negativa vira NaN
    # percentual da renda comprometido com o emprestimo, sem divisao por zero
    dados["comprometimento_renda"] = (dados["loan_amnt"] / renda) * 100
    return dados                                         # devolve a tabela enriquecida
