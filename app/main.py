"""API de risco de credito. Rode na raiz do projeto: uvicorn app.main:app --reload"""
from contextlib import asynccontextmanager     # cria o ciclo de vida da API
from pathlib import Path                       # lida com caminhos

import joblib                                  # carrega o modelo salvo
import pandas as pd                            # monta a tabela de entrada
from fastapi import FastAPI, Request           # framework da API

from app.schemas import ClienteEntrada, PredicaoSaida, SaudeSaida   # contratos
from src.features import COLUNAS_ENTRADA, adicionar_features        # mesma regra do treino

CAMINHO_MODELO = Path(__file__).resolve().parent.parent / "models" / "modelo_credito.joblib"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Carrega o modelo uma unica vez, quando o servidor inicia."""
    app.state.artefato = joblib.load(CAMINHO_MODELO)   # fica na memoria RAM
    yield                                              # a API atende as requisicoes
    app.state.artefato = None                          # libera ao desligar


app = FastAPI(title="API de Risco de Crédito", version="1.0.0", lifespan=lifespan)


@app.get("/health", response_model=SaudeSaida)
def health(request: Request):
    """Informa se a API e o modelo estao prontos."""
    artefato = request.app.state.artefato
    return SaudeSaida(status="ok", modelo_carregado=artefato is not None,
                      modelo=artefato["metadata"]["modelo"])


@app.post("/predict", response_model=PredicaoSaida)
def predict(cliente: ClienteEntrada, request: Request):
    """Calcula o risco de inadimplencia de um cliente."""
    artefato = request.app.state.artefato
    dados = pd.DataFrame([cliente.model_dump()])[COLUNAS_ENTRADA]       # uma linha
    probabilidade = float(artefato["pipeline"].predict_proba(dados)[0, 1])  # chance de calote
    alto = probabilidade >= artefato["threshold"]                        # aplica o corte
    return PredicaoSaida(
        probabilidade_inadimplencia=round(probabilidade, 4),
        threshold=artefato["threshold"],
        classificacao_risco="ALTO RISCO" if alto else "BAIXO RISCO",
        acao_recomendada=("Negar o crédito ou encaminhar para análise manual" if alto
                          else "Aprovar o crédito"),
        comprometimento_renda=round(float(
            adicionar_features(dados)["comprometimento_renda"].iloc[0]), 2),
    )
