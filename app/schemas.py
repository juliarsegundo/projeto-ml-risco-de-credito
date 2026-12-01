"""Contratos de entrada e saida da API (validados pelo Pydantic)."""
from typing import Literal, Optional                      # tipos permitidos e campos opcionais

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ClienteEntrada(BaseModel):
    """Dados que a API exige para avaliar um pedido de emprestimo."""
    model_config = ConfigDict(
        strict=True,             # nao converte texto em numero
        extra="forbid",          # rejeita campos desconhecidos
        json_schema_extra={"example": {
            "person_age": 25, "person_income": 45000, "person_home_ownership": "RENT",
            "person_emp_length": 3, "loan_intent": "MEDICAL", "loan_grade": "C",
            "loan_amnt": 12000, "loan_int_rate": 13.5,
            "cb_person_default_on_file": "N", "cb_person_cred_hist_length": 4}},
    )

    person_age: int = Field(ge=18, le=100, description="Idade em anos")
    person_income: float = Field(gt=0, allow_inf_nan=False, description="Renda anual")
    person_home_ownership: Literal["RENT", "OWN", "MORTGAGE", "OTHER"]
    person_emp_length: Optional[float] = Field(None, ge=0, le=86, description="Anos de emprego")
    loan_intent: Literal["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE",
                         "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"]
    loan_grade: Literal["A", "B", "C", "D", "E", "F", "G"]
    loan_amnt: float = Field(gt=0, allow_inf_nan=False, description="Valor do emprestimo")
    loan_int_rate: Optional[float] = Field(None, gt=0, le=100, description="Juros ao ano (%)")
    cb_person_default_on_file: Literal["Y", "N"]
    cb_person_cred_hist_length: int = Field(ge=0, le=86, description="Anos de historico")

    @model_validator(mode="after")
    def validar_emprego(self):
        """Mesma regra usada na limpeza: ninguem comeca a trabalhar antes dos 14."""
        if self.person_emp_length is not None and self.person_emp_length > self.person_age - 14:
            raise ValueError("person_emp_length incompativel com a idade")
        return self


class PredicaoSaida(BaseModel):
    """Resposta devolvida pela API."""
    probabilidade_inadimplencia: float = Field(ge=0, le=1)
    threshold: float
    classificacao_risco: Literal["ALTO RISCO", "BAIXO RISCO"]
    acao_recomendada: str
    comprometimento_renda: float


class SaudeSaida(BaseModel):
    """Resposta do endpoint de saude."""
    status: str
    modelo_carregado: bool
    modelo: str
