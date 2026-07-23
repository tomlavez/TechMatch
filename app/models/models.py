from typing import List, Union, Optional
from pydantic import BaseModel, Field


class ResumeResult(BaseModel):
    """Resultado da análise de um currículo individual."""

    filename: str = Field(
        ..., description="Nome do arquivo processado", example="joao_silva.pdf"
    )
    score: Union[float, str] = Field(
        ...,
        description="Pontuação 0-10 (com query) ou nível de senioridade (sem query)",
        examples=[8.5, "Sênior"],
    )
    summary: str = Field(
        ...,
        description="Resumo detalhado da análise do candidato",
        example="Desenvolvedor full-stack com 8 anos de experiência em React, Node.js e AWS.",
    )


class AnalysisResponse(BaseModel):
    """Resposta completa da API para a análise de currículos."""

    request_id: str = Field(
        ...,
        description="UUID v4 da requisição",
        example="f47ac10b-58cc-4372-a567-0e02b2c3d479",
    )
    results: List[ResumeResult] = Field(
        ..., description="Lista de currículos analisados com sucesso"
    )
    failed_results: Optional[List[str]] = Field(
        default=[], description="Lista de nomes de arquivos que falharam no processamento"
    )


class ResumeProcessingResult(BaseModel):
    """Resultado do processamento interno de cada arquivo."""
    filename: str
    score: Optional[Union[float, str]] = None
    summary: Optional[str] = None
    error: Optional[str] = None


# Schemas Pydantic para Saídas Estruturadas (Structured Outputs) da LLM Gemini

class LLMAnalysisQueryOutput(BaseModel):
    """Schema estruturado para a resposta do Gemini em análise direcionada (com vaga)."""
    score: float = Field(
        ...,
        ge=0.0,
        le=10.0,
        description="Pontuação de 0.0 a 10.0 indicando a adequação à vaga",
    )
    summary: str = Field(
        ...,
        min_length=10,
        description="Resumo detalhado explicando a adequação do candidato, pontos fortes e lacunas em relação aos requisitos da vaga",
    )


class LLMAnalysisNoQueryOutput(BaseModel):
    """Schema estruturado para a resposta do Gemini em análise geral (sem vaga)."""
    score: str = Field(
        ...,
        description="Senioridade estimada do candidato ('Júnior', 'Pleno' ou 'Sênior')",
    )
    summary: str = Field(
        ...,
        min_length=10,
        description="Resumo geral do perfil profissional, competências técnicas e experiências do candidato",
    )


class LLMQueryValidationOutput(BaseModel):
    """Schema estruturado para a resposta de validação de query do Gemini."""
    is_valid: bool = Field(
        ...,
        description="True se a query for válida para contexto de recrutamento/seleção, False caso contrário",
    )
    reason: Optional[str] = Field(
        default=None,
        description="Justificativa sucinta para a validação da query",
    )


class LLMContentValidationOutput(BaseModel):
    """Schema estruturado para a resposta de validação de documento (se é currículo)."""
    is_resume: bool = Field(
        ...,
        description="True se o documento/imagem for de fato um currículo/CV, False caso contrário",
    )
    reason: Optional[str] = Field(
        default=None,
        description="Justificativa da classificação do documento",
    )


class AnalysisError(BaseModel):
    error: str = Field(..., description="Mensagem de erro")


class OcrError(BaseModel):
    error: str = Field(..., description="Mensagem de erro no OCR")


class OcrResponse(BaseModel):
    text: str = Field(..., description="Texto extraído do arquivo")


class ValidationError(BaseModel):
    error: str = Field(..., description="Mensagem de erro na validação")

