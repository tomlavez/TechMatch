import os
import asyncio
import json
import logging
from typing import Union, Optional
from google import genai
from google.genai import types

from ..models.models import (
    LLMAnalysisQueryOutput,
    LLMAnalysisNoQueryOutput,
    LLMQueryValidationOutput,
    AnalysisError,
)

from app.config.constants import GEMINI_MODEL_NAME

logger = logging.getLogger(__name__)

api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key) if api_key else None

MODEL_NAME = os.getenv("GEMINI_MODEL", GEMINI_MODEL_NAME)
MAX_RETRIES = 3


async def get_llm_analysis(
    resume_text: str, query: Optional[str] = None
) -> Union[LLMAnalysisQueryOutput, LLMAnalysisNoQueryOutput, AnalysisError]:
    """
    Envia o texto de um currículo para a API do Gemini para obter análise estruturada via Pydantic.
    Se query for fornecida, analisa a adequação à vaga (score float 0-10). Caso contrário, gera resumo e senioridade.
    """
    if not client:
        logger.error("❌ GEMINI_API_KEY não encontrada nas variáveis de ambiente.")
        return AnalysisError(error="Serviço de IA indisponível. Configuração ausente.")

    system_instruction = (
        "Você é um recrutador técnico sênior especialista em análise e triagem de currículos."
    )

    if query:
        prompt = f"""
        Avalie a adequação do candidato para a vaga descrita a seguir.
        
        REQUISIÇÃO DA VAGA:
        "{query}"
        
        TEXTO DO CURRÍCULO:
        "{resume_text}"
        """
        response_schema = LLMAnalysisQueryOutput
    else:
        prompt = f"""
        Faça um resumo analítico do currículo fornecido e identifique o nível de senioridade (Júnior, Pleno ou Sênior).
        
        TEXTO DO CURRÍCULO:
        "{resume_text}"
        """
        response_schema = LLMAnalysisNoQueryOutput

    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        temperature=0.2,
        response_mime_type="application/json",
        response_schema=response_schema,
    )

    for attempt in range(MAX_RETRIES):
        try:
            response = await client.aio.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config=config,
            )

            if response.parsed:
                return response.parsed

            data = json.loads(response.text)
            if query:
                return LLMAnalysisQueryOutput(**data)
            else:
                return LLMAnalysisNoQueryOutput(**data)

        except Exception as e:
            logger.warning(
                f"⚠️ Tentativa {attempt+1}/{MAX_RETRIES} falhou na análise via Gemini API: {str(e)[:200]}..."
            )
            if attempt < MAX_RETRIES - 1:
                await asyncio.sleep(0.5 * (attempt + 1))
            else:
                logger.error(
                    f"❌ Todas as tentativas falharam para Gemini API - análise de currículo. Último erro: {e}"
                )
                return AnalysisError(
                    error="Erro ao processar o currículo via Gemini, tente novamente mais tarde."
                )


async def validate_query(query: str) -> bool:
    """
    Valida a query utilizando a API do Gemini para garantir que seja adequada para triagem de currículos.
    """
    if not client:
        return False

    prompt = f"""
    Analise a requisição a seguir e determine se ela é válida para triagem e busca de currículos.

    QUERY:
    "{query}"
    """

    config = types.GenerateContentConfig(
        system_instruction=(
            "Você é um Validador de Requisições para um sistema de Recrutamento. "
            "Determine se a query é uma busca por qualificações, tecnologia ou descrição de vaga válida."
        ),
        temperature=0.1,
        response_mime_type="application/json",
        response_schema=LLMQueryValidationOutput,
    )

    for attempt in range(MAX_RETRIES):
        try:
            response = await client.aio.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
                config=config,
            )

            if response.parsed and hasattr(response.parsed, "is_valid"):
                return response.parsed.is_valid

            data = json.loads(response.text)
            parsed = LLMQueryValidationOutput(**data)
            return parsed.is_valid

        except Exception as e:
            logger.warning(
                f"⚠️ Tentativa {attempt+1}/{MAX_RETRIES} falhou para validação de query via Gemini: {str(e)[:200]}..."
            )
            if attempt < MAX_RETRIES - 1:
                await asyncio.sleep(0.5 * (attempt + 1))

    return False

