import os
import io
import json
import asyncio
import logging
from google import genai
from google.genai import types
from PIL import Image
from ..models.models import LLMContentValidationOutput, ValidationError

from app.config.constants import GEMINI_MODEL_NAME

logger = logging.getLogger(__name__)

api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key) if api_key else None

MODEL_NAME = os.getenv("GEMINI_MODEL", GEMINI_MODEL_NAME)
MAX_RETRIES = 3


async def validate_image_content(image_bytes: bytes, filename: str) -> bool | ValidationError:
    """
    Usa a capacidade multimodal do Gemini 2.5 Flash para validar se a imagem contém um currículo.
    """
    if not client:
        return ValidationError(error="Cliente Gemini não configurado.")

    try:
        image = Image.open(io.BytesIO(image_bytes))
        buffered = io.BytesIO()
        if image.mode != "RGB":
            image = image.convert("RGB")
        image.save(buffered, format="JPEG", quality=85)
        jpeg_bytes = buffered.getvalue()

        image_part = types.Part.from_bytes(
            data=jpeg_bytes,
            mime_type="image/jpeg",
        )

        prompt = (
            "Analise a imagem deste documento. Determine se ele é de fato um currículo/CV "
            "(contendo dados pessoais, histórico de experiência profissional, formação, habilidades)."
        )

        config = types.GenerateContentConfig(
            system_instruction="Você é um especialista em validação visual de documentos de RH.",
            temperature=0.1,
            response_mime_type="application/json",
            response_schema=LLMContentValidationOutput,
        )

        for attempt in range(MAX_RETRIES):
            try:
                response = await client.aio.models.generate_content(
                    model=MODEL_NAME,
                    contents=[image_part, prompt],
                    config=config,
                )

                if response.parsed and hasattr(response.parsed, "is_resume"):
                    return response.parsed.is_resume

                data = json.loads(response.text)
                parsed = LLMContentValidationOutput(**data)
                return parsed.is_resume

            except Exception as e:
                logger.warning(
                    f"⚠️ Tentativa {attempt+1}/{MAX_RETRIES} falhou na validação visual de imagem ({filename}): {str(e)[:100]}..."
                )
                if attempt < MAX_RETRIES - 1:
                    await asyncio.sleep(0.5 * (attempt + 1))

        return False

    except Exception as e:
        logger.error(f"❌ Erro na validação visual da imagem ({filename}): {e}")
        return ValidationError(error=f"Erro ao processar imagem: {str(e)}")


async def validate_text_content(text: str, filename: str) -> bool | ValidationError:
    """
    Usa o modelo de texto do Gemini para validar se o texto extraído é de um currículo.
    """
    if not client:
        return ValidationError(error="Cliente Gemini não configurado.")

    try:
        logger.debug(f"🔍 Validação de texto com Gemini: {filename}")

        prompt = f"""
        Analise o texto a seguir e determine se é um currículo/CV válido.

        TEXTO:
        "{text[:3000]}"
        """

        config = types.GenerateContentConfig(
            system_instruction="Você é um especialista em análise de documentos de RH.",
            temperature=0.1,
            response_mime_type="application/json",
            response_schema=LLMContentValidationOutput,
        )

        for attempt in range(MAX_RETRIES):
            try:
                response = await client.aio.models.generate_content(
                    model=MODEL_NAME,
                    contents=prompt,
                    config=config,
                )

                if response.parsed and hasattr(response.parsed, "is_resume"):
                    return response.parsed.is_resume

                data = json.loads(response.text)
                parsed = LLMContentValidationOutput(**data)
                return parsed.is_resume

            except Exception as e:
                logger.warning(
                    f"⚠️ Tentativa {attempt+1}/{MAX_RETRIES} falhou na validação de texto ({filename}): {str(e)[:100]}..."
                )
                if attempt < MAX_RETRIES - 1:
                    await asyncio.sleep(0.5 * (attempt + 1))

        return False

    except Exception as e:
        logger.error(f"❌ Erro na validação de texto ({filename}): {e}")
        return ValidationError(error=f"Erro ao processar texto: {str(e)}")

