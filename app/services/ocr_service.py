import asyncio
import pytesseract
import cv2
import numpy as np
import fitz
import io
import logging
from pdf2image import convert_from_bytes
from PIL import Image
from ..utils import validation_service
from ..models.models import OcrResponse, OcrError

logger = logging.getLogger(__name__)


async def extract_text_from_file(file_bytes: bytes, filename: str) -> OcrResponse | OcrError:
    ext = filename.lower().split(".")[-1]

    if ext in ("png", "jpg", "jpeg"):
        return await _process_image_file(file_bytes, filename)

    elif ext == "pdf":
        return await _process_pdf_file(file_bytes, filename)

    else:
        return OcrError(
            error="Erro: Tipo de arquivo não suportado. Use PDF, PNG, JPG ou JPEG."
        )


async def _process_image_file(file_bytes: bytes, filename: str) -> OcrResponse | OcrError:
    try:
        logger.debug(f"🖼️ Processando imagem: {filename}")
        # Validação visual da imagem com IA
        if not await _validate_image(file_bytes, filename):
            return OcrError(error=f"Arquivo {filename} rejeitado, não é um currículo.")
        
        # Preprocessamento e OCR (executado em threadpool para não bloquear o loop de evento)
        processed_image = await asyncio.to_thread(preprocess_image, file_bytes)
        text = await asyncio.to_thread(pytesseract.image_to_string, processed_image, lang="por+eng")
        return OcrResponse(text=text)
    except Exception as e:
        return OcrError(error=f"Erro ao processar imagem {filename} com OCR: {e}")


async def _process_pdf_file(file_bytes: bytes, filename: str) -> OcrResponse | OcrError:
    text_content = _extract_text_direct_pdf(file_bytes, filename)

    if len(text_content.strip()) > 200:
        if not await _validate_text(text_content, filename):
            return OcrError(error=f"Arquivo {filename} rejeitado, não é um currículo.")
        return OcrResponse(text=text_content)

    return await _pdf_ocr_fallback(file_bytes, filename)


def _extract_text_direct_pdf(file_bytes: bytes, filename: str) -> str:
    try:
        pdf_document = fitz.open(stream=file_bytes, filetype="pdf")
        text = "".join([page.get_text() for page in pdf_document])
        pdf_document.close()
        return text
    except Exception as e:
        logger.debug(f"🔄 Falha extração direta PDF ({filename}): {str(e)[:50]}...")
        return ""


async def _pdf_ocr_fallback(file_bytes: bytes, filename: str) -> OcrResponse | OcrError:
    try:
        pages = await asyncio.to_thread(convert_from_bytes, file_bytes)
        ocr_text = ""
        for i, page in enumerate(pages):
            img_bytes = _pil_image_to_bytes(page)
            if not await _validate_image(img_bytes, filename, page_index=i):
                return OcrError(
                    error=f"Arquivo {filename} rejeitado, não é um currículo"
                )
            processed_image = await asyncio.to_thread(preprocess_image, img_bytes)
            page_text = await asyncio.to_thread(pytesseract.image_to_string, processed_image, lang="por+eng")
            ocr_text += f"\n--- Página {i+1} ---\n{page_text}"
        if not ocr_text.strip():
            return OcrError(error="OCR não conseguiu extrair texto do PDF.")
        return OcrResponse(text=ocr_text)
    except Exception as e:
        return OcrError(error=f"Erro crítico no fallback de OCR para PDF: {e}")


def _pil_image_to_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


async def _validate_image(file_bytes: bytes, filename: str, page_index: int = None) -> bool:
    try:
        validation_result = await validation_service.validate_image_content(
            file_bytes, filename
        )
        if isinstance(validation_result, validation_service.ValidationError):
            logger.warning(
                f"⚠️ Validação falhou ({filename}): {validation_result.error}"
            )
            return False
        if not validation_result:
            logger.warning(f"⚠️ Imagem não é um currículo ({filename})")
            return False
        logger.debug(f"✅ Imagem validada: {filename}")
        return True
    except Exception as e:
        logger.warning(f"⚠️ Erro na validação da imagem ({filename}): {e}")
        return False


async def _validate_text(text: str, filename: str) -> bool:
    try:
        validation_result = await validation_service.validate_text_content(text, filename)
        if isinstance(validation_result, validation_service.ValidationError):
            logger.warning(
                f"⚠️ Texto não é um currículo ({filename}): {validation_result.error}"
            )
            return False
        if not validation_result:
            logger.warning(f"⚠️ Texto não é um currículo ({filename})")
            return False
        logger.debug(f"✅ Texto validado: {filename}")
        return True
    except Exception as e:
        logger.warning(f"⚠️ Erro na validação de texto ({filename}): {e}")
        return False


def preprocess_image(image_bytes: bytes) -> Image.Image:
    try:
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        denoised = cv2.medianBlur(gray, 3)
        processed = cv2.adaptiveThreshold(
            denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )
        success, buffer = cv2.imencode(".png", processed)
        if not success:
            raise ValueError("Falha ao codificar imagem")
        return Image.open(io.BytesIO(buffer))
    except Exception as e:
        logger.warning(f"⚠️ Falha no preprocessamento, usando imagem original: {e}")
        return Image.open(io.BytesIO(image_bytes))

