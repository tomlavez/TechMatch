from typing import Optional
from fastapi import HTTPException
from app.utils.utils import validate_form_inputs, validate_file_list, get_score
from app.services.database_service import log_request_async
from app.services.llm_service import validate_query
from .processing_service import process_resumes_concurrently
from app.config.constants import MAX_RETRIES
from app.models.models import AnalysisResponse, ResumeResult
import logging
import time

logger = logging.getLogger(__name__)


class AnalyzeService:
    def __init__(self, db_available: bool):
        self.db_available = db_available

    async def run_analysis(self, request_id: str, user_id: str, files, query: Optional[str] = None):
        start = time.time()
        logger.info(f"🎯 Nova requisição: {request_id} | User: {user_id}")

        # ✅ Validação dos inputs
        validate_form_inputs(request_id, user_id, query)
        validate_file_list(files)

        if query and not await validate_query(query):
            raise HTTPException(
                status_code=422,
                detail="Query inválida. Forneça uma query relevante para análise de currículo.",
            )

        # ✅ Processamento assíncrono dos currículos
        results = await process_resumes_concurrently(files, query)
        
        success = [r for r in results if getattr(r, "error", None) is None]
        failed = [r for r in results if getattr(r, "error", None) is not None]

        if not success:
            await self._log_failure(request_id, user_id, query, time.time() - start)
            raise HTTPException(
                status_code=422,
                detail={
                    "message": f"Nenhum currículo pôde ser processado após {MAX_RETRIES} tentativas.",
                    "failed_files": [getattr(r, "filename", "desconhecido") for r in failed],
                    "request_id": request_id,
                },
            )

        # ✅ Pós-processamento e ordenação por score
        if query:
            success = sorted(success, key=get_score, reverse=True)[:5]

        results_list = [
            ResumeResult(
                filename=r.filename,
                score=r.score if r.score is not None else 0.0,
                summary=r.summary or ""
            )
            for r in success
        ]
        failed_files = [r.filename for r in failed]

        response = AnalysisResponse(
            request_id=request_id,
            results=results_list,
            failed_results=failed_files
        )

        # ✅ Log assíncrono no MongoDB
        await log_request_async(
            {
                "request_id": request_id,
                "user_id": user_id,
                "query": query,
                "resultado": [r.model_dump() for r in results_list],
                "processing_time": round(time.time() - start, 2),
                "file_count": len(files),
                "success_count": len(results_list),
                "error_count": len(failed_files),
            }
        )

        return response

    async def _log_failure(self, request_id, user_id, query, duration):
        await log_request_async(
            {
                "request_id": request_id,
                "user_id": user_id,
                "query": query,
                "resultado": "falha_total",
                "processing_time": duration,
            }
        )
        logger.error(f"❌ Falha total no processamento - {request_id}")

