from fastapi import HTTPException
from app.utils.utils import validate_form_inputs, validate_file_list, get_score
from app.services.database_service import log_request_async
from app.services.llm_service import validate_query
from .processing_service import process_resumes_concurrently
from app.config.constants import MAX_RETRIES
import logging
import time

logger = logging.getLogger(__name__)


class AnalyzeService:
    def __init__(self, db_available: bool):
        self.db_available = db_available

    async def run_analysis(self, request_id, user_id, files, query=None):
        start = time.time()
        logger.info(f"🎯 Nova requisição: {request_id} | User: {user_id}")

        # ✅ Validação
        validate_form_inputs(request_id, user_id, query)
        validate_file_list(files)

        if query and not validate_query(query):
            raise HTTPException(
                status_code=422,
                detail="Query inválida. Forneça uma query relevante para análise de currículo.",
            )

        # ✅ Processamento
        results = await process_resumes_concurrently(files, query)
        success = [r for r in results if isinstance(r, dict) and "error" not in r]
        failed = [r for r in results if isinstance(r, dict) and "error" in r]

        if not success:
            await self._log_failure(request_id, user_id, query, time.time() - start)
            raise HTTPException(
                status_code=422,
                detail={
                    "message": f"Nenhum currículo pôde ser processado após {MAX_RETRIES} tentativas.",
                    "failed_files": [r["filename"] for r in failed],
                    "request_id": request_id,
                },
            )

        # ✅ Pós-processamento
        if query:
            # Limitar a 5 melhores respostas
            success = sorted(success, key=get_score, reverse=True)[:5]

        response = {
            "request_id": request_id,
            "results": success,
            "failed_results": [r.get("filename") for r in failed],
        }

        # ✅ Log final
        await log_request_async(
            {
                "request_id": request_id,
                "user_id": user_id,
                "query": query,
                "resultado": response["results"],
                "processing_time": round(time.time() - start, 2),
                "file_count": len(files),
                "success_count": len(success),
                "error_count": len(failed),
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
