import asyncio
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
import re
from time import perf_counter
import uuid

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.concurrency import run_in_threadpool

from app.api.errors import APIError
from app.api.request_logging import RequestFileLoggingMiddleware
from app.Preprocessing.state_builder import StateBuilder
from app.api.routes.generation import models_router
from app.api.routes.generation import router as generation_router
from app.api.routes.health import router as health_router
from app.api.routes.preprocessing import router as preprocessing_router
from app.api.routes.rag_generation import router as rag_generation_router
from app.api.routes.simple_generation import router as simple_generation_router
from app.models.llm_model import QwenModel
from app.Preprocessing.anonymizer import MessageAnonymizer
from app.Preprocessing.classifier import MessageClassifier
from app.Preprocessing.cleaner import MessageCleaner
from app.Preprocessing.extractor import FactExtractor
from app.services.document_chunker import DocumentChunker
from app.services.embedding_service import EmbeddingService
from app.services.generation_service import GenerationService
from app.services.llm_service import LLMService
from app.services.prompt_service import PromptService
from app.services.rag_generation_service import RagGenerationService
from app.services.simple_generation_service import SimpleGenerationService
from app.services.reference_document_loader import ReferenceDocumentLoader
from app.services.retriever import Retriever
from app.services.vector_store import ChromaVectorStore


logger = logging.getLogger(__name__)
_CORRELATION_ID_PATTERN = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")


def _correlation_id(request: Request) -> str:
    return getattr(request.state, "correlation_id", str(uuid.uuid4()))


def _error_response(
    request: Request,
    status_code: int,
    code: str,
    message: str,
    details: list[dict[str, str]] | None = None,
) -> JSONResponse:
    error = {
        "code": code,
        "message": message,
        "correlation_id": _correlation_id(request),
    }
    if details:
        error["details"] = details
    return JSONResponse(
        status_code=status_code,
        content={"success": False, "error": error},
        headers={"X-Correlation-ID": error["correlation_id"]},
    )


def _log_api_error(
    request: Request,
    status_code: int,
    code: str,
    error: Exception | None = None,
) -> None:
    log_method = logger.warning if status_code < 500 else logger.error
    extra: dict[str, str | int] = {
        "correlation_id": _correlation_id(request),
        "status_code": status_code,
        "error_code": code,
    }
    cause = error
    while cause is not None and cause.__cause__ is not None:
        cause = cause.__cause__
    if error is not None:
        extra["exception_type"] = type(cause).__name__
    model_name = getattr(request.state, "llm_model_name", None)
    http_status = getattr(request.state, "llm_http_status", None)
    if model_name is not None:
        extra["model_name"] = model_name
    if http_status is not None:
        extra["model_http_status"] = http_status
    log_method(
        "api_error code=%s status=%s correlation_id=%s exception_type=%s model_name=%s model_http_status=%s",
        code,
        status_code,
        extra["correlation_id"],
        extra.get("exception_type", "none"),
        extra.get("model_name", "none"),
        extra.get("model_http_status", "none"),
        extra=extra,
    )


def _read_bool_setting(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default

    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean value.")


def _model_generation_parameters(
    prefix: str,
    defaults: dict[str, int | float | bool],
) -> dict[str, int | float | bool]:
    import math
    
    default_do_sample = defaults["do_sample"]
    if not isinstance(default_do_sample, bool):
        raise TypeError("do_sample default must be a boolean value.")

    temperature = float(
        os.getenv(f"{prefix}_TEMPERATURE", str(defaults["temperature"]))
    )
    if math.isnan(temperature) or math.isinf(temperature):
        raise ValueError(f"{prefix}_TEMPERATURE must be a valid number, not 'nan' or 'inf'.")
    
    top_p = float(os.getenv(f"{prefix}_TOP_P", str(defaults["top_p"])))
    if math.isnan(top_p) or math.isinf(top_p):
        raise ValueError(f"{prefix}_TOP_P must be a valid number, not 'nan' or 'inf'.")
    
    return {
        "max_new_tokens": int(
            os.getenv(f"{prefix}_MAX_NEW_TOKENS", str(defaults["max_new_tokens"]))
        ),
        "do_sample": _read_bool_setting(
            f"{prefix}_DO_SAMPLE", default_do_sample
        ),
        "temperature": temperature,
        "top_p": top_p,
    }


def _create_default_state_builder() -> StateBuilder:
    extractor = FactExtractor()
    classifier = MessageClassifier(
        model_name=os.getenv(
            "ZERO_SHOT_CLASSIFIER_MODEL",
            MessageClassifier.MODEL_NAME,
        )
    )
    return StateBuilder(
        cleaner=MessageCleaner.clean,
        anonymizer=MessageAnonymizer.anonymize,
        extractor=extractor.extract,
        classifier=classifier.classify,
    )


def create_app(
    state_builder: StateBuilder | None = None,
    generation_service: GenerationService | SimpleGenerationService | None = None,
    reference_documents_dir: str | Path | None = None,
    retriever: Retriever | None = None,
    retrieval_enabled: bool | None = None,
    mode: str | None = None,
) -> FastAPI:
    mode = mode if mode is not None else os.getenv("APP_MODE", "simple")
    if mode not in {"simple", "legacy"}:
        raise ValueError("APP_MODE must be 'simple' or 'legacy'.")
    legacy_mode = mode == "legacy"
    if state_builder is None:
        state_builder = _create_default_state_builder()
    if not legacy_mode:
        reference_documents_dir = None
        retriever = None
        retrieval_enabled = False

    configured_documents_dir = reference_documents_dir
    if isinstance(configured_documents_dir, str) and not configured_documents_dir.strip():
        raise ValueError("reference_documents_dir must not be empty.")
    reference_documents = None
    if configured_documents_dir is not None:
        try:
            reference_documents = ReferenceDocumentLoader(
                configured_documents_dir
            ).load()
        except (OSError, UnicodeError) as error:
            logger.error(
                "reference_documents_unavailable",
                extra={"exception_type": type(error).__name__},
            )
    reference_document_chunks = (
        DocumentChunker().chunk_documents(reference_documents)
        if reference_documents is not None
        else None
    )
    if retrieval_enabled is None:
        retrieval_enabled = _read_bool_setting("RETRIEVAL_ENABLED", False)
    vector_stores: dict[str, ChromaVectorStore] = {}
    retrievers: dict[str, Retriever] = {}
    if retriever is None and retrieval_enabled:
        embedding_service = EmbeddingService(
            model_name=os.getenv(
                "EMBEDDING_MODEL_NAME",
                "intfloat/multilingual-e5-small",
            )
        )
        for bank in ("OTP", "Raiffeisen"):
            bank_vector_store = ChromaVectorStore(bank=bank)
            vector_stores[bank] = bank_vector_store
            retrievers[bank] = Retriever.from_environment(
                embedding_service,
                bank_vector_store,
            )
        retriever = retrievers["OTP"]
    elif retriever is not None:
        retrievers["OTP"] = retriever

    if generation_service is None:
        generation_parameters = {
            "max_new_tokens": int(os.getenv("LLM_MAX_NEW_TOKENS", "512")),
            "do_sample": _read_bool_setting("LLM_DO_SAMPLE", False),
            "temperature": float(os.getenv("LLM_TEMPERATURE", "1.0")),
            "top_p": float(os.getenv("LLM_TOP_P", "1.0")),
        }
        
        qwen2_5_params = _model_generation_parameters("QWEN2_5", generation_parameters)

        default_model_name = os.getenv(
            "DEFAULT_LLM_MODEL",
            "qwen2.5-0.5b-instruct" if legacy_mode else "qwen2.5-1.5b-instruct",
        )
        models = {
            default_model_name: QwenModel(
                model_name=os.getenv(
                    "QWEN2_5_MODEL_NAME",
                    os.getenv(
                        "QWEN_MODEL_NAME",
                        "Qwen/Qwen2.5-0.5B-Instruct"
                        if legacy_mode
                        else "Qwen/Qwen2.5-1.5B-Instruct",
                    ),
                ),
                **qwen2_5_params,
            )
        }

        default_model = default_model_name
        llm_service = LLMService(
            models=models,
            default_model=default_model,
        )

        default_prompt = os.getenv("DEFAULT_PROMPT_NAME", "v1.1") if legacy_mode else "prompt"
        try:
            prompt_service = PromptService(
                prompt_names=None if legacy_mode else {default_prompt}
            )
            prompt_service.get_prompt(default_prompt)
        except (OSError, UnicodeError, KeyError, ValueError) as error:
            logger.error(
                "generation_prompt_configuration_unavailable",
                extra={
                    "prompt_name": default_prompt,
                    "exception_type": type(error).__name__,
                },
            )
            generation_service = None
        else:
            if legacy_mode:
                generation_service = GenerationService(
                    prompt_service=prompt_service,
                    llm_service=llm_service,
                    default_prompt=default_prompt,
                )
            else:
                generation_service = SimpleGenerationService(
                    prompt_service=prompt_service,
                    llm_service=llm_service,
                )
    else:
        llm_service = getattr(generation_service, "llm_service", None)

    rag_service = RagGenerationService()
    rag_warmup_enabled = _read_bool_setting("RAG_WARMUP_ENABLED", True)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if rag_warmup_enabled:
            try:
                if llm_service is None:
                    raise RuntimeError("The language model service is unavailable.")
                logger.info("RAG warmup: embedding model starting")
                start = perf_counter()
                await run_in_threadpool(rag_service.warm_up)
                logger.info("RAG warmup: embedding model ready (%.1f s)", perf_counter() - start)
                logger.info("RAG warmup: language model starting")
                start = perf_counter()
                configuration = llm_service.model_configuration(
                    llm_service.default_model, {"max_new_tokens": 1}
                )
                await run_in_threadpool(llm_service.execute, ".", configuration)
                logger.info("RAG warmup: language model ready (%.1f s)", perf_counter() - start)
            except Exception:
                logger.exception("RAG warmup failed; application startup aborted")
                for bank_vector_store in vector_stores.values():
                    bank_vector_store.close()
                raise

        if not legacy_mode:
            yield
            return

        # Startup: Preload all models to avoid lazy-load timeout on first request
        logger.info("model_warmup_starting")
        warmup_start = __import__("time").perf_counter()
        
        if generation_service is not None and llm_service is not None:
            default_model = llm_service.default_model
            llm_model = llm_service._models[default_model]
            if not rag_warmup_enabled:
                try:
                    model_start = __import__("time").perf_counter()
                    llm_model.generate(".")
                    model_time = __import__("time").perf_counter() - model_start
                    logger.info(
                        "model_warmup_complete",
                        extra={"model": default_model, "duration_ms": int(model_time * 1000)},
                    )
                except Exception as error:
                    logger.warning(
                        "model_warmup_failed",
                        extra={"model": default_model, "error_type": type(error).__name__},
                    )
            
            # Preload NER model (if state_builder is configured)
            if state_builder is not None:
                try:
                    ner_start = __import__("time").perf_counter()
                    state_builder.extractor.ner_model.extract_entities(".")
                    ner_time = __import__("time").perf_counter() - ner_start
                    logger.info(
                        "model_warmup_complete",
                        extra={"model": "ner", "duration_ms": int(ner_time * 1000)},
                    )
                except Exception as error:
                    logger.warning(
                        "model_warmup_failed",
                        extra={"model": "ner", "error_type": type(error).__name__},
                    )
                
                # Preload Classifier model
                try:
                    classifier_start = __import__("time").perf_counter()
                    state_builder.classifier.classify(".")
                    classifier_time = __import__("time").perf_counter() - classifier_start
                    logger.info(
                        "model_warmup_complete",
                        extra={"model": "classifier", "duration_ms": int(classifier_time * 1000)},
                    )
                except Exception as error:
                    logger.warning(
                        "model_warmup_failed",
                        extra={"model": "classifier", "error_type": type(error).__name__},
                    )
        
        warmup_total = __import__("time").perf_counter() - warmup_start
        logger.info("model_warmup_finished", extra={"duration_ms": int(warmup_total * 1000)})
        
        try:
            yield
        finally:
            for bank_vector_store in vector_stores.values():
                bank_vector_store.close()

    application = FastAPI(
        title="Comply Flow AI Service",
        version="1.0.0",
        lifespan=lifespan,
    )

    @application.middleware("http")
    async def timeout_middleware(request: Request, call_next):
        """Enforce request timeout to prevent long-running operations from blocking."""
        timeout_seconds = 600
        try:
            response = await asyncio.wait_for(call_next(request), timeout=timeout_seconds)
            return response
        except asyncio.TimeoutError:
            correlation_id = getattr(request.state, "correlation_id", str(uuid.uuid4()))
            logger.warning(
                "api_request_timeout",
                extra={
                    "correlation_id": correlation_id,
                    "path": request.url.path,
                    "method": request.method,
                    "timeout_seconds": timeout_seconds,
                },
            )
            return JSONResponse(
                status_code=504,
                headers={"X-Correlation-ID": correlation_id},
                content={
                    "error": "GATEWAY_TIMEOUT",
                    "message": f"The request timed out after {timeout_seconds} seconds.",
                    "correlation_id": correlation_id,
                },
            )

    @application.middleware("http")
    async def log_api_request(request: Request, call_next):
        supplied_id = request.headers.get("X-Correlation-ID", "")
        correlation_id = (
            supplied_id
            if _CORRELATION_ID_PATTERN.fullmatch(supplied_id)
            else str(uuid.uuid4())
        )
        request.state.correlation_id = correlation_id
        operation = f"{request.method} {request.url.path}"
        logger.info(
            "api_request_started",
            extra={"correlation_id": correlation_id, "operation": operation},
        )
        try:
            response = await call_next(request)
        except Exception as error:
            _log_api_error(
                request,
                500,
                "INTERNAL_SERVER_ERROR",
                error,
            )
            return _error_response(
                request,
                500,
                "INTERNAL_SERVER_ERROR",
                "An unexpected internal error occurred.",
            )

        response.headers["X-Correlation-ID"] = correlation_id
        log_method = logger.warning if response.status_code >= 400 else logger.info
        log_method(
            "api_request_completed",
            extra={
                "correlation_id": correlation_id,
                "operation": operation,
                "status_code": response.status_code,
            },
        )
        return response

    if legacy_mode:
        request_log_file = os.getenv("REQUEST_LOG_FILE", "logs/requests.jsonl").strip()
        if not request_log_file:
            raise ValueError("REQUEST_LOG_FILE must not be empty.")
        request_log_path = Path(request_log_file)
        if not request_log_path.is_absolute():
            request_log_path = Path(__file__).resolve().parents[1] / request_log_path
        application.add_middleware(
            RequestFileLoggingMiddleware,
            log_file=request_log_path,
        )

    @application.exception_handler(APIError)
    async def handle_api_error(request: Request, error: APIError):
        _log_api_error(request, error.status_code, error.code, error)
        return _error_response(
            request,
            error.status_code,
            error.code,
            error.message,
        )

    @application.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, error: RequestValidationError):
        _log_api_error(request, 422, "VALIDATION_ERROR", error)
        details = [
            {
                "field": ".".join(str(part) for part in item["loc"]),
                "code": str(item["type"]),
            }
            for item in error.errors()
        ]
        return _error_response(
            request,
            422,
            "VALIDATION_ERROR",
            "The request has an invalid structure or field value.",
            details,
        )

    @application.exception_handler(StarletteHTTPException)
    async def handle_http_error(request: Request, error: StarletteHTTPException):
        code, message = {
            404: ("RESOURCE_NOT_FOUND", "The requested resource was not found."),
            405: ("METHOD_NOT_ALLOWED", "The request method is not supported."),
        }.get(error.status_code, ("HTTP_ERROR", "The request could not be completed."))
        _log_api_error(request, error.status_code, code, error)
        return _error_response(request, error.status_code, code, message)

    @application.exception_handler(Exception)
    async def handle_internal_error(request: Request, error: Exception):
        _log_api_error(request, 500, "INTERNAL_SERVER_ERROR", error)
        return _error_response(
            request,
            500,
            "INTERNAL_SERVER_ERROR",
            "An unexpected internal error occurred.",
        )

    application.state.state_builder = state_builder
    application.state.generation_service = generation_service
    application.state.rag_generation_service = rag_service
    application.state.llm_service = llm_service
    application.state.reference_documents = reference_documents
    application.state.reference_document_chunks = reference_document_chunks
    application.state.retriever = retriever
    application.state.retrievers = retrievers
    application.state.vector_stores = vector_stores
    application.state.vector_store = vector_stores.get("OTP")

    application.include_router(generation_router if legacy_mode else simple_generation_router)
    application.include_router(rag_generation_router)
    application.include_router(models_router)
    application.include_router(health_router)
    application.include_router(preprocessing_router)

    return application


# Initialize the app with the local Qwen model.
app = create_app()