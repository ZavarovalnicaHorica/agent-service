from __future__ import annotations
import logging
import os
import re
from typing import TypeVar, TYPE_CHECKING
import json
import time

from dotenv import load_dotenv
if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)

load_dotenv()

T = TypeVar("T", bound=BaseModel)


class LLMError(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        retryable: bool = False,
    ):
        super().__init__(message)
        self.code = code
        self.retryable = retryable


# ----------------------------------
# Provider configuration
# ----------------------------------

def get_provider() -> str:
    return os.getenv(
        "LLM_PROVIDER", "groq"
    ).strip().lower()


def get_llm() -> BaseChatModel:
    provider = get_provider()

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=os.getenv(
                "GEMINI_MODEL", "gemini-3.8-flash"
            ),
            google_api_key=os.environ["GOOGLE_API_KEY"],
            max_retries=0,
            timeout=60,
        )

    if provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=os.getenv(
                "GROQ_MODEL", "qwen/qwen3.8-27b"
            ),
            api_key=os.environ["GROQ_API_KEY"],
            temperature=0,
            max_retries=0,
            timeout=60,
        )

    if provider == "openrouter":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=os.environ["OPENROUTER_MODEL"],
            api_key=os.environ["OPENROUTER_API_KEY"],
            base_url="https://openrouter.ai/api/v1",
            temperature=0,
            max_retries=0,
            timeout=60,
        )

    if provider == "azure":
        from langchain_openai import AzureChatOpenAI

        return AzureChatOpenAI(
            azure_deployment=os.environ[
                "AZURE_OPENAI_DEPLOYMENT"
            ],
            azure_endpoint=os.environ[
                "AZURE_OPENAI_ENDPOINT"
            ],
            api_key=os.environ[
                "AZURE_OPENAI_API_KEY"
            ],
            api_version=os.environ[
                "AZURE_OPENAI_API_VERSION"
            ],
            temperature=0,
            max_retries=0,
            timeout=60,
        )

    raise ValueError(
        f"Unsupported LLM provider: {provider}"
    )


def get_structured_output_method() -> str:
    provider = get_provider()

    # Models differ in how they support structured output.
    defaults = {
        "gemini": "json_schema",
        "groq": "json_mode",
        "openrouter": "function_calling",
        "azure": "json_schema",
    }

    method = os.getenv(
        "LLM_STRUCTURED_METHOD",
        defaults.get(provider, "json_schema"),
    ).strip().lower()

    if method not in (
        "json_schema",
        "function_calling",
        "json_mode",
    ):
        raise ValueError(
            f"Unsupported structured output method: {method}"
        )

    return method


# ----------------------------------
# Error handling
# ----------------------------------

def _exception_chain(exc: Exception):
    seen = set()
    current = exc

    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current

        current = (
            current.__cause__
            or current.__context__
        )


def _http_status(exc: Exception) -> int | None:
    for error in _exception_chain(exc):
        for attribute in ("status_code", "code"):
            value = getattr(error, attribute, None)

            if isinstance(value, int):
                return value

        response = getattr(error, "response", None)

        if response is not None:
            status = getattr(response, "status_code", None)

            if isinstance(status, int):
                return status

    match = re.search(
        r"\b(400|401|402|403|404|408|429|500|502|503|504)\b",
        str(exc),
    )

    return int(match.group(1)) if match else None


def _is_provider_error(exc: Exception) -> bool:
    provider_modules = (
        "google",
        "google_genai",
        "langchain_google_genai",
        "openai",
        "groq",
        "langchain_groq",
        "httpx",
        "httpcore",
    )

    return any(
        module == provider or module.startswith(provider + ".")
        for error in _exception_chain(exc)
        for module in (type(error).__module__,)
        for provider in provider_modules
    )


def _translate_error(exc: Exception) -> LLMError | None:
    if not _is_provider_error(exc):
        return None

    status = _http_status(exc)

    if status == 402:
        return LLMError(
            "BILLING_EXHAUSTED",
            "LLM credits are exhausted.",
        )

    if status == 429:
        return LLMError(
            "RATE_LIMITED",
            "LLM quota or rate limit exceeded.",
            retryable=True,
        )

    if status in (500, 502, 503, 504):
        return LLMError(
            "LLM_UNAVAILABLE",
            "LLM provider is temporarily unavailable.",
            retryable=True,
        )

    if status in (401, 403):
        return LLMError(
            "AUTH_ERROR",
            "LLM authentication or permission error.",
        )

    if status in (400, 404):
        return LLMError(
            "LLM_REQUEST_ERROR",
            "LLM rejected the request or model configuration.",
        )

    if status == 408:
        return LLMError(
            "LLM_TIMEOUT",
            "LLM request timed out.",
            retryable=True,
        )

    for error in _exception_chain(exc):
        if isinstance(error, TimeoutError):
            return LLMError(
                "LLM_TIMEOUT",
                "LLM request timed out.",
                retryable=True,
            )

        if isinstance(error, ConnectionError):
            return LLMError(
                "LLM_CONNECTION_ERROR",
                "Could not connect to the LLM provider.",
                retryable=True,
            )

    return LLMError(
        "LLM_PROVIDER_ERROR",
        "An unexpected LLM provider error occurred.",
    )


# ----------------------------------
# Public LLM interface
# ----------------------------------

def invoke_llm(
    messages: list,
    output_schema: type[T],
) -> T:
    """
    Invoke the selected LLM and return validated
    structured output.

    Provider is selected through LLM_PROVIDER.
    """

    try:
        from langchain_core.exceptions import OutputParserException
        llm = get_llm()

        method = get_structured_output_method()

        logger.info(
            "Invoking LLM provider=%s method=%s",
            get_provider(),
            method,
        )

        if method == "json_mode":
            # JSON-object mode works with vision without combining tool use
            # and native schema enforcement. Always validate locally.
            instructions = {"role": "system", "content": "Return only a JSON object matching this JSON schema: " + json.dumps(output_schema.model_json_schema())}
            # Merge into the existing system prompt for providers that allow only one.
            formatted = list(messages)
            if formatted and isinstance(formatted[0], dict) and formatted[0].get("role") == "system":
                formatted[0] = {**formatted[0], "content": formatted[0]["content"] + "\n" + instructions["content"]}
            else:
                formatted.insert(0, instructions)
            response = llm.bind(response_format={"type": "json_object"}).invoke(formatted)
            result = output_schema.model_validate_json(response.content)
        else:
            structured_llm = llm.with_structured_output(output_schema, method=method)
            result = structured_llm.invoke(messages)

        if result is None:
            raise LLMError(
                "INVALID_LLM_OUTPUT",
                "LLM returned an empty response.",
            )

        if not isinstance(result, output_schema):
            try:
                result = output_schema.model_validate(result)

            except (ValidationError, ValueError, TypeError) as exc:
                raise LLMError(
                    "INVALID_LLM_OUTPUT",
                    "LLM returned invalid structured data.",
                ) from exc

        return result

    except LLMError:
        raise
    except (ImportError, KeyError) as exc:
        raise LLMError("LLM_CONFIGURATION", "Provider package or configuration missing.") from exc
    except Exception as exc:
        if isinstance(
            exc,
            (ValidationError, OutputParserException),
        ):
            logger.warning("Invalid LLM output")

            raise LLMError(
                "INVALID_LLM_OUTPUT",
                "LLM response did not match the output schema.",
            ) from exc

        translated = _translate_error(exc)

        if translated is not None:
            logger.warning(
                "LLM failure [%s]",
                translated.code,
            )
            raise translated from exc

        if isinstance(exc, (ValueError, TypeError)):
            raise LLMError("INVALID_LLM_OUTPUT", "Invalid model output or configuration.") from exc
        # Unexpected programming errors are propagated.
        raise


def invoke_with_retry(messages, output_schema, attempts=3):
    """Bounded retries. Technical failure is never an approval."""
    for attempt in range(attempts):
        try:
            return invoke_llm(messages, output_schema)

        except LLMError as exc:
            if not exc.retryable or attempt == attempts - 1:
                raise

            if exc.code == "RATE_LIMITED":
                delay = 60 * (2 ** attempt)
            else:
                delay = 2 * (2 ** attempt)

            logger.warning(
                "Retrying LLM after %s in %s seconds (attempt %s/%s)",
                exc.code,
                delay,
                attempt + 2,
                attempts,
            )

            time.sleep(delay)

