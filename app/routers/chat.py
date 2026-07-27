import asyncio
import json
import logging
import time
import uuid
from typing import AsyncIterator

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from app.config import ACTIVE_POOL_SIZE
from app.cookie_manager import cm
from app.kimik3_client import (
    AuthenticationError,
    EmptyResponseError,
    PromptRejectedError,
    UpstreamError,
    UpstreamRateLimitError,
    UpstreamTransientError,
    stream_deepseek_response,
)
from app.models import AccountState
from app.routers.model_list import DEFAULT_MODEL, normalize_model

log = logging.getLogger("deepseek_proxy.chat")
router = APIRouter()


def messages_to_text(messages: list[dict]) -> str:
    parts = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if isinstance(content, list):
            content = " ".join(c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text")
        parts.append(f"[{role.capitalize()}]: {content}")
    return "\n".join(parts)


def _request_flag(body: dict, name: str, default: bool = False) -> bool:
    value = body.get(name)
    if value is None and isinstance(body.get("extra_body"), dict):
        value = body["extra_body"].get(name)
    if value is None:
        return default
    if isinstance(value, dict):
        return bool(value.get("enabled", True))
    return bool(value)


def _error_response(error: Exception) -> JSONResponse:
    if isinstance(error, PromptRejectedError):
        status_code = 422
        error_type = "invalid_request_error"
    elif isinstance(error, UpstreamRateLimitError):
        status_code = 429
        error_type = "rate_limit_error"
    elif isinstance(error, (EmptyResponseError, UpstreamTransientError, UpstreamError)):
        status_code = 502
        error_type = "upstream_error"
    else:
        status_code = 500
        error_type = "server_error"

    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "message": str(error),
                "type": error_type,
                "code": getattr(error, "code", error_type),
            }
        },
    )


async def _close_generator(gen: AsyncIterator[str] | None) -> None:
    if gen is None:
        return
    close = getattr(gen, "aclose", None)
    if close is None:
        return
    try:
        await close()
    except Exception:
        pass


async def _execute_with_retry(
    prompt_text: str,
    model: str,
    *,
    reasoning: bool,
    web_search: bool,
) -> tuple[AccountState, AsyncIterator[str]]:
    # Keep the upstream payload constrained to the model advertised by this
    # proxy even when this helper is called outside the HTTP route.
    model = normalize_model(model)
    attempted_emails: set[str] = set()
    last_error: Exception | None = None

    for attempt in range(ACTIVE_POOL_SIZE):
        try:
            acc = await cm.acquire_next(attempted_emails)
        except RuntimeError as exc:
            last_error = exc
            break

        attempted_emails.add(acc.email)
        gen: AsyncIterator[str] | None = None
        try:
            gen = stream_deepseek_response(
                prompt_text,
                acc,
                model,
                reasoning=reasoning,
                web_search=web_search,
            )
            first_chunk = await gen.__anext__()
        except asyncio.CancelledError:
            try:
                await _close_generator(gen)
            finally:
                cm.release_account(acc)
            raise
        except AuthenticationError as exc:
            last_error = exc
            log.warning(f"Account authentication failed on {acc.email}: {exc}")
            await _close_generator(gen)
            try:
                await cm.invalidate_account(acc, "cookie_expired")
            finally:
                cm.release_account(acc)
        except PromptRejectedError:
            await _close_generator(gen)
            cm.release_account(acc)
            raise
        except StopAsyncIteration:
            last_error = EmptyResponseError("empty upstream stream")
            log.warning(f"Empty upstream stream on {acc.email}")
            await _close_generator(gen)
            cm.release_account(acc)
            cm.record_request_failure(acc, "empty_response")
        except UpstreamError as exc:
            last_error = exc
            log.warning(f"Upstream error on {acc.email}: {exc.code} | {exc}")
            await _close_generator(gen)
            cm.release_account(acc)
            cm.record_request_failure(acc, exc.code)
            if not exc.retryable:
                raise
        except Exception as exc:
            last_error = exc
            log.warning(f"Request error on {acc.email}: {type(exc).__name__}: {exc}")
            await _close_generator(gen)
            cm.release_account(acc)
            cm.record_request_failure(acc, type(exc).__name__)
        else:
            async def _merged_gen(
                leased_acc: AccountState = acc,
                upstream_gen: AsyncIterator[str] = gen,
                initial_chunk: str = first_chunk,
            ) -> AsyncIterator[str]:
                try:
                    yield initial_chunk
                    async for chunk in upstream_gen:
                        yield chunk
                except PromptRejectedError as exc:
                    log.warning(f"Upstream prompt error during stream on {leased_acc.email}: {exc}")
                    raise
                except Exception as exc:
                    log.warning(f"Upstream stream interrupted on {leased_acc.email}: {type(exc).__name__}: {exc}")
                    cm.record_request_failure(leased_acc, type(exc).__name__)
                    raise
                finally:
                    await _close_generator(upstream_gen)
                    cm.release_account(leased_acc)

            return acc, _merged_gen()

        if attempt + 1 < ACTIVE_POOL_SIZE:
            await asyncio.sleep(min(0.25 * (2 ** attempt), 1.0))

    detail = str(last_error) if last_error else "no upstream account available"
    raise UpstreamTransientError(
        f"all {len(attempted_emails)} upstream attempts failed; last_error={detail}"
    )


@router.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    messages = body.get("messages", [])
    stream = body.get("stream", False)
    model = normalize_model(body.get("model", DEFAULT_MODEL))
    reasoning = _request_flag(body, "reasoning", False)
    web_search = _request_flag(body, "web_search", _request_flag(body, "webSearch", False))

    if not messages:
        raise HTTPException(400, "messages 不能为空")

    prompt_text = messages_to_text(messages)

    if stream:
        try:
            acc, gen = await _execute_with_retry(
                prompt_text,
                model,
                reasoning=reasoning,
                web_search=web_search,
            )
        except Exception as exc:
            return _error_response(exc)

        async def sse_generator():
            completed = False
            try:
                resp_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
                now = int(time.time())

                def _sse(obj):
                    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"

                yield _sse({"id": resp_id, "object": "chat.completion.chunk", "created": now, "model": model,
                            "choices": [
                                {"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]})

                async for text in gen:
                    yield _sse({"id": resp_id, "object": "chat.completion.chunk", "created": now, "model": model,
                                "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]})

                cm.record_usage(acc)
                completed = True
                yield _sse({"id": resp_id, "object": "chat.completion.chunk", "created": now, "model": model,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
                yield "data: [DONE]\n\n"
            except Exception as exc:
                error = {
                    "message": str(exc),
                    "type": "upstream_error",
                    "code": getattr(exc, "code", "upstream_stream_error"),
                }
                yield f"data: {json.dumps({'error': error}, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"
            finally:
                if not completed:
                    await _close_generator(gen)

        return StreamingResponse(sse_generator(), media_type="text/event-stream")

    # 非流式
    try:
        acc, gen = await _execute_with_retry(
            prompt_text,
            model,
            reasoning=reasoning,
            web_search=web_search,
        )
        parts = []
        async for chunk in gen: parts.append(chunk)
        full_text = "".join(parts)
        cm.record_usage(acc)
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": full_text}, "finish_reason": "stop"}]
        }
    except Exception as exc:
        return _error_response(exc)
