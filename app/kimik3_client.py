import json
import logging
import random
import string
from typing import AsyncIterator, Optional

from curl_cffi.requests import AsyncSession

from app.config import COMMON_HEADERS, DEEPSEEK_API
from app.models import AccountState

log = logging.getLogger("deepseek_proxy.client")
IMPERSONATE = "chrome110"


class UpstreamError(RuntimeError):
    """上游返回了可识别的异常。"""

    code = "upstream_error"
    retryable = True


class EmptyResponseError(UpstreamError):
    code = "upstream_empty_response"


class UpstreamTransientError(UpstreamError):
    code = "upstream_transient_error"


class UpstreamRateLimitError(UpstreamTransientError):
    code = "upstream_rate_limited"


class PromptRejectedError(UpstreamError):
    code = "upstream_prompt_rejected"
    retryable = False


class AuthenticationError(PermissionError):
    pass


class ServerError(UpstreamError):
    code = "upstream_server_error"
    retryable = False


def _random_str(length: int = None, only_number: bool = False) -> str:
    if length is None:
        length = random.randint(8, 11)
    if only_number:
        return "".join(random.choices(string.digits, k=length))
    return "".join(random.choices(string.ascii_lowercase + string.digits, k=length))


def _response_excerpt(response, limit: int = 500) -> str:
    try:
        text = response.text or ""
    except Exception:
        return ""
    return " ".join(text.split())[:limit]


def _raise_for_http_status(response, operation: str) -> None:
    status = response.status_code
    if 200 <= status < 300:
        return

    excerpt = _response_excerpt(response)
    detail = f"{operation} HTTP {status}"
    if excerpt:
        detail += f": {excerpt}"

    if status in (401, 403):
        raise AuthenticationError(detail)
    if status == 429:
        raise UpstreamRateLimitError(detail)
    if status >= 500:
        raise UpstreamTransientError(detail)
    raise ServerError(detail)


def _stream_error_from_event(data: dict) -> UpstreamError:
    error = data.get("error")
    if isinstance(error, dict):
        error = error.get("message") or error.get("code") or json.dumps(error, ensure_ascii=False)
    message = str(
        data.get("errorText")
        or data.get("message")
        or error
        or data.get("finishReason")
        or "upstream stream error"
    )
    lowered = message.lower()

    if any(marker in lowered for marker in ("content-filter", "content filter", "moderation", "policy")):
        return PromptRejectedError(message)
    if any(marker in lowered for marker in ("unauthorized", "forbidden", "session", "sign in", "login")):
        return AuthenticationError(message)
    if any(marker in lowered for marker in ("rate limit", "too many requests", "overloaded", "temporarily")):
        return UpstreamRateLimitError(message)
    return UpstreamTransientError(message)

# ── 注册客户端 ────────────────────────────────────────────
class DeepSeekRegister:
    async def run(self) -> Optional[dict]:
        name = _random_str(only_number=True)
        email = f"{name}@qq.com"
        password = "pwd" + _random_str(8)

        try:
            async with AsyncSession(impersonate=IMPERSONATE, timeout=30) as session:
                # 1. 注册账号
                reg_payload = {"email": email, "password": password, "name": name}
                reg_resp = await session.post(
                    f"{DEEPSEEK_API}/auth/sign-up/email",
                    headers={**COMMON_HEADERS, "content-type": "application/json"},
                    json=reg_payload
                )

                if reg_resp.status_code not in (200, 201):
                    log.warning(f"注册接口返回异常: {reg_resp.status_code} - {reg_resp.text}")
                    return None

                # 2. 获取 session (促使 session 写入 cookie)
                sess_resp = await session.get(
                    f"{DEEPSEEK_API}/auth/get-session",
                    headers=COMMON_HEADERS
                )
                user_id = ""
                if sess_resp.status_code == 200:
                    user_id = sess_resp.json().get("user", {}).get("id", "")

                # 3. 模拟获取 configs
                await session.post(
                    f"{DEEPSEEK_API}/config/get-configs",
                    headers=COMMON_HEADERS
                )

                # 4. 模拟获取 user info
                await session.post(
                    f"{DEEPSEEK_API}/user/get-user-info",
                    headers=COMMON_HEADERS
                )

                # 拼接完整 Cookie 字符串
                cookies_dict = session.cookies.get_dict()
                cookie_str = "; ".join([f"{k}={v}" for k, v in cookies_dict.items()])

            log.info(f"🎉 注册成功: {email}")
            return {
                "email": email,
                "password": password,
                "name": name,
                "cookie_str": cookie_str,
                "user_id": user_id,
                "healthy": True,
                "disabled": False,
                "usage_count": 0,
            }
        except Exception as e:
            log.error(f"DeepSeek 注册过程异常: {e}")
            return None


# ── 对话流式 ────────────────────────────────────────────
async def stream_deepseek_response(
    text: str,
    acc: AccountState,
    model: str,
    *,
    reasoning: bool = False,
    web_search: bool = False,
) -> AsyncIterator[str]:
    """向 DeepSeek 发起对话请求"""
    async with AsyncSession(impersonate=IMPERSONATE, timeout=120) as session:
        session.cookies.update(acc.cookies_dict())

        # 1. 创建新会话
        chat_payload = {
            "message": {
                "text": text,
                "files": []
            },
            "body": {
                "model": model,
                "webSearch": web_search,
                "reasoning": reasoning,
            }
        }

        chat_resp = await session.post(
            f"{DEEPSEEK_API}/chat/new",
            headers={**COMMON_HEADERS, "content-type": "text/plain;charset=UTF-8"},
            json=chat_payload
        )
        _raise_for_http_status(chat_resp, "create chat")

        try:
            chat_data = chat_resp.json()
        except Exception as exc:
            excerpt = _response_excerpt(chat_resp)
            raise UpstreamTransientError(f"create chat returned invalid JSON: {excerpt}") from exc
        if chat_data.get("code") != 0:
            message = str(chat_data.get("message") or "failed to create chat")
            error = _stream_error_from_event({"message": message})
            raise error

        chat_id = chat_data.get("data", {}).get("id")
        if not chat_id:
            raise UpstreamTransientError("create chat response did not contain chat_id")

        # 2. 发送消息并接收 SSE 流
        msg_id = _random_str(16)
        msg_payload = {
            "chatId": chat_id,
            "message": {
                "parts": [{"type": "text", "text": text}],
                "id": msg_id,
                "role": "user"
            },
            "model": model,
            "webSearch": web_search,
            "reasoning": reasoning,
        }

        msg_resp = await session.post(
            f"{DEEPSEEK_API}/chat",
            headers={**COMMON_HEADERS, "content-type": "application/json"},
            json=msg_payload,
            stream=True
        )
        _raise_for_http_status(msg_resp, "chat stream")

        yielded_text = False
        event_types: list[str] = []
        raw_samples: list[str] = []
        reasoning_size = 0
        finish_reason = ""

        async for raw_line in msg_resp.aiter_lines():
            line = raw_line.decode("utf-8", errors="ignore") if isinstance(raw_line, bytes) else raw_line
            line = line.lstrip("\ufeff")
            if not line.startswith("data:"):
                if line.strip() and len(raw_samples) < 3:
                    raw_samples.append(line.strip()[:300])
                continue

            payload = line[5:].strip()
            if not payload:
                continue

            if payload == "[DONE]":
                break

            try:
                data = json.loads(payload)
            except json.JSONDecodeError:
                if len(raw_samples) < 3:
                    raw_samples.append(payload[:300])
                continue

            event_type = str(data.get("type") or "unknown")
            if len(event_types) < 30:
                event_types.append(event_type)

            if event_type == "text-delta":
                delta = data.get("delta", "")
                if delta:
                    yielded_text = True
                    yield delta
            elif event_type == "reasoning-delta":
                reasoning_size += len(data.get("delta", ""))
            elif event_type == "error":
                raise _stream_error_from_event(data)
            elif event_type == "finish":
                finish_reason = str(data.get("finishReason") or data.get("finish_reason") or "")
                if finish_reason.lower() in {"content-filter", "content_filter"}:
                    raise PromptRejectedError(f"upstream finish reason: {finish_reason}")
                if finish_reason.lower() == "error":
                    raise UpstreamTransientError("upstream stream finished with an error")
                if yielded_text:
                    break

        if not yielded_text:
            details = [
                f"finish_reason={finish_reason or 'missing'}",
                f"events={','.join(event_types) or 'none'}",
            ]
            if reasoning_size:
                details.append(f"reasoning_only_chars={reasoning_size}")
            if raw_samples:
                details.append(f"raw={raw_samples!r}")
            raise EmptyResponseError("empty upstream stream (" + "; ".join(details) + ")")
