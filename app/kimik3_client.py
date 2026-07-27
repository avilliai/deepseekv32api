import asyncio
import json
import logging
import random
import string
from typing import AsyncIterator, Optional
from curl_cffi.requests import AsyncSession

from app.config import DEEPSEEK_WEB, DEEPSEEK_API, COMMON_HEADERS
from app.models import AccountState

log = logging.getLogger("deepseek_proxy.client")
IMPERSONATE = "chrome110"


class EmptyResponseError(RuntimeError): pass


class ServerError(RuntimeError): pass


def _random_str(length: int = None,only_number=False) -> str:

    if length is None:
        length = random.randint(8, 11)
    if only_number:
        return "".join(random.choices(string.digits, k=length))
    else:
        return "".join(random.choices(string.ascii_lowercase + string.digits, k=length))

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
async def stream_deepseek_response(text: str, acc: AccountState, model: str) -> AsyncIterator[str]:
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
                "webSearch": False,
                "reasoning": True
            }
        }

        chat_resp = await session.post(
            f"{DEEPSEEK_API}/chat/new",
            headers={**COMMON_HEADERS, "content-type": "text/plain;charset=UTF-8"},
            json=chat_payload
        )

        if chat_resp.status_code in (401, 403):
            raise PermissionError(f"cookie_expired:{acc.email}")

        chat_data = chat_resp.json()
        if chat_data.get("code") != 0:
            raise ServerError(f"Failed to create chat: {chat_data.get('message')}")

        chat_id = chat_data.get("data", {}).get("id")
        if not chat_id:
            raise ServerError("Failed to get chat_id")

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
            "webSearch": False,
            "reasoning": True
        }

        msg_resp = await session.post(
            f"{DEEPSEEK_API}/chat",
            headers={**COMMON_HEADERS, "content-type": "application/json"},
            json=msg_payload,
            stream=True
        )

        if msg_resp.status_code in (401, 403):
            raise PermissionError(f"cookie_expired:{acc.email}")

        yielded_any = False

        async for raw_line in msg_resp.aiter_lines():
            line = raw_line.decode("utf-8", errors="ignore") if isinstance(raw_line, bytes) else raw_line
            if not line.startswith("data: "):
                continue

            payload = line[6:].strip()
            if not payload:
                continue

            if payload == "[DONE]":
                break

            try:
                data = json.loads(payload)
                if data.get("type") == "text-delta":
                    yielded_any = True
                    yield data.get("delta", "")
                elif data.get("type") == "finish":
                    break
            except json.JSONDecodeError:
                pass

        if not yielded_any:
            raise EmptyResponseError(f"empty_response:{acc.email}")