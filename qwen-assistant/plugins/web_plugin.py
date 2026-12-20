"""Web fetch & search plugin with SSRF private-IP protection."""

from __future__ import annotations

import ipaddress
import socket
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

from core.registry import PluginContext, PluginMeta, ToolRegistry

USER_AGENT = "QwenAssistant/0.1 (+https://local.qwen-assistant)"
MAX_PAGE_CHARS = 6000


def is_safe_public_url(url: str, resolver=socket.getaddrinfo) -> tuple[bool, str]:
    """Allow only public http(s) URLs; reject loopback, private, link-local, or reserved IPs."""
    parsed = urlparse((url or "").strip())
    if parsed.scheme not in ("http", "https"):
        return False, "僅允許 http:// 或 https:// 網址。"
    host = (parsed.hostname or "").strip().lower()
    if not host or host in ("localhost", "localhost.localdomain"):
        return False, "安全限制：不可抓取本機或內網網址（localhost）。"

    try:
        ip = ipaddress.ip_address(host)
        if not ip.is_global:
            return False, f"安全限制：拒絕存取非公開 IP（{ip}）。"
        return True, ""
    except ValueError:
        pass

    try:
        infos = resolver(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
    except OSError as exc:
        return False, f"無法解析網域 `{host}`：{exc}"

    for info in infos:
        addr = info[4][0]
        try:
            ip = ipaddress.ip_address(addr)
        except ValueError:
            continue
        if not ip.is_global:
            return False, f"安全限制：`{host}` 解析至非公開 IP（{ip}），已拒絕。"
    return True, ""


def _html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "iframe"]):
        tag.decompose()
    lines = [line.strip() for line in soup.get_text("\n").splitlines()]
    cleaned = "\n".join(line for line in lines if line)
    return cleaned[:MAX_PAGE_CHARS] + ("\n…（網頁過長已截斷）" if len(cleaned) > MAX_PAGE_CHARS else "")


def register(registry: ToolRegistry, context: PluginContext) -> None:
    registry.register_plugin(
        PluginMeta(
            id="web",
            label="🌐 網頁讀取與搜尋",
            description="抓取公開網頁文字摘要或進行網路搜尋（內建 SSRF 內網防護）",
            default_enabled=True,
        )
    )

    def fetch_webpage(url: str) -> str:
        ok, reason = is_safe_public_url(url)
        if not ok:
            return reason
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=12, allow_redirects=True)
        # Re-check final redirected URL for SSRF safety
        ok_final, reason_final = is_safe_public_url(resp.url)
        if not ok_final:
            return reason_final
        if resp.status_code != 200:
            return f"無法讀取網頁（HTTP {resp.status_code}）。"
        ctype = (resp.headers.get("content-type") or "").lower()
        if "text/html" in ctype or "<html" in resp.text[:400].lower():
            return _html_to_text(resp.text)
        text = resp.text.strip()
        return text[:MAX_PAGE_CHARS] + ("\n…（內容過長已截斷）" if len(text) > MAX_PAGE_CHARS else "")

    def web_search(query: str, limit: int = 5) -> str:
        q = (query or "").strip()
        if not q:
            return "錯誤：請提供搜尋關鍵字。"
        cap = max(1, min(int(limit), 8))
        resp = requests.post(
            "https://html.duckduckgo.com/html/",
            data={"q": q},
            headers={"User-Agent": USER_AGENT},
            timeout=12,
        )
        if resp.status_code != 200:
            return f"搜尋服務暫時無法使用（HTTP {resp.status_code}）。"
        soup = BeautifulSoup(resp.text, "html.parser")
        results = []
        for item in soup.select(".result")[:cap]:
            title_el = item.select_one(".result__a")
            snip_el = item.select_one(".result__snippet")
            if not title_el:
                continue
            title = title_el.get_text(" ", strip=True)
            href = title_el.get("href", "")
            snippet = snip_el.get_text(" ", strip=True) if snip_el else ""
            results.append(f"- **{title}**\n  {snippet}\n  {href}")
        return "\n".join(results) if results else f"找不到與「{q}」相關的搜尋結果。"

    registry.register_tool(
        name="fetch_webpage",
        plugin_id="web",
        description="抓取指定公開網頁並整理成純文字內容（不存取內網與 localhost）",
        parameters={"url": "公開的 http:// 或 https:// 網址"},
        handler=fetch_webpage,
    )
    registry.register_tool(
        name="web_search",
        plugin_id="web",
        description="搜尋網路資訊並回傳前幾筆標題、摘要與連結",
        parameters={"query": "搜尋關鍵字", "limit": "選填筆數（1-8，預設 5）"},
        handler=web_search,
    )
