"""推播：Email（SMTP）與 LINE（Messaging API push；LINE Notify 已終止服務）。只用標準函式庫。"""
from __future__ import annotations

import html
import json
import os
import smtplib
import urllib.error
import urllib.request
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText


def _get_env(key: str, default: str = "") -> str:
    return os.getenv(key, default).strip()


def _md_to_html(md: str) -> str:
    try:
        import markdown

        body = markdown.markdown(md, extensions=["extra", "sane_lists"])
    except ImportError:
        body = "<pre>" + html.escape(md, quote=True) + "</pre>"
    return (
        "<html><body style='font-family:sans-serif;line-height:1.6;max-width:760px'>"
        f"{body}</body></html>"
    )


def email_configured() -> bool:
    return all(_get_env(k) for k in ("SMTP_HOST", "SMTP_USER", "SMTP_PASS", "MAIL_TO"))


def send_email(subject: str, md: str) -> None:
    host = _get_env("SMTP_HOST")
    user = _get_env("SMTP_USER")
    pw = os.environ["SMTP_PASS"]
    port_raw = _get_env("SMTP_PORT", "465")
    port = int(port_raw) if port_raw else 465

    to = [x.strip() for x in _get_env("MAIL_TO").split(",") if x.strip()]
    if not to:
        raise ValueError("MAIL_TO 未設定有效收件者")

    sender = _get_env("MAIL_FROM") or user
    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = ", ".join(to)
    msg.attach(MIMEText(md, "plain", "utf-8"))
    msg.attach(MIMEText(_md_to_html(md), "html", "utf-8"))

    if port == 465:
        with smtplib.SMTP_SSL(host, port, timeout=30) as s:
            s.login(user, pw)
            s.sendmail(sender, to, msg.as_string())
    else:
        with smtplib.SMTP(host, port, timeout=30) as s:
            s.starttls()
            s.login(user, pw)
            s.sendmail(sender, to, msg.as_string())


def line_configured() -> bool:
    return all(_get_env(k) for k in ("LINE_CHANNEL_TOKEN", "LINE_TO"))


def chunk_text(text: str, size: int = 4500) -> list[str]:
    """依換行切段，每段不超過 LINE 單則 5000 字上限。"""
    if size <= 0:
        raise ValueError("size 必須大於 0")

    chunks: list[str] = []
    cur = ""
    for line in text.splitlines(keepends=True):
        while len(line) > size:  # 單行過長時硬切
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(line[:size])
            line = line[size:]
        if len(cur) + len(line) > size:
            chunks.append(cur)
            cur = ""
        cur += line

    if cur.strip():
        chunks.append(cur)
    return [c for c in chunks if c.strip()]


def send_line(text: str) -> None:
    token = _get_env("LINE_CHANNEL_TOKEN")
    to = _get_env("LINE_TO")
    chunks = chunk_text(text)
    if not chunks:
        return

    url = "https://api.line.me/v2/bot/message/push"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}",
    }

    for i in range(0, len(chunks), 5):  # push API 每次最多 5 則
        batch = chunks[i : i + 5]
        payload = {
            "to": to,
            "messages": [{"type": "text", "text": c[:5000]} for c in batch],
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                resp.read()
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"LINE API HTTP {e.code}: {err_body}") from e


def push(subject: str, md: str, line_text: str | None = None) -> list[str]:
    """送出所有已設定的管道，回傳訊息列表（成功/失敗/略過）。"""
    log: list[str] = []
    for name, ok, fn in (
        ("email", email_configured(), lambda: send_email(subject, md)),
        ("line", line_configured(), lambda: send_line(line_text if line_text is not None else md)),
    ):
        if not ok:
            log.append(f"{name}: 未設定，略過")
            continue
        try:
            fn()
            log.append(f"{name}: 已送出")
        except Exception as e:
            log.append(f"{name}: 失敗 ({type(e).__name__}: {e})")
    return log
