"""纯文本 VLM 后端的消息裁剪（`REKEP_VLM_TEXT_ONLY=1`）。

DeepSeek 等模型没有视觉输入：请求里带 ``image_url`` 会 400。这里只验证
"裁剪后只剩文本、文本内容不被破坏"——真正的可规划性靠 prompt 里的关键点表。
"""

from __future__ import annotations

from rekep_policy.planner import strip_image_parts

IMAGE_PART = {
    "type": "image_url",
    "image_url": {"url": "data:image/png;base64,AAAA"},
}


def _messages() -> list[dict]:
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "here is the scene"},
                IMAGE_PART,
                {"type": "text", "text": "write constraints"},
            ],
        }
    ]


def test_strip_removes_image_keeps_text():
    messages = _messages()
    out = strip_image_parts(messages)
    content = out[0]["content"]
    assert [p["type"] for p in content] == ["text", "text"]
    assert content[0]["text"] == "here is the scene"
    assert content[1]["text"] == "write constraints"


def test_strip_is_idempotent():
    messages = _messages()
    strip_image_parts(messages)
    strip_image_parts(messages)
    assert len(messages[0]["content"]) == 2


def test_strip_handles_string_content():
    messages = [{"role": "user", "content": "plain text"}]
    out = strip_image_parts(messages)
    assert out[0]["content"] == "plain text"


def test_strip_handles_no_content_key():
    messages = [{"role": "assistant"}]
    out = strip_image_parts(messages)
    assert "content" not in out[0]
