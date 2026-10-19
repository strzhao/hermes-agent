"""Post-stream media delivery must check the SendResult, not just catch raises (#141585).

``GatewayRunner._deliver_media_from_response`` wraps its four adapter sends in
``try/except Exception`` only. The weixin adapter's failure semantics are
``return SendResult(success=False)`` WITHOUT raising, so the except branch never
fires: the ``MEDIA:`` tag is already stripped from the streamed reply, the
attachment is silently dropped, and the user gets no failure notice at all.

Contract under test: when a post-stream send RETURNS a failure
(``SendResult(success=False)``), the user-visible failure signal
(``adapter._notify_media_delivery_failure``) must be awaited with the chat id,
the media path and the thread metadata — for every sender in the dispatch
class (``send_multiple_images`` / ``send_voice`` / ``send_video`` /
``send_document``). The reverse direction is pinned too: successful sends must
never trigger the failure notifier (fail-open means best-effort notice on
failure, never a notice on success). The best-effort bound is pinned too: a
notifier that itself fails must never abort the remaining attachments. The
raise path is already covered by the existing ``except`` branches and is not
re-tested here.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock
from urllib.parse import unquote

import pytest

from gateway.config import Platform
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource


def _event():
    source = SessionSource(
        platform=Platform.SLACK,
        chat_id="C123CHAN",
        chat_type="group",
        thread_id=None,
    )
    return MessageEvent(
        text="hi",
        message_type=MessageType.TEXT,
        source=source,
        message_id="171.000001",
    )


def _fake_runner(thread_meta):
    return SimpleNamespace(
        _thread_metadata_for_source=lambda source, anchor=None: thread_meta,
        _reply_anchor_for_event=lambda event: None,
    )


def _adapter():
    return SimpleNamespace(
        name="test",
        extract_media=BasePlatformAdapter.extract_media,
        extract_images=BasePlatformAdapter.extract_images,
        extract_local_files=BasePlatformAdapter.extract_local_files,
        send_voice=AsyncMock(return_value=SendResult(success=True, message_id="voice")),
        send_document=AsyncMock(return_value=SendResult(success=True, message_id="doc")),
        send_image_file=AsyncMock(return_value=SendResult(success=True, message_id="image")),
        send_video=AsyncMock(return_value=SendResult(success=True, message_id="video")),
        send_multiple_images=AsyncMock(return_value=SendResult(success=True, message_id="imgs")),
        _notify_media_delivery_failure=AsyncMock(),
    )


def _allowed_media_path(tmp_path, monkeypatch, name):
    root = tmp_path / "media-cache"
    media_file = root / name
    media_file.parent.mkdir(parents=True, exist_ok=True)
    media_file.write_bytes(b"media")
    monkeypatch.setattr(
        "gateway.platforms.base.MEDIA_DELIVERY_SAFE_ROOTS",
        (root,),
    )
    return media_file.resolve()


def _failed_send():
    """weixin-style failure: the send RETURNS a failed result instead of raising."""
    return AsyncMock(return_value=SendResult(success=False, error="Not connected"))


_THREAD_META = {"thread_id": "t-42"}


@pytest.mark.asyncio
async def test_send_multiple_images_failure_notifies_user_post_stream(tmp_path, monkeypatch):
    """A returned (not raised) image-batch failure must still reach the failure notifier."""
    media_file = _allowed_media_path(tmp_path, monkeypatch, "chart.png")
    adapter = _adapter()
    adapter.send_multiple_images = _failed_send()

    await GatewayRunner._deliver_media_from_response(
        _fake_runner(_THREAD_META),
        f"Here is the chart.\nMEDIA:{media_file}",
        _event(),
        adapter,
    )

    # The route really ran and really sent OUR file before "failing".
    adapter.send_multiple_images.assert_awaited_once()
    images_kwargs = adapter.send_multiple_images.await_args.kwargs
    assert images_kwargs["chat_id"] == "C123CHAN"
    assert str(media_file) in unquote(images_kwargs["images"][0][0])
    # The user-visible failure signal fires despite no exception being raised.
    adapter._notify_media_delivery_failure.assert_awaited_once()
    args, kwargs = adapter._notify_media_delivery_failure.await_args
    assert args[0] == "C123CHAN"
    assert args[1] == str(media_file)
    assert kwargs["metadata"] == _THREAD_META


@pytest.mark.asyncio
async def test_send_voice_failure_notifies_user_post_stream(tmp_path, monkeypatch):
    """A returned audio-send failure must notify, carrying the extracted is_voice flag."""
    media_file = _allowed_media_path(tmp_path, monkeypatch, "clip.mp3")
    adapter = _adapter()
    adapter.send_voice = _failed_send()

    await GatewayRunner._deliver_media_from_response(
        _fake_runner(_THREAD_META),
        f"[[audio_as_voice]]\nMEDIA:{media_file}",
        _event(),
        adapter,
    )

    adapter.send_voice.assert_awaited_once()
    voice_kwargs = adapter.send_voice.await_args.kwargs
    assert voice_kwargs["chat_id"] == "C123CHAN"
    assert voice_kwargs["audio_path"] == str(media_file)
    assert voice_kwargs["is_voice"] is True
    # The notifier forwards the SAME is_voice semantics the dispatch used — a
    # hardcoded False here would report a voice drop as a plain file drop.
    adapter._notify_media_delivery_failure.assert_awaited_once()
    args, kwargs = adapter._notify_media_delivery_failure.await_args
    assert args[0] == "C123CHAN"
    assert args[1] == str(media_file)
    assert kwargs["is_voice"] is True
    assert kwargs["metadata"] == _THREAD_META


@pytest.mark.asyncio
async def test_send_video_failure_notifies_user_post_stream(tmp_path, monkeypatch):
    """A returned video-send failure must still reach the failure notifier."""
    media_file = _allowed_media_path(tmp_path, monkeypatch, "demo.mp4")
    adapter = _adapter()
    adapter.send_video = _failed_send()

    await GatewayRunner._deliver_media_from_response(
        _fake_runner(_THREAD_META),
        f"The recording.\nMEDIA:{media_file}",
        _event(),
        adapter,
    )

    adapter.send_video.assert_awaited_once()
    video_kwargs = adapter.send_video.await_args.kwargs
    assert video_kwargs["chat_id"] == "C123CHAN"
    assert video_kwargs["video_path"] == str(media_file)
    adapter._notify_media_delivery_failure.assert_awaited_once()
    args, kwargs = adapter._notify_media_delivery_failure.await_args
    assert args[0] == "C123CHAN"
    assert args[1] == str(media_file)
    assert kwargs.get("is_voice", False) is False
    assert kwargs["metadata"] == _THREAD_META


@pytest.mark.asyncio
async def test_send_document_failure_notifies_user_post_stream(tmp_path, monkeypatch):
    """A returned document-send failure must still reach the failure notifier."""
    media_file = _allowed_media_path(tmp_path, monkeypatch, "spec.pdf")
    adapter = _adapter()
    adapter.send_document = _failed_send()

    await GatewayRunner._deliver_media_from_response(
        _fake_runner(_THREAD_META),
        f"The spec is attached.\nMEDIA:{media_file}",
        _event(),
        adapter,
    )

    adapter.send_document.assert_awaited_once()
    doc_kwargs = adapter.send_document.await_args.kwargs
    assert doc_kwargs["chat_id"] == "C123CHAN"
    assert doc_kwargs["file_path"] == str(media_file)
    adapter._notify_media_delivery_failure.assert_awaited_once()
    args, kwargs = adapter._notify_media_delivery_failure.await_args
    assert args[0] == "C123CHAN"
    assert args[1] == str(media_file)
    assert kwargs.get("is_voice", False) is False
    assert kwargs["metadata"] == _THREAD_META


@pytest.mark.asyncio
async def test_successful_deliveries_never_notify_failure_post_stream(tmp_path, monkeypatch):
    """Control: all four senders succeed -> no failure notice may fire (fail-open
    is a failure-side escape hatch, not an unconditional notice)."""
    image = _allowed_media_path(tmp_path, monkeypatch, "chart.png")
    audio = _allowed_media_path(tmp_path, monkeypatch, "clip.mp3")
    video = _allowed_media_path(tmp_path, monkeypatch, "demo.mp4")
    document = _allowed_media_path(tmp_path, monkeypatch, "spec.pdf")
    adapter = _adapter()

    await GatewayRunner._deliver_media_from_response(
        _fake_runner(_THREAD_META),
        f"Here comes everything.\nMEDIA:{image}\nMEDIA:{audio}\nMEDIA:{video}\nMEDIA:{document}",
        _event(),
        adapter,
    )

    # Every sender in the class ran exactly once — the control is not a silent no-op.
    adapter.send_multiple_images.assert_awaited_once()
    adapter.send_voice.assert_awaited_once()
    adapter.send_video.assert_awaited_once()
    adapter.send_document.assert_awaited_once()
    adapter._notify_media_delivery_failure.assert_not_awaited()


@pytest.mark.asyncio
async def test_notifier_failure_does_not_abort_remaining_media_post_stream(tmp_path, monkeypatch):
    """Fail-open bound: the notifier itself dying must not abort the remaining
    attachments — best-effort notice means the notice path never becomes a new
    way for post-stream delivery to drop later media."""
    first = _allowed_media_path(tmp_path, monkeypatch, "spec.pdf")
    second = _allowed_media_path(tmp_path, monkeypatch, "manual.pdf")
    adapter = _adapter()
    adapter.send_document = _failed_send()
    adapter._notify_media_delivery_failure = AsyncMock(side_effect=RuntimeError("notice transport dead"))

    await GatewayRunner._deliver_media_from_response(
        _fake_runner(_THREAD_META),
        f"Both attached.\nMEDIA:{first}\nMEDIA:{second}",
        _event(),
        adapter,
    )

    # Both documents were still attempted even though every notice attempt raised.
    assert adapter.send_document.await_count == 2
    assert adapter._notify_media_delivery_failure.await_count == 2
