from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from tensey.cli import main
from tensey.conversations import ConversationConflict, ConversationStore


class TestConversations(unittest.TestCase):
    def setUp(self) -> None:
        state_dir = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {
            "XDG_STATE_HOME": state_dir,
            "TENSEY_CTX_SIZE": "512",
            "TENSEY_MAX_TOKENS": "100",
            "TENSEY_PERSONA": "off",
        }))

    def run_cli(self, *argv: str) -> tuple[int, str]:
        with redirect_stdout(io.StringIO()) as output:
            rc = main(argv)
        return rc, output.getvalue()

    def test_saved_chat_loads_complete_recent_turns_and_keeps_full_transcript(self) -> None:
        rc, output = self.run_cli("conversation", "new")
        self.assertEqual(rc, 0)
        conversation_id = json.loads(output)["conversation_id"]
        store = ConversationStore()
        self.assertEqual(store.path.stat().st_mode & 0o077, 0)
        store.append(store.snapshot("current", 10000), "Old question", "Old answer", {})
        store.append(store.snapshot("current", 10000), "Tôi dùng Niri", "Đã hiểu.", {})

        sent = []

        def request(req, **kwargs):
            payload = json.loads(req.data)
            if req.full_url.endswith("/apply-template"):
                return io.BytesIO(json.dumps({"prompt": json.dumps(payload["messages"])}).encode())
            if req.full_url.endswith("/tokenize"):
                self.assertTrue(payload["add_special"])
                self.assertTrue(payload["parse_special"])
                messages = json.loads(payload["content"])
                return io.BytesIO(json.dumps({"tokens": [1] * (501 if len(messages) > 4 else 200)}).encode())
            self.assertTrue(req.full_url.endswith("/v1/chat/completions"))
            sent.extend(payload["messages"])
            return io.BytesIO(b'data: {"choices":[{"delta":{"content":"Niri"}}]}\n\ndata: [DONE]\n\n')

        with (
            patch("tensey.cli.check_hardware"),
            patch("tensey.llm_client.LlamaServerClient.ensure_running"),
            patch("tensey.llm_client.LlamaServerClient._read_state", return_value=None),
            patch("tensey.llm_client.urllib.request.urlopen", side_effect=request),
        ):
            rc, output = self.run_cli("ask", "--chat", "--conversation", "current", "--stream", "jsonl", "Máy tôi dùng gì?")
        self.assertEqual(rc, 0)
        self.assertEqual(sent[1:], [
            {"role": "user", "content": "Tôi dùng Niri"},
            {"role": "assistant", "content": "Đã hiểu."},
            {"role": "user", "content": "Máy tôi dùng gì?"},
        ])
        result = json.loads(output.splitlines()[-1])
        self.assertEqual(result["conversation_id"], conversation_id)
        self.assertEqual(result["conversation_revision"], 3)
        _, output = self.run_cli("conversation", "show", conversation_id)
        turns = json.loads(output)["turns"]
        self.assertEqual([turn["answer"] for turn in turns], ["Old answer", "Đã hiểu.", "Niri"])

    def test_interrupted_stream_and_oversized_input_do_not_append_turns(self) -> None:
        store = ConversationStore()
        conversation_id = store.new()
        with (
            patch("tensey.cli.check_hardware"),
            patch("tensey.llm_client.LlamaServerClient.ensure_running"),
            patch("tensey.llm_client.LlamaServerClient._read_state", return_value=None),
            patch("tensey.llm_client.LlamaServerClient.chat_input_tokens", side_effect=[50, 500]),
            patch("tensey.llm_client.urllib.request.urlopen", return_value=io.BytesIO(
                b'data: {"choices":[{"delta":{"content":"Partial"}}]}\n\n',
            )) as request,
        ):
            args = ("ask", "--chat", "--conversation", conversation_id, "--stream", "jsonl", "Question")
            rc, output = self.run_cli(*args)
            self.assertEqual(rc, 1)
            events = [json.loads(line)["event"] for line in output.splitlines()]
            self.assertEqual(events[-2:], ["answer_delta", "error"])
            rc, output = self.run_cli(*args)
            self.assertEqual(rc, 1)
            self.assertEqual(json.loads(output.splitlines()[-1])["error"]["code"], "INVALID_ARGS")
            request.assert_called_once()
        self.assertEqual(store.show("current", None)["turns"], [])

    def test_concurrent_snapshots_conflict_and_new_chat_is_isolated(self) -> None:
        store = ConversationStore()
        first = store.snapshot("current", 100)
        racing = ConversationStore().snapshot(first.conversation_id, 100)
        store.append(first, "Question", "Answer", {})
        with self.assertRaises(ConversationConflict):
            store.append(racing, "Another question", "Stale answer", {})
        old_current = store.snapshot("current", 100)
        new_id = store.new()
        with self.assertRaises(ConversationConflict):
            store.append(old_current, "Question", "Wrong conversation", {})
        self.assertEqual(store.show("current", None)["conversation_id"], new_id)
        self.assertEqual(store.show("current", None)["turns"], [])
        self.assertEqual(len(store.show(first.conversation_id, None)["turns"]), 1)
        store.use(first.conversation_id)
        store.delete(first.conversation_id)
        self.assertIsNone(store.list()["current_id"])
        self.assertEqual(len(store.list()["conversations"]), 1)
