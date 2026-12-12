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
            "TENSEY_CHAT_MAX_TOKENS": "160",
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
                return io.BytesIO(json.dumps({"tokens": [1] * (352 if len(messages) > 4 else 351)}).encode())
            self.assertTrue(req.full_url.endswith("/v1/chat/completions"))
            self.assertEqual(payload["max_tokens"], 160)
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
        _, output = self.run_cli("conversation", "list")
        self.assertEqual(json.loads(output)["conversations"][0]["first_prompt"], "Old question")
        store.new()
        rc, output = self.run_cli("conversation", "use", conversation_id, "--limit", "1")
        self.assertEqual(rc, 0)
        selected = json.loads(output)
        self.assertEqual(selected["revision"], 3)
        self.assertEqual([turn["number"] for turn in selected["turns"]], [3])
        self.assertEqual(store.list()["current_id"], conversation_id)

    def test_saved_chat_keeps_all_short_history_in_non_streaming_mode(self) -> None:
        store = ConversationStore()
        conversation_id = store.new()
        store.append(store.snapshot(conversation_id, 1000), "Use /tmp/test.log", "Understood.", {})
        reply = {"choices": [{"message": {"content": "/tmp/test.log"}, "finish_reason": "stop"}]}
        with (
            patch("tensey.cli.check_hardware"),
            patch("tensey.llm_client.LlamaServerClient.ensure_running"),
            patch("tensey.llm_client.LlamaServerClient._read_state", return_value=None),
            patch("tensey.llm_client.LlamaServerClient.chat_input_tokens", return_value=80) as count_tokens,
            patch("tensey.llm_client.urllib.request.urlopen", return_value=io.BytesIO(json.dumps(reply).encode())) as request,
        ):
            rc, output = self.run_cli("ask", "--chat", "--conversation", conversation_id, "What path?")
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(output)["answer"], "/tmp/test.log")
        request.assert_called_once()
        payload = json.loads(request.call_args.args[0].data)
        self.assertNotIn("stream", payload)
        self.assertEqual(payload["max_tokens"], 160)
        self.assertEqual(payload["messages"][1:], [
            {"role": "user", "content": "Use /tmp/test.log"},
            {"role": "assistant", "content": "Understood."},
            {"role": "user", "content": "What path?"},
        ])
        count_tokens.assert_called_once_with(payload["messages"])

    def test_standalone_chat_rejects_oversized_prompt_without_editing_it(self) -> None:
        prompt = "Analyze this log:\n" + "some/path with spaces: failing\n" * 120
        with (
            patch("tensey.cli.check_hardware"),
            patch("tensey.llm_client.LlamaServerClient.ensure_running"),
            patch("tensey.llm_client.LlamaServerClient.chat_input_tokens", return_value=352) as count_tokens,
            patch("tensey.llm_client.urllib.request.urlopen") as request,
        ):
            rc, output = self.run_cli("ask", "--chat", "--stream", "jsonl", prompt)
        self.assertEqual(rc, 1)
        self.assertEqual(json.loads(output.splitlines()[-1])["error"]["code"], "INVALID_ARGS")
        self.assertEqual(count_tokens.call_args.args[0][-1], {"role": "user", "content": prompt})
        request.assert_not_called()

    def test_interrupted_stream_and_oversized_input_do_not_append_turns(self) -> None:
        store = ConversationStore()
        conversation_id = store.new()
        with (
            patch("tensey.cli.check_hardware"),
            patch("tensey.llm_client.LlamaServerClient.ensure_running"),
            patch("tensey.llm_client.LlamaServerClient._read_state", return_value=None),
            patch("tensey.llm_client.LlamaServerClient.chat_input_tokens", side_effect=[351, 352]),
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

    def test_first_reply_saves_title_before_answer_deltas_using_one_completion(self) -> None:
        store = ConversationStore()
        conversation_id = store.new()

        def complete(messages, *, on_delta, grammar=None):
            first = "TITLE:" in messages[0]["content"]
            self.assertEqual(grammar is not None, first)
            parts = ["TI", "TLE: Niri trên Arch\r", "\nDùng Niri."] if first else ["Tiếp tục."]
            for part in parts:
                on_delta(part)
            self.assertEqual(store.list()["conversations"][0]["title"], "Niri trên Arch" if first else "Cấu hình Niri")
            return "".join(parts)

        with (
            patch("tensey.cli.check_hardware"),
            patch("tensey.llm_client.LlamaServerClient.ensure_running"),
            patch("tensey.llm_client.LlamaServerClient.chat_input_tokens", return_value=100),
            patch("tensey.llm_client.LlamaServerClient.chat_text", side_effect=complete) as completion,
        ):
            ask = ("ask", "--chat", "--conversation", conversation_id, "--stream", "jsonl")
            rc, output = self.run_cli(*ask, "Tôi dùng Niri trên Arch.")
            self.assertEqual(rc, 0)
            events = [json.loads(line) for line in output.splitlines()]
            self.assertEqual([event["event"] for event in events][-3:], ["conversation_title", "answer_delta", "result"])
            self.assertEqual(events[-2]["text"], "Dùng Niri.")
            self.assertEqual(events[-1]["answer"], "Dùng Niri.")
            completion.assert_called_once()

            rc, output = self.run_cli("conversation", "rename", conversation_id, " Cấu hình Niri ")
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(output)["title"], "Cấu hình Niri")
            rc, output = self.run_cli(*ask, "Tiếp tục thế nào?")
            self.assertEqual(rc, 0)
            self.assertFalse(any(json.loads(line)["event"] == "conversation_title" for line in output.splitlines()))
            self.assertEqual(completion.call_count, 2)

        self.assertEqual(self.run_cli("conversation", "delete", conversation_id)[0], 0)
        self.assertEqual(store.list(), {"current_id": None, "conversations": []})
