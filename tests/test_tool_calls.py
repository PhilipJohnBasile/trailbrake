from __future__ import annotations

import json
import unittest

from mlx_engine.tool_calls import StreamToolCallBuffer, parse_tool_calls


class ParseToolCallsTests(unittest.TestCase):
    def test_plain_text_is_returned_unchanged_with_no_tool_calls(self):
        text = "just a normal answer, nothing special"
        content, tool_calls = parse_tool_calls(text)
        self.assertEqual(content, text)
        self.assertIsNone(tool_calls)

    def test_single_tool_call_with_no_surrounding_text(self):
        text = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "NYC"}}\n</tool_call>'
        content, tool_calls = parse_tool_calls(text)
        self.assertIsNone(content)
        self.assertEqual(len(tool_calls), 1)
        call = tool_calls[0]
        self.assertRegex(call["id"], r"^call_[0-9a-f]+$")
        self.assertEqual(call["type"], "function")
        self.assertEqual(call["function"]["name"], "get_weather")
        self.assertIsInstance(call["function"]["arguments"], str)
        self.assertEqual(json.loads(call["function"]["arguments"]), {"city": "NYC"})

    def test_text_and_tool_call_mixed(self):
        text = (
            "Let me check that.\n"
            '<tool_call>\n{"name": "get_weather", "arguments": {"city": "NYC"}}\n</tool_call>'
        )
        content, tool_calls = parse_tool_calls(text)
        self.assertEqual(content, "Let me check that.")
        self.assertEqual(len(tool_calls), 1)
        self.assertEqual(tool_calls[0]["function"]["name"], "get_weather")

    def test_multiple_sequential_tool_calls_get_distinct_ids(self):
        text = (
            '<tool_call>\n{"name": "get_weather", "arguments": {"city": "NYC"}}\n</tool_call>\n'
            '<tool_call>\n{"name": "get_weather", "arguments": {"city": "SF"}}\n</tool_call>'
        )
        content, tool_calls = parse_tool_calls(text)
        self.assertIsNone(content)
        self.assertEqual(
            [json.loads(call["function"]["arguments"])["city"] for call in tool_calls],
            ["NYC", "SF"],
        )
        self.assertNotEqual(tool_calls[0]["id"], tool_calls[1]["id"])

    def test_malformed_json_falls_open_to_plain_text_and_logs_a_warning(self):
        text = "<tool_call>\nnot valid json at all\n</tool_call>"
        with self.assertLogs("mlx_engine.tool_calls", level="WARNING"):
            content, tool_calls = parse_tool_calls(text)
        self.assertEqual(content, text)
        self.assertIsNone(tool_calls)

    def test_tool_call_missing_name_falls_open(self):
        text = '<tool_call>\n{"arguments": {}}\n</tool_call>'
        content, tool_calls = parse_tool_calls(text)
        self.assertEqual(content, text)
        self.assertIsNone(tool_calls)

    def test_tool_call_that_is_not_a_json_object_falls_open(self):
        text = "<tool_call>\n[1, 2, 3]\n</tool_call>"
        content, tool_calls = parse_tool_calls(text)
        self.assertEqual(content, text)
        self.assertIsNone(tool_calls)

    def test_string_encoded_arguments_are_not_double_encoded(self):
        text = '<tool_call>\n{"name": "f", "arguments": "{\\"city\\": \\"NYC\\"}"}\n</tool_call>'
        _, tool_calls = parse_tool_calls(text)
        self.assertEqual(tool_calls[0]["function"]["arguments"], '{"city": "NYC"}')

    def test_missing_arguments_defaults_to_empty_json_object(self):
        text = '<tool_call>\n{"name": "f"}\n</tool_call>'
        _, tool_calls = parse_tool_calls(text)
        self.assertEqual(tool_calls[0]["function"]["arguments"], "{}")

    def test_unterminated_tool_call_falls_open(self):
        text = '<tool_call>\n{"name": "f", "argum'
        content, tool_calls = parse_tool_calls(text)
        self.assertEqual(content, text)
        self.assertIsNone(tool_calls)

    def test_literal_tag_text_with_no_closer_is_left_alone(self):
        text = "if x < 5: print('<tool_call> is just a string here, not a real tag')"
        content, tool_calls = parse_tool_calls(text)
        self.assertEqual(content, text)
        self.assertIsNone(tool_calls)


class StreamToolCallBufferTests(unittest.TestCase):
    @staticmethod
    def _drain(buf: StreamToolCallBuffer, chunks) -> list[tuple[str, object]]:
        events: list[tuple[str, object]] = []
        for chunk in chunks:
            events.extend(buf.feed(chunk))
        events.extend(buf.flush())
        return events

    def test_plain_text_streams_through_as_content_events(self):
        buf = StreamToolCallBuffer()
        events = self._drain(buf, ["hello ", "world"])
        self.assertEqual(events, [("content", "hello "), ("content", "world")])

    def test_tag_split_one_character_at_a_time(self):
        text = '<tool_call>\n{"name": "f", "arguments": {}}\n</tool_call>'
        buf = StreamToolCallBuffer()
        events = self._drain(buf, list(text))
        content_events = [event for event in events if event[0] == "content"]
        tool_call_events = [event for event in events if event[0] == "tool_call"]
        self.assertEqual(content_events, [])
        self.assertEqual(len(tool_call_events), 1)
        self.assertEqual(tool_call_events[0][1]["index"], 0)
        self.assertEqual(tool_call_events[0][1]["function"]["name"], "f")

    def test_leading_text_then_tool_call_split_across_odd_boundaries(self):
        chunks = [
            "Let",
            " me",
            " check.",
            "\n<tool",
            "_call>\n",
            '{"name"',
            ': "f", "arguments": {}}\n',
            "</tool_call>",
        ]
        buf = StreamToolCallBuffer()
        events = self._drain(buf, chunks)
        content = "".join(value for kind, value in events if kind == "content")
        calls = [value for kind, value in events if kind == "tool_call"]
        # The trailing "\n" genuinely arrives as content before the tag is
        # recognized -- streaming (unlike the non-stream path, which strips
        # the whole assembled string only after generation finishes) cannot
        # retroactively un-send an already-emitted delta.
        self.assertEqual(content, "Let me check.\n")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "f")

    def test_two_sequential_tool_calls_get_incrementing_index(self):
        text = (
            '<tool_call>\n{"name": "a", "arguments": {}}\n</tool_call>'
            '<tool_call>\n{"name": "b", "arguments": {}}\n</tool_call>'
        )
        buf = StreamToolCallBuffer()
        events = self._drain(buf, [text])
        calls = [value for kind, value in events if kind == "tool_call"]
        self.assertEqual([call["index"] for call in calls], [0, 1])
        self.assertEqual([call["function"]["name"] for call in calls], ["a", "b"])

    def test_malformed_tool_call_falls_open_to_content_and_logs(self):
        buf = StreamToolCallBuffer()
        with self.assertLogs("mlx_engine.tool_calls", level="WARNING"):
            events = self._drain(buf, ["<tool_call>\nnope\n</tool_call>"])
        self.assertEqual(events, [("content", "<tool_call>\nnope\n</tool_call>")])

    def test_unterminated_tool_call_at_stream_end_only_falls_open_on_flush(self):
        buf = StreamToolCallBuffer()
        mid_stream_events = buf.feed('<tool_call>\n{"name": "f"')
        self.assertEqual(mid_stream_events, [])
        flushed = buf.flush()
        self.assertEqual(flushed, [("content", '<tool_call>\n{"name": "f"')])

    def test_bare_angle_bracket_in_plain_text_is_not_lost_or_reordered(self):
        buf = StreamToolCallBuffer()
        events = self._drain(buf, ["if x ", "< ", "5:", " pass"])
        content = "".join(value for kind, value in events if kind == "content")
        self.assertEqual(content, "if x < 5: pass")

    def test_streamed_reconstruction_matches_non_stream_parse_across_chunkings(self):
        samples = [
            "just plain text, no tool calls at all",
            '<tool_call>\n{"name": "get_weather", "arguments": {"city": "NYC"}}\n</tool_call>',
            (
                "Let me check that.\n"
                '<tool_call>\n{"name": "get_weather", "arguments": {"city": "NYC"}}\n</tool_call>'
            ),
            (
                '<tool_call>\n{"name": "a", "arguments": {}}\n</tool_call>\n'
                '<tool_call>\n{"name": "b", "arguments": {}}\n</tool_call>'
            ),
            "<tool_call>\nnot valid json\n</tool_call>",
            "if x < 5: print('<tool_call> not a real tag')",
        ]
        for text in samples:
            non_stream_content, non_stream_calls = parse_tool_calls(text)
            for chunk_size in (1, 2, 3, 7):
                with self.subTest(text=text, chunk_size=chunk_size):
                    chunks = [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]
                    buf = StreamToolCallBuffer()
                    events = self._drain(buf, chunks)
                    stream_content = "".join(v for k, v in events if k == "content") or None
                    stream_calls = [v for k, v in events if k == "tool_call"]
                    if non_stream_calls is None:
                        self.assertEqual(stream_content, non_stream_content)
                        self.assertEqual(stream_calls, [])
                    else:
                        self.assertEqual(
                            [call["function"]["name"] for call in stream_calls],
                            [call["function"]["name"] for call in non_stream_calls],
                        )
                        self.assertEqual(
                            [call["function"]["arguments"] for call in stream_calls],
                            [call["function"]["arguments"] for call in non_stream_calls],
                        )


if __name__ == "__main__":
    unittest.main()
