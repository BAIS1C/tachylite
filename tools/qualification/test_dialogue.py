"""Exercise dialogue failures without a GPU. Codex Desktop GPT-6 (gpt-6)."""
import unittest
from dialogue import recall, tool_choice, turns


class Dialogue(unittest.TestCase):
    def test_history_and_final_recall(self):
        prompts = list(turns())
        self.assertEqual(len(prompts), 16)
        events = []

        def request(body):
            i = len(events)
            self.assertEqual(len(body["messages"]), 2*i + 1)
            self.assertEqual(body["stream"], bool(i % 2))
            self.assertEqual(body["messages"][-1]["content"], prompts[i][0])
            self.assertEqual(body["messages"][0]["content"], prompts[0][0])
            return dict(choices=[dict(finish_reason="stop", message=dict(content=prompts[i][1]))],
                        usage=dict(prompt_tokens=12, completion_tokens=1), timings=dict(cache_n=2))

        self.request = request
        recall(self, lambda event, **row: events.append(row))
        self.assertEqual(events[-1]["turn"], 16)
        self.assertTrue(all(e["passed"] for e in events))

    def test_tool_followup(self):
        def request(body):
            if len(body["messages"]) == 1:
                self.assertEqual(body["tools"][1]["function"]["name"], "country_code")
                fn = dict(name="country_code", arguments='{"country":"Canada"}')
                call = dict(id="synthetic-77", type="function", function=fn)
                return dict(choices=[dict(message=dict(tool_calls=[call]), finish_reason="tool_calls")])
            self.assertEqual(body["messages"][2]["tool_call_id"], "synthetic-77")
            return dict(choices=[dict(message=dict(content="MZ439"), finish_reason="stop")])

        self.request = request
        tool_choice(self, True)

    def test_wrong_tool_never_executed(self):
        fn = dict(name="city_code", arguments='{"city":"Ottawa"}')
        call = dict(id="synthetic-01", type="function", function=fn)
        self.request = lambda body: dict(choices=[dict(message=dict(tool_calls=[call]),
                                                      finish_reason="tool_calls")])
        with self.assertRaisesRegex(RuntimeError, "incorrect selection"):
            tool_choice(self, False)


if __name__ == "__main__":
    unittest.main()
