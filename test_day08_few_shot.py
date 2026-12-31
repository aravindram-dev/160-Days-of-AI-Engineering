import unittest

from day08_few_shot import EXAMPLES, RULE, build_messages


class FewShotTests(unittest.TestCase):
    def test_zero_shot_has_only_instruction_and_request(self):
        self.assertEqual(build_messages("When do you open?"), [
            {"role": "system", "content": RULE},
            {"role": "user", "content": "When do you open?"},
        ])

    def test_only_the_examples_change(self):
        request = "My book is due tomorrow. Can I have another week?"
        baseline = build_messages(request)
        messages = build_messages(request, iter(EXAMPLES))
        self.assertEqual([messages[0], messages[-1]], baseline)
        self.assertEqual(len(messages), 8)
        for i, (question, label) in enumerate(EXAMPLES):
            self.assertEqual(messages[2*i + 1], {"role": "user", "content": question})
            self.assertEqual(messages[2*i + 2], {"role": "assistant", "content": label})

    def test_unknown_label_or_blank_input(self):
        with self.assertRaises(ValueError):
            build_messages("   ")
        for pair in [(" ", "HOLD"), ("Reserve it", "RESERVE")]:
            with self.assertRaises(ValueError):
                build_messages("New request", [pair])

    def test_evaluation_request_is_held_out(self):
        with self.assertRaisesRegex(ValueError, "evaluation"):
            build_messages("  CAN I   keep my copy until Friday? ", EXAMPLES)

    def test_conflicting_duplicate(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            build_messages("New request", [("Keep it", "RENEW"), ("keep  IT", "HOLD")])


if __name__ == "__main__":
    unittest.main()
