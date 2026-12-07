import unittest

from scripts.evaluate_chat import trim_at_role_boundary


class ChatEvaluationTest(unittest.TestCase):
    def test_trim_at_newline_role_boundary(self):
        text = "中国的首都是北京。\n用户：下一个问题"

        cleaned, truncated = trim_at_role_boundary(text)

        self.assertEqual(cleaned, "中国的首都是北京。")
        self.assertTrue(truncated)

    def test_trim_at_inline_sentence_boundary(self):
        text = "中国的首都是北京。用户:请再回答一次。助手:好的。"

        cleaned, truncated = trim_at_role_boundary(text)

        self.assertEqual(cleaned, "中国的首都是北京。")
        self.assertTrue(truncated)

    def test_trim_at_beginning_of_response(self):
        cleaned, truncated = trim_at_role_boundary("助手：我不应该输出这个角色提示。")

        self.assertEqual(cleaned, "")
        self.assertTrue(truncated)

    def test_keep_normal_answer(self):
        text = "系统会向用户：提供操作说明。"

        cleaned, truncated = trim_at_role_boundary(text)

        self.assertEqual(cleaned, text)
        self.assertFalse(truncated)


if __name__ == "__main__":
    unittest.main()
