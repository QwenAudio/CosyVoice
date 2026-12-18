import unittest

from cosyvoice.cli.frontend import CosyVoiceFrontEnd
from cosyvoice.utils.frontend_utils import split_paragraph


class DummyTokenizer:
    def encode(self, text, allowed_special='all'):
        return list(text)


class SplitParagraphTest(unittest.TestCase):
    def test_empty_text(self):
        self.assertEqual(split_paragraph('', list), [])

    def test_punctuation_before_quote(self):
        self.assertEqual(split_paragraph('。"你好"', list), ['"你好"。'])

    def test_normal_sentences(self):
        self.assertEqual(split_paragraph('你好。世界。', list), ['你好。世界。'])


class TextNormalizeTest(unittest.TestCase):
    def make_frontend(self):
        frontend = CosyVoiceFrontEnd.__new__(CosyVoiceFrontEnd)
        frontend.text_frontend = ''
        frontend.tokenizer = DummyTokenizer()
        frontend.allowed_special = 'all'
        frontend.inflect_parser = object()
        return frontend

    def test_empty_text(self):
        self.assertEqual(self.make_frontend().text_normalize(''), [''])

    def test_whitespace_only_text(self):
        self.assertEqual(self.make_frontend().text_normalize('   '), [''])


if __name__ == '__main__':
    unittest.main()
