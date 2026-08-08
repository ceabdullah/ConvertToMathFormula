import base64
import tempfile
import unittest
from pathlib import Path

from mathformula.convert import (
    MAX_IMAGE_BYTES,
    NoMathFound,
    build_messages,
    clean_output,
    convert,
    detect_mime,
    encode_image,
)

PNG_HEADER = b"\x89PNG\r\n\x1a\n"


class StubClient:
    """Stands in for NvidiaClient; records what it was asked."""

    def __init__(self, reply):
        self.reply = reply
        self.messages = None
        self.model = None

    def chat(self, messages, model=None, **kwargs):
        self.messages = messages
        self.model = model
        return self.reply


def write_image(data: bytes, suffix: str = ".png") -> Path:
    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    tmp.write(data)
    tmp.close()
    return Path(tmp.name)


class TestCleanOutput(unittest.TestCase):
    def test_strips_labelled_code_fence(self):
        self.assertEqual(clean_output("```latex\n\\frac{a}{b}\n```"), "\\frac{a}{b}")

    def test_strips_bare_code_fence(self):
        self.assertEqual(clean_output("```\nx^2\n```"), "x^2")

    def test_strips_double_dollar(self):
        self.assertEqual(clean_output("$$E = mc^2$$"), "E = mc^2")

    def test_strips_single_dollar(self):
        self.assertEqual(clean_output("$x + y$"), "x + y")

    def test_strips_bracket_delimiters(self):
        self.assertEqual(clean_output("\\[a^2 + b^2 = c^2\\]"), "a^2 + b^2 = c^2")

    def test_strips_paren_delimiters(self):
        self.assertEqual(clean_output("\\(n!\\)"), "n!")

    def test_strips_think_block(self):
        raw = "<think>The user wants the quadratic formula.</think>\nx = \\frac{-b}{2a}"
        self.assertEqual(clean_output(raw), "x = \\frac{-b}{2a}")

    def test_fence_inside_think_block_still_cleaned(self):
        raw = "<think>hmm</think>\n```latex\n\\pi r^2\n```"
        self.assertEqual(clean_output(raw), "\\pi r^2")

    def test_leaves_clean_latex_untouched(self):
        self.assertEqual(clean_output("\\int_0^1 x^2 dx"), "\\int_0^1 x^2 dx")

    def test_does_not_mangle_internal_dollars(self):
        # Opening $ with no closing $ must not lose a character.
        self.assertEqual(clean_output("$5 costs more than 3"), "$5 costs more than 3")

    def test_multiline_output_preserved(self):
        self.assertEqual(clean_output("a = 1\nb = 2"), "a = 1\nb = 2")


class TestDetectMime(unittest.TestCase):
    def test_png_magic(self):
        self.assertEqual(detect_mime(PNG_HEADER, Path("x.bin")), "image/png")

    def test_jpeg_magic(self):
        self.assertEqual(detect_mime(b"\xff\xd8\xff\xe0junk", Path("x.bin")), "image/jpeg")

    def test_gif_magic(self):
        self.assertEqual(detect_mime(b"GIF89a...", Path("x.bin")), "image/gif")

    def test_webp_magic(self):
        self.assertEqual(detect_mime(b"RIFF\x00\x00\x00\x00WEBPVP8 ", Path("x.bin")), "image/webp")

    def test_falls_back_to_extension(self):
        self.assertEqual(detect_mime(b"garbage", Path("photo.jpg")), "image/jpeg")

    def test_unknown_raises(self):
        with self.assertRaises(ValueError):
            detect_mime(b"garbage", Path("notes.txt"))


class TestEncodeImage(unittest.TestCase):
    def test_produces_data_uri(self):
        path = write_image(PNG_HEADER + b"body")
        try:
            uri = encode_image(path)
            self.assertTrue(uri.startswith("data:image/png;base64,"))
            payload = uri.split(",", 1)[1]
            self.assertEqual(base64.b64decode(payload), PNG_HEADER + b"body")
        finally:
            path.unlink()

    def test_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            encode_image("/nonexistent/none.png")

    def test_empty_file_raises(self):
        path = write_image(b"")
        try:
            with self.assertRaises(ValueError):
                encode_image(path)
        finally:
            path.unlink()

    def test_oversized_image_raises_with_advice(self):
        path = write_image(PNG_HEADER + b"x" * MAX_IMAGE_BYTES)
        try:
            with self.assertRaises(ValueError) as ctx:
                encode_image(path)
            self.assertIn("Downscale", str(ctx.exception))
        finally:
            path.unlink()


class TestBuildMessages(unittest.TestCase):
    def test_text_only(self):
        msgs = build_messages(text="integral of x squared")
        self.assertEqual(msgs[0]["role"], "system")
        user_text = msgs[1]["content"][0]["text"]
        self.assertIn("integral of x squared", user_text)
        self.assertIn("LaTeX", user_text)

    def test_image_only_embeds_data_uri(self):
        path = write_image(PNG_HEADER + b"body")
        try:
            msgs = build_messages(image_path=path)
            parts = msgs[1]["content"]
            self.assertEqual(parts[0]["type"], "image_url")
            self.assertTrue(parts[0]["image_url"]["url"].startswith("data:image/png;base64,"))
        finally:
            path.unlink()

    def test_image_plus_text_carries_context(self):
        path = write_image(PNG_HEADER + b"body")
        try:
            msgs = build_messages(image_path=path, text="second line only")
            texts = [p["text"] for p in msgs[1]["content"] if p["type"] == "text"]
            self.assertTrue(any("second line only" in t for t in texts))
        finally:
            path.unlink()

    def test_format_changes_instruction(self):
        msgs = build_messages(text="x squared", output_format="mathml")
        self.assertIn("MathML", msgs[1]["content"][0]["text"])

    def test_unknown_format_raises(self):
        with self.assertRaises(ValueError):
            build_messages(text="x", output_format="wingdings")

    def test_no_input_raises(self):
        with self.assertRaises(ValueError):
            build_messages()


class TestConvert(unittest.TestCase):
    def test_cleans_by_default(self):
        client = StubClient("```latex\nE = mc^2\n```")
        self.assertEqual(convert(text="einstein", client=client), "E = mc^2")

    def test_raw_skips_cleanup(self):
        client = StubClient("```latex\nE = mc^2\n```")
        self.assertEqual(convert(text="einstein", client=client, raw=True), "```latex\nE = mc^2\n```")

    def test_no_math_found_raises(self):
        client = StubClient("NO_MATH_FOUND")
        with self.assertRaises(NoMathFound):
            convert(text="a photo of a cat", client=client)

    def test_model_override_passed_through(self):
        client = StubClient("x")
        convert(text="x", client=client, model="nvidia/custom")
        self.assertEqual(client.model, "nvidia/custom")


if __name__ == "__main__":
    unittest.main()
