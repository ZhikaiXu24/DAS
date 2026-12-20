"""Run with python -m unittest discover -s das-method/tests from the repository root."""

import base64
from io import BytesIO
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from PIL import Image


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        run = tempfile.TemporaryDirectory()
        cls.addClassCleanup(run.cleanup)
        settings = patch.dict(os.environ, {
            "SURVEY_RUN_DIR": run.name,
            "SURVEY_LLM_BASE_URL": "https://text.example.invalid/v1",
            "SURVEY_LLM_MODEL_NAME": "test-writer",
            "SURVEY_LLM_API_KEY": "mock-text",
            "SURVEY_LLM_PROFILE": "standard",
            "SURVEY_T2I_BASE_URL": "https://image.example.invalid/v1/",
            "SURVEY_T2I_MODEL_NAME": "test-illustrator",
            "SURVEY_T2I_API_KEY": "mock-image",
            "SURVEY_T2I_SIZE": "1024x1024",
        })
        settings.start()
        cls.addClassCleanup(settings.stop)
        from das_method import model_clients
        from das_method.visuals import images as generate_images

        cls.client = model_clients
        cls.images = generate_images

    def test_chat_and_stream(self):
        messages = [{"role": "user", "content": "Review the section."}]
        with patch.object(self.client, "OpenAI") as factory:
            self.client.get_llm_client.cache_clear()
            self.addCleanup(self.client.get_llm_client.cache_clear)
            create = factory.return_value.chat.completions.create
            item = Mock()
            item.message.content = "Done"
            item.delta.content = "Ready"
            create.return_value = Mock(choices=[item])
            self.assertEqual(self.client.call_llm_without_thinking(messages, retries=1), "Done")
            self.assertEqual(factory.call_args.kwargs["api_key"], "mock-text")
            self.assertEqual(factory.call_args.kwargs["base_url"], "https://text.example.invalid/v1")
            self.assertNotIn("extra_body", create.call_args.kwargs)
            create.return_value = [Mock(choices=[item])]
            self.assertEqual(self.client.call_llm_with_thinking(messages, stream=True, retries=1), "Ready")
            self.assertEqual(create.call_args.kwargs["model"], "test-writer")
            self.assertTrue(create.call_args.kwargs["stream"])

    def test_base64_and_url(self):
        buf = BytesIO()
        Image.new("RGB", (8, 4)).save(buf, "PNG")
        payload = buf.getvalue()
        link = "https://assets.example.invalid/test.png"
        for item in ({"url": link}, {"b64_json": base64.b64encode(payload).decode()}):
            with self.subTest(key=next(iter(item))), tempfile.TemporaryDirectory() as folder:
                prompt = Path(folder) / "Figure_taxonomy_prompt.md"
                prompt.write_text("Example figure", encoding="utf-8")
                prompt.with_name("Figure_taxonomy.tex").write_text(
                    r"\includegraphics{figure/Figure_taxonomy.png}", encoding="utf-8"
                )
                with patch.object(self.client.requests, "post") as post, patch.object(self.client.requests, "get") as get:
                    post.return_value.json.return_value = {"data": [item]}
                    get.return_value.content = payload
                    path = self.images.process_one(prompt, self.client.get_t2i_api_key(), None)
                    with Image.open(path) as image:
                        self.assertEqual((image.format, image.size), ("PNG", (8, 4)))
                    self.assertEqual(post.call_args.args[0], "https://image.example.invalid/v1/images/generations")
                    self.assertEqual(post.call_args.kwargs["headers"]["Authorization"], "Bearer mock-image")
                    self.assertEqual(post.call_args.kwargs["json"]["model"], "test-illustrator")
                    if "url" in item:
                        self.assertEqual(get.call_args.args[0], link)
                        self.assertNotIn("headers", get.call_args.kwargs)
                    else:
                        get.assert_not_called()


if __name__ == "__main__":
    unittest.main()
