import unittest
from unittest.mock import patch

from src.api_requests import BaseDashscopeProcessor


class BaseDashscopeProcessorTest(unittest.TestCase):
    @patch("src.api_requests.load_dotenv")
    def test_init_loads_env_before_configuring_dashscope(self, mock_load_dotenv):
        BaseDashscopeProcessor()

        mock_load_dotenv.assert_called_once_with()

    @patch("src.api_requests.dashscope.Generation.call")
    def test_send_message_raises_clear_error_for_dashscope_request_failure(self, mock_call):
        mock_call.return_value = {
            "status_code": 400,
            "request_id": "req-123",
            "code": "InvalidParameter",
            "message": "url error, please check url!",
            "output": None,
            "usage": None,
        }

        processor = BaseDashscopeProcessor()

        with self.assertRaises(RuntimeError) as ctx:
            processor.send_message(
                model="qwen-turbo-latest",
                system_content="system",
                human_content="user",
            )

        message = str(ctx.exception)
        self.assertIn("DashScope request failed", message)
        self.assertIn("status_code=400", message)
        self.assertIn("code=InvalidParameter", message)
        self.assertIn("request_id=req-123", message)

    @patch.dict("os.environ", {"DASHSCOPE_BASE_URL": "https://dashscope-intl.aliyuncs.com/api/v1"}, clear=False)
    def test_init_applies_optional_dashscope_base_url(self):
        processor = BaseDashscopeProcessor()

        self.assertEqual(processor.base_url, "https://dashscope-intl.aliyuncs.com/api/v1")

    def test_send_message_rejects_unsupported_model_alias(self):
        processor = BaseDashscopeProcessor()

        with self.assertRaises(ValueError) as ctx:
            processor.send_message(model="qwen3.5-27b")

        message = str(ctx.exception)
        self.assertIn("Unsupported DashScope model alias", message)
        self.assertIn("qwen3.5-27b", message)


if __name__ == "__main__":
    unittest.main()
