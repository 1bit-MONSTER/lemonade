"""Server test help must exit before setup can change a running daemon."""

import contextlib
import io
import sys
import unittest
from unittest.mock import patch

from utils import server_base


class ServerHelpTests(unittest.TestCase):
    def test_help_skips_setup(self):
        for flag in ("-h", "--help"):
            output = io.StringIO()
            with (
                self.subTest(flag=flag),
                patch.object(sys, "argv", ["server_llm.py", flag]),
                patch.object(server_base, "_config", server_base._config.copy()),
                patch.object(unittest.TestLoader, "loadTestsFromTestCase") as load,
                contextlib.redirect_stdout(output),
            ):
                load.side_effect = AssertionError("help reached test collection")
                with self.assertRaises(SystemExit) as exit_status:
                    server_base.run_server_tests(
                        server_base.ServerTestBase, "LLM", modality="llm"
                    )
                self.assertEqual(exit_status.exception.code, 0)
                self.assertIn("--wrapped-server", output.getvalue())
                load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
