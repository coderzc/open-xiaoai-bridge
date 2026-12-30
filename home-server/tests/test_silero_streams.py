import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np


class SileroStreamsTest(unittest.TestCase):
    def test_streams_share_model_but_keep_independent_history(self):
        runtime = Mock()
        path = Path(__file__).resolve().parents[1] / "core/services/audio/vad/silero.py"
        spec = importlib.util.spec_from_file_location("silero_for_test", path)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"onnxruntime": runtime, "core.utils.file": Mock()}):
            spec.loader.exec_module(module)
            vad = module.Silero.model
            kws = module.create_silero().model

        runtime.InferenceSession.assert_called_once()
        self.assertIs(vad.session, kws.session)
        self.assertIsNot(vad._state, kws._state)
        self.assertIsNot(vad._context, kws._context)
        vad.session.run.side_effect = lambda _, inputs: (0, inputs["state"] + 1)
        vad(np.ones(512, dtype=np.float32), 16000)
        kws(np.zeros(512, dtype=np.float32), 16000)
        kws(np.zeros(512, dtype=np.float32), 16000)
        np.testing.assert_array_equal(vad._state, 1)
        np.testing.assert_array_equal(kws._state, 2)
        np.testing.assert_array_equal(vad._context, 1)
        np.testing.assert_array_equal(kws._context, 0)
