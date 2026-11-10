"""Check history timing without MLX, model weights, or acoustic inference."""
import contextlib
import io
import unittest

import numpy as np

from diagnose_tree_steps import run_condition


class FakeTokenizer:
    def encode(self, text):
        return [ord(char) for char in text]


class FakeStream:
    use_cache = False
    tok = FakeTokenizer()

    def __init__(self):
        self.ctx = np.array([[1]])
        self.prompts = []
        self.received_frames = []

    def embed(self, ids):
        return np.asarray(ids)[:, None]

    def feed(self, frames, word):
        if word != "":
            raise AssertionError("Transcript labels reached the decoder API")
        self.prompts.append(self.ctx.copy())
        self.received_frames.append(frames.copy())
        self.ctx = np.concatenate([self.ctx, [[2]], self.embed(self.tok.encode(" <wait>\n"))])
        return []


class TreeHistoryControlTests(unittest.TestCase):
    def test_only_prior_target_enters_next_prediction(self):
        frames = np.arange(8 * 512).reshape(8, 512)
        segments = [("house", 0, 2), ("tree", 2, 4)]
        targets = ["+ house1: house", "+ tree1: tree h=4"]
        free, teacher = FakeStream(), FakeStream()
        with contextlib.redirect_stdout(io.StringIO()):
            free_rows = run_condition(free, frames, segments, targets, teacher_history=False, array_ops=np)
            teacher_rows = run_condition(teacher, frames, segments, targets, teacher_history=True, array_ops=np)
        self.assertEqual([row["prediction"] for row in teacher_rows], ["<wait>", "<wait>"])
        self.assertEqual([row["prediction"] for row in free_rows], [row["prediction"] for row in teacher_rows])
        np.testing.assert_array_equal(teacher.prompts[0], free.prompts[0])
        self.assertEqual(teacher.prompts[1][:, 0].tolist(), [1, 2] + teacher.tok.encode(" " + targets[0] + "\n"))
        self.assertEqual(free.prompts[1][:, 0].tolist(), [1, 2] + free.tok.encode(" <wait>\n"))
        np.testing.assert_array_equal(teacher.received_frames[1], frames[2:4])

    def test_optional_probe_sees_prior_history_before_current_target(self):
        stream = FakeStream()
        prompts = []

        def scorer(current_stream, prompt, target, array_ops):
            prompts.append(prompt.copy())
            return {"stub": True}

        target = "+ tree1: tree h=4"
        with contextlib.redirect_stdout(io.StringIO()):
            rows = run_condition(stream, np.zeros((2, 512)), [("tree", 0, 2)], [target],
                                 teacher_history=True, array_ops=np, probe_logprobs=True, scorer=scorer)
        self.assertEqual(prompts[0][:, 0].tolist(), [1, 2])
        self.assertEqual(rows[0]["candidate_logprobs"], {"stub": True})
        self.assertEqual(stream.ctx[:, 0].tolist(), [1, 2] + stream.tok.encode(" " + target + "\n"))


if __name__ == "__main__":
    unittest.main()
