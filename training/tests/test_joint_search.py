"""CPU protocol checks for joint search; no training, downloads, or models."""
import builtins
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from genqa import hpo


def token_rows():
    """Use unequal sequence lengths to distinguish sample counts from token counts."""
    rows = []
    for i in range(256):
        length, targets = 5 + i % 20, 1 + i % 3
        rows.append({"id": str(i), "input_ids": [3] * length,
                     "labels": [-100] * (length - targets) + [3] * targets,
                     "target_tokens": targets})
    return rows


def score(seed=17, lr=2e-4, f1=80, em=70, cost=100, test_f1=50):
    return dict(seed=seed, fraction=.5, budget_label="fraction_0p5", peak_lr=lr,
                effective_batch=16, actual_input_tokens=cost, train_wall_seconds=1,
                f1=f1, em=em, test_f1=test_f1, formal=True, validation_n=256,
                validation_rows_sha256="validation", training_rows_sha256="train",
                prompt_sha256="prompt", base_dtype="bfloat16", model_revision="fixed")


class JointSearchProtocolTests(unittest.TestCase):
    def test_batches_use_identical_prefix_and_actual_token_budget(self):
        rows = token_rows()
        plan = hpo.make_checkpoint_plan(rows, formal=False)
        stream = plan["stream_indices"]
        for checkpoint in plan["checkpoints"]:
            end = checkpoint["end_examples"]
            self.assertEqual(end % 32, 0)
            prefix = stream[:end]
            expected_ids = [rows[i]["id"] for i in prefix]
            for size in (8, 16, 32):
                ids, tokens = [], 0
                for start in range(0, end, size):
                    group = [rows[i] for i in prefix[start:start + size]]
                    ids.extend(row["id"] for row in group)
                    tokens += hpo.step_token_counts(group, 4)["nonpadding_input_tokens"]
                self.assertEqual(ids, expected_ids)
                self.assertEqual(tokens, checkpoint["successful_input_tokens"])
                self.assertLessEqual(tokens, checkpoint["requested_tokens"])
            if end < len(stream):
                next_cost = sum(len(rows[i]["input_ids"]) for i in stream[:end + 32])
                self.assertGreater(next_cost, checkpoint["requested_tokens"])

    def test_partial_checkpoints_keep_full_two_epoch_lr_horizon(self):
        rows = token_rows()
        full = hpo.make_checkpoint_plan(rows, formal=False)
        short = hpo.make_checkpoint_plan(rows, fractions=(.125, .25), formal=False)
        horizon = full["full_horizon_tokens"]
        self.assertEqual(short["full_horizon_tokens"], horizon)
        self.assertEqual(short["checkpoints"], full["checkpoints"][:2])
        self.assertEqual(hpo.token_learning_rate(0, 4e-4, horizon), 0)
        self.assertAlmostEqual(hpo.token_learning_rate(.1 * horizon, 4e-4, horizon), 4e-4)
        self.assertAlmostEqual(hpo.token_learning_rate(.55 * horizon, 4e-4, horizon), 2e-4)
        self.assertGreater(hpo.token_learning_rate(.25 * horizon, 4e-4, horizon), 0)
        self.assertEqual(hpo.token_learning_rate(horizon, 4e-4, horizon), 0)

    def test_test_split_is_rejected_before_files_or_gpu_imports(self):
        original_import = builtins.__import__

        def guarded_import(name, *args, **kwargs):
            if name.split(".")[0] in {"torch", "transformers", "peft"}:
                self.fail("GPU libraries must not load before test rows are rejected")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=guarded_import), \
             patch.object(hpo.engine, "load_json") as read, \
             patch.object(hpo.engine, "load_model") as load:
            with self.assertRaisesRegex(ValueError, "test is forbidden"):
                hpo.evaluate_trajectory("missing", [{"id": "x", "split": "squad_test"}],
                                        model_path="unused")
            read.assert_not_called()
            load.assert_not_called()

    def test_single_seed_selection_uses_validation_not_test(self):
        records = [score(lr=1e-4, f1=79, test_f1=99),
                   score(lr=4e-4, f1=81, test_f1=20)]
        selected = hpo.select_best(records, expected_seeds=(17,))
        self.assertEqual(selected["selection_split"], "validation")
        self.assertEqual(selected["winner"]["peak_lr"], 4e-4)
        self.assertEqual(selected["winner"]["seed_count"], 1)

    def test_missing_or_duplicate_seed_is_not_a_completed_comparison(self):
        with self.assertRaises(ValueError):
            hpo.select_best([score()], expected_seeds=(17, 123))
        with self.assertRaises(ValueError):
            hpo.select_best([score(), score()], expected_seeds=(17,))

    def test_f1_ties_use_validation_em_then_actual_tokens(self):
        records = [score(lr=1e-4, em=69, cost=50), score(lr=2e-4, em=70, cost=200),
                   score(lr=4e-4, em=70, cost=100)]
        self.assertEqual(hpo.select_best(records, expected_seeds=(17,))["winner"]["peak_lr"], 4e-4)


if __name__ == "__main__":
    unittest.main()
