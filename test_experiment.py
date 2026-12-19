import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiment import CLASSES, STAGES, patient_split, read_matrix, run, score, synthetic


class ExperimentTests(unittest.TestCase):
    def test_patient_groups_stay_together(self):
        _, y, patients = synthetic(52)
        y, patients = np.repeat(y, 2), np.repeat(patients, 2)
        train, test = patient_split(y, patients, 52)
        self.assertFalse(set(patients[train]).intersection(patients[test]))
        self.assertEqual(len(train) + len(test), len(y))
        self.assertEqual(set(y[test]), {0, 1, 2})

    def test_auc_uses_probabilities(self):
        probs = np.array([[.4, .5, .1], [.2, .7, .1], [.1, .2, .7]])
        values = score(np.array([0, 1, 2]), probs, 0)
        self.assertEqual(values["roc_auc"], 1)
        self.assertEqual(values["recall"], 0)

    def test_local_csv_and_pipeline(self):
        x, y, patients = synthetic(52)
        data = pd.DataFrame(x, columns=[f"gene_{i}" for i in range(x.shape[1])])
        data["cancer_type"] = [CLASSES[c] for c in y]
        data["patient_id"] = patients
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic.csv"
            data.to_csv(path, index=False)
            result = run(*read_matrix(path), epochs=1, seed=52)
        self.assertEqual([x["stage"] for x in result["metrics"]], list(STAGES))
        self.assertEqual(result["training_patients"] + result["test_patients"], len(y))
        for row in result["metrics"]:
            for key in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
                self.assertTrue(0 <= row[key] <= 1)


if __name__ == "__main__":
    unittest.main()
