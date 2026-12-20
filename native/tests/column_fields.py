# SPDX-License-Identifier: AGPL-3.0-only
"""Keep field and trace checks identical for RichardsWarp column comparisons."""
import json

import numpy as np


def verify_columns(output, label, fields, report):
    name = report["scenario"]
    errors = {}
    report.update(validated=False, max_errors=errors)
    try:
        assert fields and all(np.isfinite(values).all() for values in fields.values())
        data = output / (name + ".npz")
        if label == "reference":
            with data.open("xb") as stream:
                np.savez(stream, **fields)
        else:
            trace = report["trace"]
            assert trace and all(row["launches"] > 0 and row["execution_mode"] in
                                 ("standard", "checked_parallel") for row in trace)
            with np.load(data, allow_pickle=False) as oracle:
                assert set(fields) == set(oracle.files)
                for key, actual in fields.items():
                    expected = oracle[key]
                    assert np.isfinite(expected).all() and actual.shape == expected.shape, key
                    assert actual.dtype == expected.dtype, key
                    if actual.dtype.kind == "f":
                        errors[key] = float(np.max(np.abs(actual - expected), initial=0.))
                    if actual.dtype.kind == "f" and not key.startswith("schedule."):
                        np.testing.assert_allclose(actual, expected, rtol=1.e-13, atol=1.e-14,
                                                   equal_nan=False, err_msg=key)
                    else:
                        np.testing.assert_array_equal(actual, expected, err_msg=key)
        report["validated"] = True
    finally:
        with (output / f"{name}-{label}.json").open("x") as stream:
            json.dump(report, stream, allow_nan=False, indent=2, sort_keys=True)
    print(name, label, len(fields), "fields, maximum error", max(errors.values(), default=0.),
          flush=True)
