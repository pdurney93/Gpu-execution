# SPDX-License-Identifier: AGPL-3.0-only
"""Observe accepted DarcyWarp water receipts without changing solver settings."""
import contextlib
import dataclasses
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys

from host_timing import Measurement

import numpy as np
import warp as wp


class Checks:
    def __init__(self, suite, label, output):
        self.label = label
        self.device = "cpu" if label == "reference" else label
        self.converted = label != "reference"
        self.output = output
        self.factory = suite.WarpDarcySolver
        self.index = 0
        assert self.converted == hasattr(wp, "device_stats")

    def construct(self, **options):
        options["device"] = self.device
        model = self.factory(**options)
        original = model.accepted_water_receipt

        def observe(**kwargs):
            receipt = original(**kwargs)
            prefix = str(self.count) + "."
            self.count += 1
            for field in dataclasses.fields(receipt):
                value = getattr(receipt, field.name)
                if isinstance(value, np.ndarray):
                    self.fields[prefix + field.name] = value.copy()
            for key, component in receipt.source_components.items():
                for name in ("injection_rate", "extraction_rate"):
                    self.fields[prefix + key + "." + name] = getattr(component, name).copy()
            if receipt.dt is not None:
                self.fields[prefix + "dt"] = np.asarray(receipt.dt)
            return receipt

        model.accepted_water_receipt = observe
        return model

    @contextlib.contextmanager
    def test(self, name, **settings):
        self.index += 1
        self.count = 0
        self.fields = {}
        scenario = f"receipts-{self.index:02d}"
        if self.converted:
            wp.start_kernel_trace(self.device)
        timer = Measurement()
        try:
            yield
            wp.synchronize_device(self.device)
            timing = timer.finish(self.device)
        finally:
            trace = wp.stop_kernel_trace() if self.converted else []
        errors = {}
        report = dict(scenario=scenario, scope=name, settings=settings, level="model",
                      device=self.device, trace=trace, elapsed=timing["wall_s"],
                      workflow_timing=timing, receipts=self.count,
                      fields=len(self.fields), max_errors=errors, validated=False,
                      process_maxrss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        data = self.output / (scenario + ".npz")
        try:
            assert self.count and self.fields
            for key, values in self.fields.items():
                assert np.isfinite(values).all(), key
            if self.converted:
                # Two upstream Picard storage controls run entirely on the
                # host. Other host solves may dispatch only a fill or a copy.
                assert trace or name == "picard_receipt_retains_its_selected_storage_equation"
                assert all(row["launches"] > 0 and row["execution_mode"] in
                           ("standard", "checked_parallel") for row in trace)
                names = {row["name"] for row in trace}
                if not names:
                    report["execution"] = "host_only"
                elif names <= {"fill_uniform_recharge_kernel", "copy_field_kernel"}:
                    report["execution"] = "preparation_only"
                else:
                    report["execution"] = "solver_kernels"
                with np.load(data) as oracle:
                    assert set(self.fields) == set(oracle.files)
                    for key, values in self.fields.items():
                        ref = oracle[key]
                        assert ref.shape == values.shape and ref.dtype == values.dtype, key
                        assert np.isfinite(ref).all(), key
                        if ref.dtype.kind == "f":
                            errors[key] = float(np.max(np.abs(values-ref), initial=0.))
                            np.testing.assert_allclose(values, ref, rtol=1.e-12, atol=1.e-10,
                                                       equal_nan=False, err_msg=key)
                        else:
                            np.testing.assert_array_equal(values, ref, err_msg=key)
            else:
                with data.open("xb") as stream:
                    np.savez(stream, **self.fields)
            report["validated"] = True
        finally:
            with (self.output / f"{scenario}-{self.label}.json").open("x") as stream:
                json.dump(report, stream, allow_nan=False, indent=2, sort_keys=True)
        print(scenario, name, settings, self.label, self.count, "receipts, maximum error",
              max(errors.values(), default=0.), flush=True)


def main(label, output):
    wp.init()
    source = Path(os.environ["DARCYWARP_ROOT"]) / "tests/test_transport_receipts_2d.py"
    spec = importlib.util.spec_from_file_location("external_suite", source)
    suite = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(suite)
    checks = Checks(suite, label, output)
    suite.WarpDarcySolver = checks.construct
    suite.test_mobile_geometry_and_transmissivity(checks)
    suite.test_substep_storage_and_rollback(checks)
    suite.test_prescribed_and_stream_exchange(checks)
    assert checks.index >= 14


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
