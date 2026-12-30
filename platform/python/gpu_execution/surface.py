# SPDX-License-Identifier: AGPL-3.0-only
"""Direct FP64 adaptive MUSCL–Hancock shallow water on rectangular cells."""

import json
import operator
import os

import numpy as np

from .finite_volume import _TransientWorker, executable


class ReplayCFLViolation(RuntimeError):
    """The prescribed trial exceeded the accepted midpoint wave limit."""


def _plane(value, shape, name, *, code=None, positive=False):
    raw = np.asarray(value)
    if raw.shape and raw.shape != shape:
        raise ValueError(f"{name} must be scalar or have shape {shape}")
    if raw.dtype.kind not in "biuf" or not np.isfinite(raw).all():
        raise ValueError(f"{name} must contain finite real values")
    if code is not None and not np.isin(raw, range(code + 1)).all():
        raise ValueError(f"invalid {name} code")
    if positive and np.any(raw < 0):
        raise ValueError(f"negative {name}")
    return np.ascontiguousarray(np.broadcast_to(raw, shape), dtype="<f8" if code is None else "<i4")


def _series(series, *, rain=False):
    if series is None:
        return ()
    times, values = series
    t = np.ascontiguousarray(times, dtype="<f8")
    v = np.ascontiguousarray(values, dtype="<f8")
    if (
        t.ndim != 1
        or not 2 <= t.size <= 1_000_000
        or v.shape != t.shape
        or not np.isfinite(t).all()
        or not np.isfinite(v).all()
        or t[0] > 0
        or np.any(np.diff(t) <= 0)
        or (rain and np.any(v < 0))
    ):
        raise ValueError("expected increasing forcing times starting at or before zero and finite rates")
    return t, v


def _flood_history(state, nx, ny):
    fields = state["arrays"]
    cfl = np.asarray(fields["fv2_cfl_predictor"]).item()
    controls = [cfl, state["initial_volume"], state["time"], state["steps"]]
    planes = [_plane(controls, (4,), "restart controls", positive=True)]
    for name in ("maximum", "soil", "rain_sum", "inflow", "outflow"):
        planes.append(_plane(fields[name], (nx * ny,), name, positive=True))
    for kind in ("flux", "volume"):
        for axis, count in (("x", (nx + 1) * ny), ("y", nx * (ny + 1))):
            key = kind + "_" + axis
            values = fields[key]
            if kind == "flux":
                # The zeroth component is the accepted unit-width discharge.
                values = values.reshape(count, 3)[:, 0]
            planes.append(_plane(values, (count,), key))
    return tuple(planes)


class Surface(_TransientWorker):
    """Resident shallow-water plan, with physical fields in SI units.

    Supply dx as a scalar or one width per column and dy as a scalar or
    one height per row. Fields have shape (ny, nx). X and Y faces add a column
    and row respectively. Codes 0 and 1 reflect, 2 permits outflow only,
    and 3 prescribes a stage with velocity extrapolation. They apply to
    exterior and mask edges only. Positive hu and hv follow increasing
    column and row. Change forcing between intervals without reconstructing
    the plan. Restore a checkpoint before resuming a failed interval.

    limiter selects adaptive, mc or minmod reconstruction. With
    cfl_policy="directional", sum the two directional maximum wave rates.
    timestep_predictor="geometric" damps rapid proposal changes. "damped"
    applies 0.90 * sqrt(dt * bound) even near equilibrium. Both keep
    the midpoint acceptance test unchanged. The predictor and CFL
    options default to the legacy FloodWarp timestep policy.

    rainfall and stage_series_x/y are optional (times_s, values) pairs.
    Rain adds to the per-cell rate through rainfall_multiplier and ends
    at the last knot. Stage curves override prescribed faces on that axis
    and must cover the interval. Optional exponential_infiltration takes
    (f0, fd, conductivity), in m/s, m and m/s. This loss adds to the
    constant infiltration rate and depletes with cumulative infiltration.
    """

    _full_header = False
    _keep_dry_sentinel = False
    supports_face_options = True
    supports_structures = True
    structure_controls = (
        "structure_width", "structure_height", "structure_invert_a", "structure_invert_b",
        "structure_crest", "structure_manning", "structure_length", "structure_entrance",
        "structure_exit_loss", "structure_weir_factor", "structure_crest_length", "structure_capacity",
    )
    supports_routed_contact = True

    def _binary(self):
        binary = executable()
        if binary is None:
            raise RuntimeError("Install the GPU Execution direct release worker")
        return binary

    def __init__(
        self,
        *,
        bed_elevation,
        dx,
        dy,
        depth=0.0,
        hu=0.0,
        hv=0.0,
        active_mask=1,
        manning_n=0.0,
        rain=0.0,
        infiltration=0.0,
        boundary_x=0,
        boundary_y=0,
        stage_x=0.0,
        stage_y=0.0,
        flux_scheme="contact_hll",
        stage_boundary_momentum="velocity_extrapolation",
        free_boundary_reconstruction="one_sided",
        routed_contact_infiltration=False,
        gravity=9.81,
        dry_depth=1e-4,
        cfl=0.4,
        maximum_dt=1.0,
        minimum_dt=0.0,
        fp32_power=True,
        execution_mode="dense",
        limiter="adaptive",
        cfl_policy="legacy",
        timestep_predictor="legacy",
        implicit_gravity=False,
        linearize=False,
        local_switching=False,
        rainfall=None,
        rainfall_multiplier=1.0,
        stage_series_x=None,
        stage_series_y=None,
        exponential_infiltration=None,
        _history=None,
        _network=None,
    ):
        binary = self._binary()
        self.shape = np.shape(bed_elevation)
        if len(self.shape) != 2 or not 0 < np.size(bed_elevation) <= 8_000_000:
            raise ValueError("expected a nonempty 2D bed")
        ny, nx = self.shape
        self.x_faces = (ny, nx + 1)
        self.y_faces = (ny + 1, nx)
        widths = ()
        if np.ndim(dx) or np.ndim(dy):
            columns = _plane(dx, (nx,), "column widths")
            rows = _plane(dy, (ny,), "row widths")
            dx, dy = columns.min(), rows.min()
            if columns.max() != dx or rows.max() != dy:
                widths = (columns, rows)
        controls = np.array([dx, dy, gravity, dry_depth, cfl, maximum_dt, minimum_dt], dtype="<f8")
        if (
            controls.shape != (7,)
            or not np.isfinite(controls).all()
            or np.any(controls[:6] <= 0)
            or cfl > 0.45
            or not 0 <= minimum_dt <= maximum_dt
        ):
            raise ValueError("invalid mesh or timestep controls")
        self._area = rows[:, None] * columns if widths else float(dx) * float(dy)
        series = (_series(rainfall, rain=True), _series(stage_series_x), _series(stage_series_y))
        counts = [pair[0].size if pair else 0 for pair in series]
        self.rain_count = counts[0]
        self.stage_counts = dict(x=counts[1], y=counts[2])
        self.exponential = exponential_infiltration is not None
        limiters = ("adaptive", "mc", "minmod")
        if limiter not in limiters:
            raise ValueError("expected adaptive, mc or minmod limiter")
        if cfl_policy not in ("legacy", "directional"):
            raise ValueError("expected legacy or directional CFL policy")
        predictors = ("legacy", "geometric", "damped")
        if timestep_predictor not in predictors:
            raise ValueError("expected legacy, geometric or damped timestep predictor")
        if execution_mode not in ("dense", "tiles"):
            raise ValueError("expected dense or tiles execution")
        if not isinstance(implicit_gravity, bool) or not isinstance(local_switching, bool):
            raise ValueError("gravity and local switching require booleans")
        if local_switching and not implicit_gravity:
            raise ValueError("local switching requires gravity projection")
        if implicit_gravity and (widths or dx != dy
                                 or limiter != "adaptive" or cfl_policy != "legacy"):
            raise ValueError("gravity requires uniform square cells, adaptive slopes and legacy CFL")
        if not isinstance(linearize, bool) or linearize and execution_mode != "dense":
            raise ValueError("hydraulic derivatives require dense execution")
        laws = ("velocity_extrapolation", "discharge_extrapolation", "characteristic")
        if stage_boundary_momentum not in laws or free_boundary_reconstruction not in ("one_sided", "constant"):
            raise ValueError("Unsupported Hancock boundary law")
        if flux_scheme not in ("contact_hll", "low_froude_hll"):
            raise ValueError("Unsupported Hancock flux")
        if implicit_gravity and (free_boundary_reconstruction != "one_sided" or flux_scheme != "contact_hll"):
            raise ValueError("Gravity requires one-sided contact HLL")
        if not isinstance(routed_contact_infiltration, bool):
            raise ValueError("routed_contact_infiltration must be boolean")
        if _network is not None and linearize and _network[0][1]:
            raise NotImplementedError("Hydraulic structures require forward execution")
        self.link_count = self.pump_count = 0
        if _network is not None:
            self.link_count, self.pump_count = map(int, _network[0][:2])
        face_options = ((laws.index(stage_boundary_momentum) << 2)
                        | (int(free_boundary_reconstruction == "constant") << 4)
                        | (int(flux_scheme == "low_froude_hll") << 5)
                        | (int(routed_contact_infiltration) << 6)
                        | (int(_network is not None) << 7))
        self._statistics_size = 96 if implicit_gravity else 86
        controls_header = ()
        if (
            self._full_header
            or face_options
            or linearize
            or implicit_gravity
            or execution_mode == "tiles"
            or limiter != "adaptive"
            or cfl_policy != "legacy"
            or timestep_predictor != "legacy"
        ):
            controls_header = (
                np.array(
                    [
                        limiters.index(limiter) | face_options,
                        cfl_policy == "directional",
                        predictors.index(timestep_predictor),
                        _history is not None,
                        bool(widths),
                    ],
                    dtype="<i4",
                ),
            )
        extra = []
        if (
            controls_header
            or widths
            or _history is not None
            or any(counts)
            or exponential_infiltration is not None
        ):
            extra.append(np.array([*counts, int(exponential_infiltration is not None)], dtype="<i4"))
            for pair in series:
                extra.extend(pair)
            if rainfall is not None:
                extra.append(_plane(rainfall_multiplier, self.shape, "rainfall multiplier", positive=True))
            if exponential_infiltration is not None:
                extra.extend(self._soil(*exponential_infiltration))
        planes = (
            np.array([nx, ny, int(bool(fp32_power))], dtype="<i4"),
            *controls_header,
            *extra,
            *widths,
            _plane(active_mask, self.shape, "mask", code=1),
            _plane(boundary_x, self.x_faces, "boundary_x", code=3),
            _plane(boundary_y, self.y_faces, "boundary_y", code=3),
            controls,
            _plane(bed_elevation, self.shape, "bed"),
            _plane(manning_n, self.shape, "Manning roughness", positive=True),
            *self._rates(rain, infiltration),
            _plane(depth, self.shape, "depth", positive=True),
            _plane(hu, self.shape, "hu"),
            _plane(hv, self.shape, "hv"),
            *self._stages(stage_x, stage_y),
        )
        command = "--surface-forcing" if extra else "--surface"
        if _history is not None:
            command = "--surface-restart"
            planes += _history
        if _network is not None:
            planes += _network
        if widths:
            command = "--surface-grid-restart" if _history is not None else "--surface-grid"
        if controls_header:
            # Older workers must reject these choices rather than run defaults.
            command = "--surface-tiles" if execution_mode == "tiles" else "--surface-options"
        if linearize:
            command = "--surface-linear"
        if implicit_gravity:
            command = "--surface-local" if local_switching else "--surface-gravity"
            if execution_mode == "tiles":
                command += "-tiles"
        if linearize and implicit_gravity:
            command = "--surface-linear-local" if local_switching else "--surface-linear-gravity"
        self._open([binary, command, "-"], env=dict(os.environ, DW_VK_REPLY_TIMINGS="1"))
        try:
            self.settings = json.loads(self._write(planes))
            self.settings.update(stage_boundary_momentum=stage_boundary_momentum, flux_scheme=flux_scheme,
                                 free_boundary_reconstruction=free_boundary_reconstruction)
            if _network is not None and not self._full_header and (
                    self.settings.get("surface_links") != self.link_count or
                    self.settings.get("surface_pumps") != self.pump_count):
                raise RuntimeError("Worker did not bind the hydraulic structures")
            if linearize and self.link_count and not self.settings.get("surface_opening_actions"):
                raise RuntimeError("Update GPU Execution for opening derivatives")
            if routed_contact_infiltration:
                self.settings["routed_contact_infiltration"] = True
            if linearize and not self.settings.get("surface_hydraulic_actions"):
                raise RuntimeError("Worker did not prepare hydraulic derivatives")
            if implicit_gravity and (not self.settings.get("surface_implicit_gravity")
                                     or self.settings.get("surface_local_switching") != local_switching):
                raise RuntimeError("Worker did not prepare the requested gravity projection")
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _face_options(config):
        return dict(flux_scheme=config.get("flux_scheme"),
                    stage_boundary_momentum=config.get("stage_boundary_momentum"),
                    free_boundary_reconstruction=config.get("free_boundary_reconstruction", "constant"))

    @classmethod
    def from_floodwarp(cls, state, *, execution_mode="dense", structures=None, **backend_options):
        """Start or resume a FloodWarp HancockSolver.capture_state() snapshot.

        No Warp runtime is needed for import. Use device checkpoints once
        the plan is resident. The clock and cumulative budgets continue.
        """
        fields = state["arrays"]
        if structures is not None:
            links, pumps, points = structures
            sizes = len(links), len(pumps), len(points)
            if max(sizes) > 4_000_000 or not sum(sizes[:2]):
                raise ValueError("Invalid structure counts")
            config = state["configuration"].copy()
            parts = []
            for name, rows, cols in (("links", links, 16), ("pumps", pumps, 12), ("points", points, 2)):
                parts.append(_plane(rows, (len(rows), cols), name))
            for key, count, name, cols in (("structures", sizes[0], "structure_records", 7),
                                            ("pumps", sizes[1], "pump_records", 8)):
                if count:
                    if key not in config:
                        raise ValueError(f"Missing {key} identity")
                    config.pop(key)
                    parts.append(_plane(fields[name], (count, cols), name))
            if sizes[1]:
                parts.append(_plane(fields["pump_enabled"], (sizes[1],), "enabled"))
            backend_options["_network"] = (np.array(sizes, dtype="<u4"), *[p for p in parts if p.size])
            state = dict(state, configuration=config)
        config = state["configuration"]
        time = float(state["time"])
        steps = operator.index(state["steps"])
        if not np.isfinite(time) or time < 0 or not 0 <= steps < 2**53 or (time == 0) != (steps == 0):
            raise ValueError("invalid FloodWarp checkpoint clock")
        required = {
            "method": "fv1_hancock",
            "integration": "unsplit_hancock_strang_drag",
            "reconstruction": "muscl_ordered_bed_velocity_v2",
            "thin_film_flux_revision": 2,
        }
        if config.get("implicit_gravity"):
            required["integration"] = ("local_semi_implicit_gravity_v1" if config.get("local_switching")
                                       else "semi_implicit_gravity_v1")
        if config.get("limiter") == "adaptive":
            required["shock_sensor"] = "compressive_froude_band_one_cell_halo_v1"
        for name, expected in required.items():
            if config.get(name) != expected:
                raise ValueError(f"unsupported FloodWarp {name}")
        controls = ("dx", "dy", "gravity", "dry_depth", "cfl", "maximum_dt", "minimum_dt")
        options = {name: config[name] for name in controls}
        options.update(cls._face_options(config))
        if "routed_contact_infiltration" in config:
            options["routed_contact_infiltration"] = config["routed_contact_infiltration"]
        options.update(
            implicit_gravity=config.get("implicit_gravity", False),
            local_switching=config.get("local_switching", False),
            limiter=config.get("limiter"),
            cfl_policy=config.get("cfl_policy", "legacy"),
            timestep_predictor=config.get("timestep_predictor", "legacy"),
        )
        extra = (
            set(config) - set(required) - set(options) - {
                "nx", "ny", "stage_forcing", "manning_precision",
                "stage_boundary_momentum", "free_boundary_reconstruction", "flux_scheme",
            }
        )
        if extra:
            raise ValueError(f"unsupported FloodWarp settings {sorted(extra)}")
        precision = config.get("manning_precision", "fp64")
        if precision not in ("fp64", "fp32_power"):
            raise ValueError("unsupported Manning precision")
        nx, ny = config["nx"], config["ny"]
        q = fields["q"].reshape(ny, nx, 3)
        if steps:
            options["_history"] = _flood_history(state, nx, ny)
        else:
            for key in ("soil", "rain_sum", "inflow", "outflow", "volume_x", "volume_y", "fv2_cfl_predictor"):
                if np.any(fields[key]):
                    raise ValueError(f"nonzero initial FloodWarp history {key}")
            if not np.array_equal(fields["maximum"].reshape(ny, nx), q[..., 0]):
                raise ValueError("noninitial peak water history")
        for key, target in (
            ("bed", "bed_elevation"),
            ("manning", "manning_n"),
            ("active", "active_mask"),
            ("rain", "rain"),
            ("infil", "infiltration"),
        ):
            options[target] = fields[key].reshape(ny, nx)
        if np.any(fields["f0"]) or np.any(fields["conductivity"]):
            options["exponential_infiltration"] = tuple(
                fields[key].reshape(ny, nx) for key in ("f0", "fd", "conductivity")
            )
        # A dry forecast still defines forcing knots and rebindable
        # ordinates. Omit only the built-in dry sentinel on forward plans.
        keep_curve = cls._keep_dry_sentinel or backend_options.get("linearize")
        if len(state["rain_times"]) and (keep_curve or np.any(state["rain_rates"])
                                         or not np.array_equal(state["rain_times"], [0., 1.e100])):
            options["rainfall"] = state["rain_times"], state["rain_rates"]
            options["rainfall_multiplier"] = fields["multiplier"].reshape(ny, nx)
        for axis, shape in (("x", (ny, nx + 1)), ("y", (ny + 1, nx))):
            options["boundary_" + axis] = fields["types_" + axis].reshape(shape)
            options["stage_" + axis] = fields["stages_" + axis].reshape(shape)
            options["stage_series_" + axis] = config["stage_forcing"][axis]
        return cls(
            **options,
            **backend_options,
            execution_mode=execution_mode,
            depth=q[..., 0],
            hu=q[..., 1],
            hv=q[..., 2],
            fp32_power=precision == "fp32_power",
        )

    def _soil(self, initial, decay, conductivity):
        f0 = _plane(initial, self.shape, "initial capacity", positive=True)
        fd = _plane(decay, self.shape, "decay depth", positive=True)
        cond = _plane(conductivity, self.shape, "conductivity", positive=True)
        if np.any(fd <= 0) or np.any(f0 < cond):
            raise ValueError("require fd > 0 and f0 >= conductivity")
        return f0, fd, cond

    def _control(self, planes, command):
        if not self.settings.get("surface_controls"):
            raise RuntimeError("Update the Vulkan worker for resident surface controls")
        self._write(planes, command)

    def set_initial_state(self, *, depth, hu=0., hv=0.):
        """Update depth, momentum, initial peak and storage at time zero."""
        if not self.settings.get("surface_initial_state"):
            raise RuntimeError("Update the Vulkan worker for initial-state trials")
        planes = (_plane(depth, self.shape, "depth", positive=True),
                  _plane(hu, self.shape, "hu"), _plane(hv, self.shape, "hv"))
        self._control(planes, b"initial_state\n")

    def set_bed(self, *, bed_elevation):
        """Replace elevations on a derivative plan at fixed depth and momentum."""
        if not self.settings.get("surface_bed_control"):
            raise RuntimeError("Bed trials require a Vulkan worker prepared with linearize=True")
        self._control((_plane(bed_elevation, self.shape, "bed"),), b"bed\n")

    def set_manning(self, *, manning_n):
        """Replace roughness while retaining the current depth and momentum."""
        self._control((_plane(manning_n, self.shape, "Manning roughness", positive=True),), b"manning\n")

    def set_rainfall_rates(self, *, rates_m_s):
        """Replace rainfall ordinates at the original knot times."""
        if not self.rain_count or np.shape(rates_m_s) != (self.rain_count,):
            raise ValueError("Expected one rate per existing rainfall knot")
        self._control((_plane(rates_m_s, (self.rain_count,), "rainfall", positive=True),), b"rain_rates\n")

    def set_stage_levels(self, *, axis, levels):
        """Replace signed stage elevations on an existing time grid."""
        if not self.settings.get("surface_stage_controls"):
            raise RuntimeError("Update the Vulkan worker for stage control trials")
        count = self.stage_counts.get(axis)
        if not count or np.shape(levels) != (count,):
            raise ValueError("Expected one level per existing stage knot on x or y")
        self._control((_plane(levels, (count,), "stage levels"),), f"levels_{axis}\n".encode("ascii"))

    def set_rainfall_spatial_multiplier(self, *, multiplier):
        if not self.rain_count:
            raise ValueError("Prepare a rainfall curve first")
        self._control((_plane(multiplier, self.shape, "rainfall multiplier", positive=True),), b"multiplier\n")

    def set_exponential_infiltration(self, *, f0, fd, conductivity):
        if not self.exponential:
            raise ValueError("Prepare exponential infiltration first")
        self._control(self._soil(f0, fd, conductivity), b"soil\n")

    def _rates(self, rain, infiltration):
        return (
            _plane(rain, self.shape, "rain", positive=True),
            _plane(infiltration, self.shape, "infiltration", positive=True),
        )

    def _stages(self, x, y):
        return _plane(x, self.x_faces, "stage_x"), _plane(y, self.y_faces, "stage_y")

    def _write(self, planes, command=b""):
        self._child.stdin.write(command)
        for plane in planes:
            self._child.stdin.write(memoryview(plane).cast("B"))
        self._child.stdin.flush()
        return self._receive()

    def _pressure_fields(self, command, names, inputs=()):
        if not self.settings.get("surface_pressure_actions"):
            raise RuntimeError("Requires the direct pressure worker and implicit_gravity=True")
        count = int(np.prod(self.shape)) * len(names)
        raw = self._write(inputs, (command + "\n").encode("ascii"))
        values = np.frombuffer(raw, dtype="<f8")
        if len(values) != count + int(bool(inputs)):
            raise RuntimeError("Incomplete pressure reply")
        fields = values[:count].reshape((len(names), *self.shape))
        result = dict(zip(names, fields, strict=True))
        if inputs:
            result["residual_fraction"] = float(values[-1])
        return result

    def pressure_system(self):
        """Inspect the last projected step. This downloads five full planes."""
        return self._pressure_fields("pressure_system", ("east", "north", "inverse", "rhs", "delta"))

    def pressure_jvp(self, *, rhs=0., east=0., north=0.):
        """Differentiate A delta = rhs on the accepted pressure graph.

        Supply directional changes to the assembled RHS and positive edge
        weights. Absent edges stay absent. This excludes the hydraulic
        assembly, advection, switches and clock. Returns delta and the
        true linear residual as a fraction of the convergence tolerance.
        """
        inputs = (_plane(rhs, self.shape, "rhs"), _plane(east, self.shape, "east"),
                  _plane(north, self.shape, "north"))
        return self._pressure_fields("pressure_jvp", ("delta",), inputs)

    def pressure_vjp(self, delta):
        """Pull an increment cotangent back to the assembled RHS and weights."""
        inputs = (_plane(delta, self.shape, "delta"),)
        return self._pressure_fields("pressure_vjp", ("rhs", "east", "north"), inputs)

    def set_source_rates(self, *, rain, infiltration):
        self._write(self._rates(rain, infiltration), b"sources\n")

    def set_stages(self, *, stage_x, stage_y):
        self._write(self._stages(stage_x, stage_y), b"stages\n")

    def run(self, duration, *, max_steps=10_000_000, statistics=False, record_clock=False):
        """Advance by duration. Volumes include prior accepted intervals.

        With record_clock, return statistics and an (accepted steps, 2)
        array of physical start times and exact accepted step lengths.
        Rejected trials never appear in this schedule.
        """
        duration = float(duration)
        max_steps = operator.index(max_steps)
        if not np.isfinite(duration) or duration <= 0 or not 0 < max_steps <= 0xFFFFFFFF:
            raise ValueError("invalid duration or step limit")
        if record_clock:
            values = np.frombuffer(self._call(f"clock {duration} {max_steps}"), dtype="<f8")
            size = self._statistics_size
            if values.size < size or values.size != size + 2 * int(values[3]):
                raise RuntimeError("incomplete surface step history")
            report = self._report(values[:size], True)
            report["schedule"] = values[size:].reshape(-1, 2)
            return report
        statistics = statistics or self._statistics_size > 86
        command = "run_stats" if statistics else "run"
        values = self._values(f"{command} {duration} {max_steps}", self._statistics_size if statistics else 20)
        return self._report(values, statistics)

    def _derivative_layout(self):
        if not self.settings.get("surface_hydraulic_actions"):
            raise RuntimeError("Prepare a dense plan with linearize=True")
        ny, nx = self.shape
        n = nx * ny
        fx, fy = (nx + 1) * ny, nx * (ny + 1)
        cells = ("depth", "hu", "hv", "soil", "bed", "manning", "rain", "infil",
                 "multiplier", "f0", "fd", "conductivity")
        layout = {name: slice(i*n, (i+1)*n) for i, name in enumerate(cells)}
        at = 12*n
        for name, size in (("stages_x", fx), ("stages_y", fy), ("rain_rates", self.rain_count),
                           ("levels_x", self.stage_counts["x"]), ("levels_y", self.stage_counts["y"]),
                           ("flux_x", fx), ("flux_y", fy), ("volume_x", fx), ("volume_y", fy)):
            if size:
                layout[name] = slice(at, at+size)
            at += size
        if not self.exponential:
            for name in ("f0", "fd", "conductivity"):
                del layout[name]
        if not self.rain_count:
            del layout["multiplier"]
        for axis, count in self.stage_counts.items():
            if count:
                del layout["stages_" + axis]
        if self.link_count:
            for name in (*self.structure_controls, "structure_volume", "structure_discharge"):
                layout[name] = slice(at, at+self.link_count)
                at += self.link_count
        return layout, at

    def set_direction(self, direction):
        """Reset the resident tangent and upload active input directions."""
        layout, size = self._derivative_layout()
        planes = {}
        for name, values in direction.items():
            if (name not in layout or name.startswith("flux_")
                    or name in ("structure_volume", "structure_discharge")):
                raise ValueError(f"Unsupported hydraulic direction {name!r}")
            a = np.asarray(values)
            if a.dtype.kind not in "fiu" or a.size != layout[name].stop-layout[name].start or not np.isfinite(a).all():
                raise ValueError(f"Invalid direction for {name}")
            planes[layout[name].start] = np.ascontiguousarray(a, dtype="<f8").ravel()
        if self.settings.get("surface_direction_ranges"):
            # Merge adjacent ranges without joining the host arrays. The
            # worker clears unspecified planes on device between tangents.
            ranges = []
            parts = []
            for start, plane in sorted(planes.items()):
                if ranges and start == ranges[-2]+ranges[-1]:
                    ranges[-1] += plane.size
                else:
                    ranges.extend((start, plane.size))
                parts.append(plane)
            command = "direction_ranges" + "".join(f" {n}" for n in ranges)
            self._write(parts, (command + "\n").encode("ascii"))
        else:
            data = np.zeros(size, dtype="<f8")
            for start, plane in planes.items():
                data[start:start+plane.size] = plane
            self._write((data,), b"direction\n")

    def begin_reverse(self):
        """Clear all cotangent planes on the device."""
        self._derivative_layout()
        self._call("reverse_init")

    def _seeds(self, observations):
        """Coalesce repeated gauges at the same accepted time."""
        layout, _ = self._derivative_layout()
        nodes, weights = [], []
        for name, ids, seed in observations:
            if name not in layout or name not in (
                "depth", "hu", "hv", "soil", "bed", "flux_x", "flux_y", "volume_x", "volume_y",
                "structure_volume", "structure_discharge",
            ):
                raise ValueError(f"Unsupported observation {name!r}")
            sl = layout[name]
            i = np.asarray(ids)
            w = np.asarray(seed)
            if (i.ndim != 1 or i.dtype.kind not in "iu" or not i.size or i.min() < 0
                    or i.max() >= sl.stop-sl.start or w.shape != i.shape or w.dtype.kind not in "fiu"
                    or not np.isfinite(w).all()):
                raise ValueError("Invalid hydraulic observation seed")
            nodes.append(i.astype(np.int64)+sl.start)
            weights.append(w)
        unique, group = np.unique(np.concatenate(nodes), return_inverse=True)
        totals = np.bincount(group, weights=np.concatenate(weights))
        return np.column_stack((unique, totals)).astype("<f8", copy=False)

    def seed_reverse(self, observations):
        """Accumulate sparse output cotangents at one time."""
        pairs = self._seeds(observations)
        self._write((pairs,), f"reverse_seed {len(pairs)}\n".encode("ascii"))

    def reverse_steps(self, saved, schedule, *, first=0, checkpoints=0, observations=()):
        """Reverse accepted steps from first onward, using a bounded checkpoint tree."""
        if saved.plan is not self or not saved.release.alive:
            raise ValueError("Inventory checkpoint belongs to another plan")
        clock = np.ascontiguousarray(schedule, dtype="<f8")
        first = operator.index(first)
        budget = operator.index(checkpoints)
        if (clock.ndim != 2 or clock.shape[1] != 2 or len(clock) > 16_777_216
                or not 0 <= first < len(clock) or not 0 <= budget <= 32):
            raise ValueError("Expected a valid reverse segment and checkpoint count")
        args = f"{saved.slot} {len(clock)} {first} {budget}"
        if observations:
            # Step numbers identify endpoints on the input schedule. Weight
            # pairs for a given step are unique and sorted by storage offset.
            previous = first
            parts = []
            for stop, rows in observations:
                stop = operator.index(stop)
                if not previous < stop <= len(clock):
                    raise ValueError("Expected increasing observation step numbers")
                pairs = self._seeds(rows)
                parts.append(np.column_stack((np.full(len(pairs), stop, dtype="<f8"), pairs)))
                previous = stop
            total = sum(len(part) for part in parts)
            if not 0 < total <= self.settings.get("surface_reverse_seeds", 0):
                raise ValueError("Too many seeds for the resident hydraulic tape")
            command = f"reverse_observed {args} {total}\n"
            raw = self._write((clock, *parts), command.encode("ascii"))
        else:
            raw = self._write((clock,), f"reverse {args}\n".encode("ascii"))
        replayed, block_size, allocated_bytes = np.frombuffer(raw, dtype="<f8")
        return dict(replayed=int(replayed), block_size=int(block_size), allocated_bytes=int(allocated_bytes))

    def gradient(self, name):
        """Read just one input cotangent from the resident reverse pass."""
        layout, _ = self._derivative_layout()
        if (name not in layout or name.startswith("flux_")
                    or name in ("structure_volume", "structure_discharge")):
            raise ValueError(f"Unsupported hydraulic gradient {name!r}")
        sl = layout[name]
        values = np.empty(sl.stop-sl.start, dtype="<f8")
        return self._call(f"gradient {sl.start} {len(values)}", out=values)

    def replay_steps(self, schedule, *, tangent=False, retain=False):
        """Advance on accepted (start, dt) pairs, with the regular physical guards.

        The caller must restore a device checkpoint after a failed interval.
        A successful replay leaves the plan ready for adaptive stepping.
        """
        if tangent:
            self._derivative_layout()
        command = "linear_replay" if tangent else "replay"
        if retain:
            if tangent or not self.settings.get("surface_record_replay"):
                raise ValueError("Retaining fixed states requires a prepared linearized forward replay")
            command = "record_replay"
        limit = self.settings.get("surface_replay_steps", 0)
        if not limit:
            raise RuntimeError("Update the Vulkan worker for accepted-step replay")
        clock = np.asarray(schedule)
        if (clock.ndim != 2 or clock.shape[1] != 2 or not len(clock)
                or clock.dtype.kind not in "fiu"):
            raise ValueError("Expected a nonempty (steps, 2) real schedule")
        clock = np.ascontiguousarray(clock, dtype="<f8")
        starts, lengths = clock.T
        ends = starts + lengths
        if (not np.isfinite(clock).all() or not np.isfinite(ends).all()
                or starts[0] < 0 or np.any(ends <= starts)
                or not np.array_equal(ends[:-1], starts[1:])):
            raise ValueError("Replay requires contiguous, finite, positive steps")
        totals = None
        for offset in range(0, len(clock), limit):
            block = clock[offset:offset+limit]
            try:
                raw = self._write((block,), f"{command} {len(block)}\n".encode("ascii"))
            except RuntimeError as error:
                if str(error) == "surface replay exceeds midpoint CFL limit":
                    raise ReplayCFLViolation(str(error)) from error
                raise
            values = np.frombuffer(raw, dtype="<f8")
            if (len(values) != self._statistics_size or values[3] != len(block) or values[6] != 0.
                    or values[2] != ends[offset+len(block)-1]):
                raise RuntimeError("Incomplete surface replay")
            if totals is None:
                totals = values.copy()
            else:
                # Water and boundary volumes are cumulative. Only timing and
                # duration statistics reset at each bounded worker block.
                totals[3] += values[3]
                totals[4] = min(totals[4], values[4])
                totals[5] = max(totals[5], values[5])
                totals[7:16] = values[7:16]
                totals[16:19] += values[16:19]
                totals[19] = totals[19]+values[19] if min(totals[19], values[19]) >= 0 else -1.
                totals[20] = values[20]
                totals[21:90] += values[21:90]
                if self._statistics_size > 86:
                    totals[90] = max(totals[90], values[90])
                    totals[91:93] += values[91:93]
                    totals[93] = max(totals[93], values[93])
                    totals[94:] += values[94:]
        totals[1] = ends[-1]-starts[0]
        totals[2] = ends[-1]
        return self._report(totals, True)

    def step(self, cap):
        """Advance exactly one accepted step, retrying any failed CFL proposals."""
        cap = float(cap)
        if not np.isfinite(cap) or cap <= 0:
            raise ValueError("expected a finite positive step limit")
        return self._report(self._values(f"step {cap}", self._statistics_size), True)

    @staticmethod
    def _report(values, statistics):
        result = dict(
            elapsed=values[1],
            time_s=values[2],
            steps=int(values[3]),
            total_steps=int(values[9]),
            minimum_dt=values[4],
            maximum_dt=values[5],
            rejected_cfl_trials=int(values[6]),
            water_m3=values[11],
            infiltration_m3=values[12],
            rain_m3=values[13],
            boundary_inflow_m3=values[7],
            boundary_outflow_m3=values[8],
            boundary_net_m3=values[14],
            balance_error_m3=values[15],
            solve_s=values[16],
            balance_check_s=values[17],
            batches=int(values[18]),
            gpu_s=values[19] if values[19] >= 0 else None,
        )

        if statistics:
            result.update(
                next_dt=values[20],
                dt_rms_s=np.sqrt(values[21] / result["steps"]),
                dt_histogram=np.asarray(values[22:86], dtype=np.int64),
            )
        if len(values) == 96:
            result.update(pressure_steps=int(values[86]), pressure_iterations=int(values[87]),
                          pressure_chebyshev_sweeps=int(values[88]), pressure_retries=int(values[89]),
                          pressure_residual_fraction=values[90], local_steps=int(values[91]),
                          local_substeps=10 * int(values[91]), local_cell_steps=int(values[92]),
                          local_peak_cells=int(values[93]), packed_pressure_solves=int(values[94]),
                          packed_pressure_rows=int(values[95]))
        return result

    def _fields(self, first, count):
        out = np.empty((count, *self.shape), dtype="<f8")
        return self._call(f"fields {first} {count}", out=out)

    def gauges(self, requests, *, tangent=False):
        """Gather accepted cell and face values in request order.

        Pass (name, flat indices) pairs. Cell fields are depth, hu, hv,
        peak, soil, rain_sum, inflow, outflow and bed. Face fields are flux_x,
        flux_y, volume_x and volume_y. Fluxes are signed per unit width.
        """
        ny, nx = self.shape
        n = ny * nx
        fx, fy = ny * (nx + 1), nx * (ny + 1)
        planes = ("depth", "hu", "hv", "peak", "soil", "rain_sum", "inflow", "outflow")
        layout = {name: (i * n, n) for i, name in enumerate(planes)}
        for base, prefix in ((8 * n, "flux"), (8 * n + fx + fy, "volume")):
            layout[prefix + "_x"] = base, fx
            layout[prefix + "_y"] = base + fx, fy
        if self.link_count:
            first = 8*n + 2*(fx+fy)
            layout["structure_volume"] = first, self.link_count
            layout["structure_discharge"] = first+self.link_count, self.link_count
        if self.settings.get("surface_bed_gauges"):
            layout["bed"] = 8*n + 2*(fx+fy+self.link_count), n
        if tangent:
            fields, _ = self._derivative_layout()
            layout = {name: (sl.start, sl.stop-sl.start) for name, sl in fields.items() if name in layout}
        addresses = []
        for field, nodes in requests:
            if field == "bed" and field not in layout:
                raise RuntimeError("Update GPU Execution to sample the current bed elevation")
            if field not in layout:
                raise ValueError(f"unknown gauge field {field!r}")
            start, count = layout[field]
            indices = np.atleast_1d(nodes)
            if (indices.ndim != 1 or indices.dtype.kind not in "iu" or not indices.size
                    or indices.min() < 0 or indices.max() >= count):
                raise ValueError(f"invalid {field} gauge indices")
            addresses.extend((indices.astype(np.int64) + start).tolist())
        if not addresses:
            raise ValueError("expected at least one gauge")
        out = np.empty(len(addresses), dtype="<f8")
        cmd = "linear_gauges " if tangent else "gauges "
        return self._call(cmd + " ".join(map(str, addresses)), out=out)

    def structure_records(self):
        """Return cumulative opening and pump ledgers and the native pump switches."""
        count, pumps = self.link_count, self.pump_count
        raw = self._call("structure_records", out=np.empty(7*count+9*pumps, dtype="<f8"))
        end = 7*count+8*pumps
        return (raw[:7*count].reshape(count, 7), raw[7*count:end].reshape(pumps, 8),
                raw[end:].astype(np.int32))

    def set_structure_controls(self, controls):
        """Replace the twelve continuous opening fields on a dense derivative plan.

        Endpoints, type and check valves remain fixed. Supply each absolute
        value in input order, including unused fields of mixed networks.
        """
        if not self.link_count or not self.settings.get("surface_opening_actions"):
            raise RuntimeError("Prepare a linearized plan with passive links")
        if set(controls) != set(self.structure_controls):
            raise ValueError("Expected all opening control fields")
        columns = [_plane(controls[name], (self.link_count,), name) for name in self.structure_controls]
        self._control((np.column_stack(columns),), b"opening_controls\n")

    def set_pump_enabled(self, flags):
        values = np.asarray(flags)
        if values.shape != (self.pump_count,) or not np.isin(values, [0, 1]).all():
            raise ValueError("Expected one binary flag per pump")
        self._control((np.ascontiguousarray(values, dtype="<f8"),), b"pump_enabled\n")

    def get_state_and_peak(self):
        """Fetch state and peak depth in one transfer.

        Returns writable snapshots in (ny, nx, 3) and (ny, nx) order.
        The state is a strided view of the worker's planar output.
        """
        data = self._fields(0, 4)
        return data[:3].transpose(1, 2, 0), data[3]

    def get_water_depth(self):
        return self._fields(0, 1)[0]

    def get_infiltration_depth(self):
        return self._fields(4, 1)[0]

    def get_water_ledger(self):
        """Return the four per-cell restart ledgers in one readback."""
        soil, rain, incoming, outgoing = self._fields(4, 4)
        return dict(soil=soil, rain_sum=rain, inflow=incoming, outflow=outgoing)

    def get_conservative_state(self):
        return self._fields(0, 3).transpose(1, 2, 0).copy()

    def get_max_water_depth(self):
        return self._fields(3, 1)[0]

    def get_cumulative_depths(self):
        """Return the infiltration, rain and signed net boundary depths."""
        soil, rain, inflow, outflow = self._fields(4, 4)
        return np.stack((soil, rain, (inflow - outflow) / self._area))

    def get_boundary_volumes(self):
        """Per-cell cumulative gross inflow and outflow in cubic metres."""
        return self._fields(6, 2)

    def _faces(self, command):
        cut = self.x_faces[0] * self.x_faces[1]
        values = np.empty(cut + self.y_faces[0] * self.y_faces[1], dtype="<f8")
        self._call(command, out=values)
        return dict(qx=values[:cut].reshape(self.x_faces), qy=values[cut:].reshape(self.y_faces))

    def get_face_discharge(self):
        """Last accepted signed unit-width discharges in m²/s."""
        return self._faces("discharge")

    def get_cumulative_face_volumes(self):
        """Signed volumes in m³ integrated across each face since setup."""
        return self._faces("volume")
