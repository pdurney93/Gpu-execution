// SPDX-License-Identifier: AGPL-3.0-only
//! Optional measured scheduling. Samples are ordinary accepted steps, so
//! every trial still pays for the same CFL, pressure and budget checks.

#[derive(Clone, Copy, Default, PartialEq, Debug)]
#[repr(usize)]
pub enum Method {
    #[default]
    Compact,
    Implicit,
    Dense,
    Subcycled,
    SinglePacked,
    TwoRatePacked,
}

impl Method {
    pub fn pressure(self) -> bool {
        matches!(
            self,
            Self::Implicit | Self::SinglePacked | Self::TwoRatePacked
        )
    }

    pub fn two_rate(self) -> bool {
        matches!(self, Self::Subcycled | Self::TwoRatePacked)
    }
}

#[derive(Default)]
pub struct Survey {
    pub method: Method,
    incumbent: Method,
    best: Method,
    previous: f64,
    minimum: f64,
    wall: f64,
    simulated: f64,
    samples: usize,
    hold: usize,
    two: bool,
    explicit: Method,
}

impl Survey {
    // The hydraulic occupancy threshold always takes precedence. Explore
    // only methods for which all operators were prepared by FloodWarp.
    pub fn prepare(&mut self, wide: bool, two: bool, compact: bool) {
        if !wide {
            *self = Self::default();
            return;
        }
        let explicit = if compact {
            Method::Compact
        } else {
            Method::Dense
        };
        if self.minimum == 0. || self.explicit != explicit {
            *self = Self {
                method: if two {
                    Method::TwoRatePacked
                } else {
                    Method::SinglePacked
                },
                two,
                minimum: f64::INFINITY,
                explicit,
                ..Self::default()
            };
            self.incumbent = self.method;
        }
    }

    pub fn exploring(&self) -> bool {
        self.hold == 0
    }

    pub fn sample(&mut self, wall: f64, dt: f64) {
        self.sample_batch(wall, dt, 1);
    }

    /// Backends with resident loops report at a common hydraulic clock.
    pub fn sample_batch(&mut self, wall: f64, dt: f64, steps: usize) {
        if self.minimum == 0. {
            return;
        }
        self.wall += wall;
        self.simulated += dt;
        self.samples += steps;
        if !self.exploring() {
            self.hold = self.hold.saturating_sub(steps);
            // A sustained rise in measured cost includes extra pressure
            // iterations, shorter steps and any repeated CFL trials.
            if self.hold != 0 && self.samples < 12 {
                return;
            }
            let slower = self.wall > 1.5 * self.previous * self.simulated;
            self.reset();
            if !slower && self.hold != 0 {
                return;
            }
            self.hold = 0;
            self.minimum = f64::INFINITY;
            self.method = if self.two {
                Method::TwoRatePacked
            } else {
                Method::SinglePacked
            };
            return;
        }
        if self.samples < 2 {
            return;
        }
        let rate = self.wall / self.simulated;
        if self.method == self.incumbent {
            self.previous = rate;
        }
        if rate < self.minimum {
            self.minimum = rate;
            self.best = self.method;
        }
        self.reset();
        self.method = match self.method {
            Method::TwoRatePacked => Method::Subcycled,
            Method::Subcycled => Method::SinglePacked,
            Method::SinglePacked => self.explicit,
            _ => {
                // Twelve percent hysteresis keeps clock noise from moving
                // between methods with very similar end-to-end costs.
                if self.minimum < 0.88 * self.previous {
                    self.incumbent = self.best;
                    self.previous = self.minimum;
                }
                self.hold = 192;
                self.incumbent
            }
        };
    }

    fn reset(&mut self) {
        self.wall = 0.;
        self.simulated = 0.;
        self.samples = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn measured_cost_includes_achievable_step_and_has_hysteresis() {
        let mut survey = Survey::default();
        survey.prepare(true, true, false);
        for (wall, dt) in [(4., 8.), (2., 6.), (1., 1.), (0.5, 1.)] {
            survey.sample(wall, dt);
            survey.sample(wall, dt);
        }
        assert_eq!(survey.method, Method::Subcycled);
        for _ in 0..192 {
            survey.sample(2., 6.);
        }
        for (wall, dt) in [(2.5, 8.), (2., 6.), (1., 1.), (0.5, 1.)] {
            survey.sample(wall, dt);
            survey.sample(wall, dt);
        }
        assert_eq!(survey.method, Method::Subcycled);
        survey.prepare(false, true, true);
        assert_eq!(survey.method, Method::Compact);
    }
}
