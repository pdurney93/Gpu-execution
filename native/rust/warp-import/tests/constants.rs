// SPDX-License-Identifier: AGPL-3.0-only
use warp_import::translate;

#[test]
fn do_not_freeze_mutable_or_unresolved_globals() {
    for globals in [
        "import math\nmath = user\nDT = math.sqrt(0.5)",
        "from custom import round\nDT = round(2.5)",
        "DT = 0.5\nif flag:\n    DT = 1.0",
        "N = 2\nif flag:\n    N = 4\nDT = 0.5 / N",
        "DT = 3.0 / 0",
        "import numpy as np\nnp = user\nDT = 2.0 * np.pi",
        "DT = callback(0.5)",
    ] {
        let src = format!("{globals}\n@wp.kernel\ndef step(y: wp.array[float]):\n    y[wp.tid()] = float(DT)\n");
        assert!(translate(&src, "step").is_err(), "{globals}");
    }
}
