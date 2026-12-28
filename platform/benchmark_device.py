# SPDX-License-Identifier: AGPL-3.0-only
"""Match physical GPUs across separated Warp and Vulkan benchmark processes."""
from hashlib import sha256
import socket


def adapter_key(wp, device):
    """Match Warp's domain:bus:device to Vulkan's domain:bus:device.function."""
    if device.startswith("cuda:"):
        address = wp.get_device(device).pci_bus_id
    else:
        address = next(d["pci_bus_id"] for d in wp.list_vulkan()
                       if d["selector"] == device and not d["software"])
    if not address:
        return None
    pci = [int(part, 16) for part in address.split(".")[0].split(":")]
    return dict(host=sha256(socket.gethostname().encode()).hexdigest(), pci=pci)
