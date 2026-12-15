def can_run_kernel(t):
    return t.device.type != "cpu"
