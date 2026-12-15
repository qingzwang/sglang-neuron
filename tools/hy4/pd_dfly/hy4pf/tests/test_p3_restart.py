"""A restarted decode's re-registration (new NIXL agent names, same endpoint and ranks) drops the old instance's
peer state on the prefill (serve/handoff.drop_stale_peers); other peers and a repeat registration are untouched."""
import os
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from serve import handoff as H  # noqa: E402


class Agent:
    def __init__(self, fail=False):
        self.released, self.removed, self.fail = [], [], fail

    def release_dlist_handle(self, h):
        if self.fail:
            raise RuntimeError("gone")
        self.released.append(h)

    def remove_remote_agent(self, n):
        if self.fail:
            raise RuntimeError("invalidated")
        self.removed.append(n)


def info(name, rank, ep="172.31.37.223"):
    return types.SimpleNamespace(agent_name=name, decode_tp_rank=rank, endpoint=ep)


def mgr(fail=False):
    m = types.SimpleNamespace(agent=Agent(fail), kv_args=types.SimpleNamespace(engine_rank=5))
    m.decode_kv_args_table = {"old-1": info("old-1", 1), "old-5": info("old-5", 5), "other-1": info("other-1", 1, "10.0.0.9")}
    m.prep_handles = {"": "src", "old-1": "h1", "old-5": "h5", "other-1": "ho"}
    m.prep_handles_slice_dst = {"old-1:x": 1}
    m._prepared_state_plans = {"old-1": 2}
    return m


def test_restart_drops_only_the_old_instance_of_that_rank():
    m = mgr()
    assert H.stale_peers(m, info("new-1", 1)) == ["old-1"]
    H.drop_stale_peers(m, info("new-1", 1))
    assert set(m.decode_kv_args_table) == {"old-5", "other-1"}
    assert m.prep_handles == {"": "src", "old-5": "h5", "other-1": "ho"}
    assert not m.prep_handles_slice_dst and not m._prepared_state_plans
    assert m.agent.released == ["h1"] and m.agent.removed == ["old-1"]


def test_no_stale_peer_for_a_first_registration_or_a_repeat():
    m = mgr()
    assert H.stale_peers(m, info("new-9", 9)) == []
    assert H.stale_peers(m, info("old-1", 1)) == []


def test_nixl_errors_do_not_stop_the_cleanup():
    m = mgr(fail=True)
    H.drop_stale_peers(m, info("new-5", 5))
    assert "old-5" not in m.decode_kv_args_table and "old-5" not in m.prep_handles
