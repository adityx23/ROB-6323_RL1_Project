"""CPU unit tests for rollout.py bookkeeping (returns, GAE, transitions) against hand-computed values."""
import numpy as np

from rollout import Batch, discounted_returns, gae, transitions


def toy():
    # world 0: 3 decisions, success on the last; world 1: 2 decisions, timeout (no stack). Rows interleaved.
    world = np.array([0, 1, 0, 1, 0]); t = np.array([0, 0, 1, 1, 2])
    reward = np.array([0, 0, 0, 0, 1], np.float32); done = np.array([0, 0, 0, 1, 1], bool)
    z = np.zeros((5, 1))
    return Batch(world=world, t=t, front=z, wrist=z, state=z, prompt=[""] * 5, feat=z, x0=z, reward=reward,
                 done=done, ep_success=np.array([1, 0], bool), ep_stacked=np.array([1, 0], bool),
                 ep_length=np.array([75, 50]))


def test_returns():
    G = discounted_returns(toy(), 0.9)
    np.testing.assert_allclose(G, [0.81, 0, 0.9, 0, 1.0], atol=1e-6)


def test_gae_matches_mc_when_lambda1_v0():
    b = toy()
    adv, ret = gae(b, np.zeros(5, np.float32), 0.9, 1.0)
    np.testing.assert_allclose(adv, discounted_returns(b, 0.9), atol=1e-6)


def test_gae_one_step():
    b = toy()
    v = np.array([0.5, 0.2, 0.6, 0.3, 0.7], np.float32)
    adv, ret = gae(b, v, 0.9, 0.0)  # lambda 0: delta_t = r + g V(next) - V
    exp = [0 + 0.9 * 0.6 - 0.5, 0 + 0.9 * 0.3 - 0.2, 0 + 0.9 * 0.7 - 0.6, 0 - 0.3, 1 - 0.7]
    np.testing.assert_allclose(adv, exp, atol=1e-6)
    np.testing.assert_allclose(ret, adv + v, atol=1e-6)


def test_gae_timeout_bootstrap():
    b = toy()
    v = np.array([0.5, 0.2, 0.6, 0.3, 0.7], np.float32)
    _, _, trunc = transitions(b)
    adv, _ = gae(b, v, 0.9, 0.0, trunc=trunc)
    np.testing.assert_allclose(adv[3], 0 + 0.9 * 0.3 - 0.3, atol=1e-6)  # timeout: bootstrap V(last), not 0
    np.testing.assert_allclose(adv[4], 1 - 0.7, atol=1e-6)              # stack: terminal


def test_transitions():
    nxt, term, trunc = transitions(toy())
    np.testing.assert_array_equal(nxt, [2, 3, 4, 3, 4])
    np.testing.assert_array_equal(term, [0, 0, 0, 0, 1])   # world 0 ended in a stack
    np.testing.assert_array_equal(trunc, [0, 0, 0, 1, 0])  # world 1 timed out: bootstrap, not terminal


if __name__ == "__main__":
    for f in (test_returns, test_gae_matches_mc_when_lambda1_v0, test_gae_one_step, test_gae_timeout_bootstrap,
              test_transitions):
        f(); print("ok", f.__name__)
