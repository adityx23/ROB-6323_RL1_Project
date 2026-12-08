
import jax
import jax.numpy as jnp
import optax

def make_updates(a, actor, qnet, aopt, qopt, A=210):
    def sample_act(p, f, s, k):
        mu, ls = actor.apply(p, f, s)
        return jnp.clip(mu + jnp.exp(ls) * jax.random.normal(k, mu.shape), -3.0, 3.0), mu, ls

    def kl_prior(mu, ls):  # KL(N(mu, e^ls) || N(0, 1)) per dim, averaged
        return jnp.mean(0.5 * (jnp.exp(2 * ls) + mu ** 2 - 1.0) - ls, axis=-1)

    act_sample = jax.jit(lambda p, f, s, k: sample_act(p, f, s, k)[0])
    act_mean = jax.jit(lambda p, f, s: jnp.clip(actor.apply(p, f, s)[0], -3.0, 3.0))

    @jax.jit
    def update(ap_, qp, qt, aos, qos, batch, k, train_actor):
        f, s, act, r, term, f2, s2 = batch
        k1, k2 = jax.random.split(k)
        a2, _, _ = sample_act(ap_, f2, s2, k1)
        y = r + a.gamma * (1 - term) * qnet.apply(qt, f2, s2, a2).min(0)

        def qloss(p):
            return jnp.mean(jnp.square(qnet.apply(p, f, s, act) - y[None]))
        ql, g = jax.value_and_grad(qloss)(qp)
        upd, qos = qopt.update(g, qos, qp)
        qp = optax.apply_updates(qp, upd)

        def aloss(p):
            an, mu, ls = sample_act(p, f, s, k2)
            kl = kl_prior(mu, ls)
            return jnp.mean(a.beta_kl * A * kl - qnet.apply(qp, f, s, an).mean(0)), (kl.mean(), jnp.abs(mu).mean(),
                                                                                       jnp.exp(ls).mean())
        (al, (kl, mabs, std)), g = jax.value_and_grad(aloss, has_aux=True)(ap_)
        upd, aos2 = aopt.update(g, aos, ap_)
        ap2 = optax.apply_updates(ap_, upd)
        ap_ = jax.tree.map(lambda n_, o_: jnp.where(train_actor, n_, o_), ap2, ap_)
        aos = jax.tree.map(lambda n_, o_: jnp.where(train_actor, n_, o_), aos2, aos)
        qt = jax.tree.map(lambda t_, s_: (1 - a.tau) * t_ + a.tau * s_, qt, qp)
        q_mean = qnet.apply(qp, f, s, act).mean()
        return ap_, qp, qt, aos, qos, dict(q_loss=ql, actor_loss=al, kl=kl, mu_abs=mabs, std=std, q_mean=q_mean)

    return act_sample, update
