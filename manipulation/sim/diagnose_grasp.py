"""Replay episode-350 paired cases with physics-rate grasp telemetry."""
import csv
import json
from pathlib import Path

import mujoco
import numpy as np
from stable_baselines3 import PPO
from sim.residual_act_ppo_env import ResidualACTPPOEnv

def main():
    root = Path("checkpoints/residual_ppo_act_color_rgb_fresh_400ep")
    cfg = json.loads((root / "training_config.json").read_text())
    policy = PPO.load(root / "residual_episode_000350.zip", device="cpu")
    env = ResidualACTPPOEnv(checkpoint=cfg["act_checkpoint"], act_device="cuda")
    out = Path("outputs/evaluations/grasp_trace_350")
    out.mkdir(parents=True, exist_ok=True)
    try:
        for seed, color in [(20261215, "blue"), (20261217, "blue")]:
            for name in ["residual", "act"]:
                obs, _ = env.reset(seed=seed, options={"color": color})
                with (out / f"{seed}_{name}.csv").open("w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow("time act closed bias left_N right_N table_N gap cube_x cube_y cube_z mid_x mid_y mid_z proxy_x proxy_y proxy_z site_x site_y site_z arm_residual act_joints".split())
                    original = env._contact_state
                    def record():
                        original()
                        d, m = env.data, env.model
                        forces = np.zeros(3)
                        for i, c in enumerate(d.contact):
                            if env.cube_geom_id not in (c.geom1, c.geom2):
                                continue
                            other = m.geom(int(c.geom2 if c.geom1 == env.cube_geom_id else c.geom1)).name
                            for k, key in enumerate(("left_pad","right_pad","table_top")):
                                if key in other:
                                    force = np.zeros(6)
                                    mujoco.mj_contactForce(m,d,i,force)
                                    forces[k] += force[0]
                        l,r = [np.mean([d.geom(f"gripper_{s}_pad{j}").xpos for j in (1,2)],axis=0) for s in ("left","right")]
                        writer.writerow([d.time,int(env.base_gripper_closed),env.gripper_state,action[6],*forces,np.linalg.norm(l-r),*d.geom_xpos[env.cube_geom_id],*((l+r)/2),*env._pinch_position(),*d.site("gripper_pinch").xpos,action[:6].tolist(),env.last_base_action[:6].tolist()])
                    env._contact_state = record
                    try:
                        for _ in range(env.max_episode_steps):
                            action = policy.predict(obs,deterministic=True)[0] if name=="residual" else np.zeros(7)
                            obs,_,done,timeout,info = env.step(action)
                            if done or timeout:
                                break
                    finally:
                        env._contact_state = original
                print(seed,name,info["success"],flush=True)
    finally:
        env.close()

if __name__ == "__main__":
    main()
