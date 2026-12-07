"""Serve a bc_train.py run (ACT or Diffusion Policy) over openpi's websocket protocol, for diverse/eval_colored.py.

    python bc_serve.py RUN_DIR [port]

Input per request (one world): observation/front, observation/wrist (128x128 uint8), observation/state (19), prompt.
Returns {"actions": (rows, 7)} absolute joint targets: ACT its 30-row chunk, DP the 8 rows from the current step
(the eval executes the first 5).
"""

import functools
import json
import os
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, os.environ["LAIR_OPENPI"] + "/src")
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import websockets.asyncio.server as _wss  # noqa: E402
from openpi.serving import websocket_policy_server  # noqa: E402

from bc_train import IMAGES, color_table, prompt_vec  # noqa: E402

_wss.serve = functools.partial(_wss.serve, ping_interval=None, ping_timeout=None)  # no keepalive drop
CLIENT = {"observation.images.front": "observation/front", "observation.images.wrist": "observation/wrist"}


class BCServer:
    def __init__(self, run_dir: str):
        run = pathlib.Path(run_dir)
        self.meta = json.load(open(run / "meta.json"))
        self.kind = self.meta["policy"]
        if self.kind == "act":
            from lerobot.common.policies.act.modeling_act import ACTPolicy as P
        else:
            from lerobot.common.policies.diffusion.modeling_diffusion import DiffusionPolicy as P
        self.policy = P.from_pretrained(run / "policy").cuda().eval()
        self.table = color_table()
        self.metadata = {"policy": self.kind, "run": str(run)}
        print(f"serving {self.kind} from {run}", flush=True)

    @torch.no_grad()
    def infer(self, obs: dict) -> dict:
        p = self.policy
        state = np.asarray(obs["observation/state"], np.float32)
        b = {dst: torch.from_numpy(np.ascontiguousarray(obs[src])).cuda().permute(2, 0, 1).float()[None] / 255.0
             for dst, src in CLIENT.items()}
        b["observation.state"] = torch.as_tensor(state).cuda()[None]
        b["observation.environment_state"] = torch.from_numpy(prompt_vec(str(obs["prompt"]), self.table)).cuda()[None]
        if self.kind == "act":
            b = p.normalize_inputs(b)
            b["observation.images"] = [b[k] for k in p.config.image_features]
            actions = p.model(b)[0]
        else:  # n_obs_steps = 1: time axis of length 1
            b = p.normalize_inputs({k: v[:, None] for k, v in b.items()})
            b["observation.images"] = torch.stack([b[k] for k in p.config.image_features], dim=-4)
            actions = p.diffusion.generate_actions(b)
        actions = p.unnormalize_outputs({"action": actions})["action"][0].float().cpu().numpy()
        actions[:, :6] += state[:6]  # trained on arm deltas from the current joints
        return {"actions": actions}

    def reset(self):
        pass


if __name__ == "__main__":
    srv = BCServer(sys.argv[1])
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 8000
    websocket_policy_server.WebsocketPolicyServer(srv, host="0.0.0.0", port=port, metadata=srv.metadata).serve_forever()
