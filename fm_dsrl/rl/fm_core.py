import math
import torch
import torch.nn as nn
import torch.nn.functional as F

HORIZON = 30
ACTION_DIM = 7
STATE_DIM = 19
GOAL_DIM = 18
DIM = 192


class ImageEncoder(nn.Module):

    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 5, 2, 2),
            nn.GroupNorm(8, 32),
            nn.SiLU(),

            nn.Conv2d(32, 64, 3, 2, 1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),

            nn.Conv2d(64, 96, 3, 2, 1),
            nn.GroupNorm(8, 96),
            nn.SiLU(),

            nn.Conv2d(96, 128, 3, 2, 1),
            nn.GroupNorm(8, 128),
            nn.SiLU(),

            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Conv2d(128, DIM, 1)
        )

    def forward(self, images):
        x = self.net(images)
        return x.flatten(2).transpose(1, 2)


class FlowPolicy(nn.Module):

    def __init__(self):
        super().__init__()

        self.vision = ImageEncoder()

        self.state_goal = nn.Sequential(
            nn.Linear(STATE_DIM + GOAL_DIM, DIM),
            nn.SiLU(),
            nn.Linear(DIM, DIM)
        )

        self.action_embed = nn.Linear(ACTION_DIM, DIM)

        self.time_embed = nn.Sequential(
            nn.Linear(3, DIM),
            nn.SiLU(),
            nn.Linear(DIM, DIM)
        )

        # 32 camera tokens, one condition token,
        # and 30 action tokens.
        self.pos = nn.Parameter(
            torch.randn(1, 33 + HORIZON, DIM) * 0.02
        )

        layer = nn.TransformerEncoderLayer(
            d_model=DIM,
            nhead=6,
            dim_feedforward=768,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers=4,
            enable_nested_tensor=False
        )

        self.output = nn.Sequential(
            nn.LayerNorm(DIM),
            nn.Linear(DIM, ACTION_DIM)
        )

    def encode(self, images, state, goal):
        # Images are uint8 with shape B,2,3,128,128.
        # State is normalized by the training data pipeline.
        batch = images.shape[0]

        images = images.float() / 255.0
        images = images.reshape(-1, 3, 128, 128)

        visual = self.vision(images)
        visual = visual.reshape(batch, 32, DIM)

        condition = self.state_goal(
            torch.cat([state, goal], dim=-1)
        )

        return torch.cat(
            [visual, condition.unsqueeze(1)],
            dim=1
        )

    def velocity(self, context, actions, t):
        t = t.reshape(-1, 1)

        time_features = torch.cat([
            t,
            torch.sin(math.pi * t),
            torch.cos(math.pi * t)
        ], dim=-1)

        time_token = self.time_embed(time_features)
        action_tokens = self.action_embed(actions)

        action_tokens = (
            action_tokens + time_token.unsqueeze(1)
        )

        tokens = torch.cat(
            [context, action_tokens], dim=1
        )

        tokens = self.transformer(tokens + self.pos)

        return self.output(tokens[:, -HORIZON:])

    def loss(self, images, state, goal, actions):
        # Actions are normalized training targets.
        context = self.encode(images, state, goal)

        batch = actions.shape[0]

        noise = torch.randn_like(actions)

        t = torch.rand(
            batch, 1, 1,
            device=actions.device
        )

        noisy_actions = (
            (1 - t) * noise + t * actions
        )

        target_velocity = actions - noise

        predicted_velocity = self.velocity(
            context,
            noisy_actions,
            t
        )

        return F.mse_loss(
            predicted_velocity,
            target_velocity
        )

    @torch.no_grad()
    def sample(self, context, noise=None, steps=10):
        # Explicit noise input enables future RL steering.
        if steps < 1:
            raise ValueError("steps must be positive")

        batch = context.shape[0]

        if noise is None:
            noise = torch.randn(
                batch,
                HORIZON,
                ACTION_DIM,
                device=context.device
            )

        x = noise
        dt = 1.0 / steps

        for i in range(steps):
            t = torch.full(
                (batch, 1),
                i * dt,
                device=context.device
            )

            x = x + dt * self.velocity(context, x, t)

        # Output remains in normalized action space.
        return x


if __name__ == "__main__":

    torch.set_num_threads(2)
    torch.manual_seed(42)

    model = FlowPolicy()

    params = sum(p.numel() for p in model.parameters())

    print(f"Model parameters: {params:,}")

    images = torch.randint(
        0, 256,
        (2, 2, 3, 128, 128),
        dtype=torch.uint8
    )

    state = torch.randn(2, STATE_DIM)
    goal = torch.zeros(2, GOAL_DIM)

    goal[:, 0] = 1
    goal[:, 10] = 1

    actions = torch.randn(2, HORIZON, ACTION_DIM)

    loss = model.loss(images, state, goal, actions)

    assert torch.isfinite(loss)

    loss.backward()

    print("Training loss:", loss.item())
    print("Backward pass successful")

    model.eval()

    with torch.no_grad():
        context = model.encode(images, state, goal)

        noise = torch.randn(2, HORIZON, ACTION_DIM)

        output = model.sample(context, noise)

        assert output.shape == (2, HORIZON, ACTION_DIM)
        assert torch.isfinite(output).all()

        repeat = model.sample(context, noise)
        assert torch.allclose(output, repeat)

    print("Action shape:", output.shape)
    print("Fixed-noise sampling test passed")
    print("MODEL TEST PASSED")
