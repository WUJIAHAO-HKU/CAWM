"""Dataset and evaluation boundary for local, own-data DP preparation."""
from diffusion_policy.env_runner.base_image_runner import BaseImageRunner


class HeldEvaluationRunner(BaseImageRunner):
    """The requested local setup does not launch assembly simulator jobs."""

    def run(self, policy):
        return {}

    def close(self):
        pass
