import weakref

import pytest
import torch

from denoising_diffusion_pytorch import GaussianDiffusion


class Denoiser(torch.nn.Module):
    channels = out_dim = 3
    self_condition = False

    def forward(self, x, t, x_self_cond):
        return torch.zeros_like(x)


@pytest.mark.parametrize('steps', [8, 4])
def test_sample_without_history(steps):
    model = Denoiser()
    diffusion = GaussianDiffusion(model, image_size = 8, timesteps = 8, sampling_timesteps = steps)

    previous = None

    def check_released(module, args):
        nonlocal previous
        if previous is not None:
            assert previous() is None
        previous = weakref.ref(args[0])

    with torch.random.fork_rng(devices = []), model.register_forward_pre_hook(check_released):
        final = diffusion.sample(batch_size = 2)

    history = diffusion.sample(batch_size = 2, return_all_timesteps = True)
    assert history.shape == (2, steps + 1, 3, 8, 8)
    assert torch.equal(final, history[:, -1])
