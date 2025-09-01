"""Main BFN methods"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import Tuple, Optional, Union
from torchtyping import TensorType as Tensor

from ..utils import exists, default

from ..utils.simplex_noise import rand_perlin_2d_octaves

class BFN_model(nn.Module):
    def __init__(
        self,
        dim: Union[Tuple[int], int],
        net: nn.Module,
        *,
        device_str: str = "cpu",
        dtype_str: str = "float32",
        eps: float = 1e-9,
        sigma_1: float = 0.002,
        t_min=1e-5,
        x_min=-1.0,
        x_max=1.0,
        noise="simplex",
    ):
        """
        Bayesian flow network for continuous data.

        Args:
            dim: The dimensions of the data e.g. (8,) for 8-dimensional
                vectors, or (3, 64, 64) for RGB images with 64x64 pixels.
            net: The network to use; mapping [B, D] x [B] -> [B, D]
            device_str: PyTorch device to use
            dtype_str: PyTorch dtype to use
            eps: stability parameter
        """
        super().__init__()
        self.device = device_str
        self.dtype = dtype_str
        self.dim = dim if isinstance(dim, Tuple) else (dim,)
        self.s = sigma_1
        self.sigma_1 = torch.tensor(sigma_1)
        dtype_eps = torch.finfo(self.dtype).eps
        self.eps = eps if eps < dtype_eps else dtype_eps
        self.t_min = t_min
        self.x_min = x_min
        self.x_max = x_max
        self.rho_0 = 1.0

        self.net = net.to(self.device, self.dtype)
        self.net.train()

        # Assert that the network has the right dimensions
        bs = 16
        test_batch = torch.randn((bs, *self.dim), device=self.device, dtype=self.dtype)
        test_time = torch.rand((bs,), device=self.device, dtype=self.dtype)
        # We use the presence of cond_dim as a way to identify conditional models
        if net.is_conditional_model:
            classes = torch.randint(0, net.cond_dim, (bs, 1), device=self.device)
        else:
            classes = None
        out = self.net(test_batch, test_time, classes)
        assert out.shape == (bs, *self.dim)

        if noise == "gauss":
            self.noise_fn = lambda x, time: torch.randn_like(x)
        else:
            self.noise_fn = lambda x, time: rand_perlin_2d_octaves(
                x.shape, res=(2, 2), octaves=6, persistence=0.8
            )

    def _pad_to_dim(self, a: Tensor["B"]) -> Tensor["B", "1*dim"]:  # noqa: F821
        return a.view(a.shape[0], *((1,) * len(self.dim)))

    def cosine(self, time):
        return 0.24 * torch.cos((time + self.s) * 0.5 * math.pi / (1 + self.s)).pow(4)

    def beta(self, time):
        f_t = self.cosine(time)
        return (1 - 2 * f_t + torch.sqrt(1 - 2 * f_t)) / (2 * f_t + 0.001)

    def get_mu_factor(self, time):
        return (self.beta(time)) / (self.beta(time) + self.rho_0)

    def get_gamma(self, time):
        return (self.beta(time)) / (self.beta(time) + self.rho_0)

    def get_std_factor(self, time):
        beta_i = self.beta(time)
        return beta_i.sqrt() / (beta_i + self.rho_0)

    def rho(self, time):
        return self.rho_0 + self.beta(time)

    @torch.no_grad()
    def bayesian_update_multi(self, x_A, x_pred, mu, times, step, rho):
        # time i-1
        time_i_1 = torch.tensor((times[step - 1],), device=x_A.device)
        time_i_1 = self._pad_to_dim(time_i_1)
        beta_i_1 = self.beta(time_i_1)

        # time i
        time_i = torch.tensor((times[step],), device=x_A.device)
        time_i = self._pad_to_dim(time_i)
        beta_i = self.beta(time_i)

        # alpha
        alpha_H = beta_i - beta_i_1

        mse = (x_A - x_pred).square()

        factor = torch.exp(-mse).to(x_A.device)
        alpha_A = alpha_H * factor
        time_factor = 1 - (1 / (1 + torch.exp(-30 * (time_i - 0.5))))

        noise = self.noise_fn(x_A, time_i).to(x_A.device)

        mu_update = (
            rho * mu
            + alpha_H * x_pred
            + alpha_A * x_A * time_factor
            + alpha_H.sqrt() * noise
        ) / (rho + alpha_H + alpha_A * time_factor)
        rho = rho + alpha_H + alpha_A * time_factor

        return mu_update, rho, alpha_H, alpha_A

    @torch.no_grad()
    def bayesian_update_original(self, x_pred, mu, times, step, rho):
        # time i-1
        time_i_1 = torch.tensor((times[step - 1],), device=x_pred.device)
        time_i_1 = self._pad_to_dim(time_i_1)
        beta_i_1 = self.beta(time_i_1)

        # time i
        time_i = torch.tensor((times[step],), device=x_pred.device)
        time_i = self._pad_to_dim(time_i)
        beta_i = self.beta(time_i)

        # alpha
        alpha_H = beta_i - beta_i_1

        noise = self.noise_fn(x_pred, time_i).to(x_pred.device)

        mu_update = (rho * mu + alpha_H * x_pred + alpha_H.sqrt() * noise) / (
            rho + alpha_H
        )
        rho = rho + alpha_H

        return mu_update, rho, alpha_H

    @torch.no_grad()
    def get_xpred(self, times, step, mu):
        time_i_1 = torch.tensor((times[step],), device=self.device)
        time_i_1 = self._pad_to_dim(time_i_1)

        eps_pred = self.net(mu, time_i_1.view(-1))
        mu_factor = (self.rho_0 + self.beta(time_i_1)) / (self.beta(time_i_1))
        std_factor = self.beta(time_i_1).sqrt() / (self.beta(time_i_1))

        return mu_factor * mu - std_factor * eps_pred

    @torch.inference_mode()
    def inference(self, x):
        self.net.eval()

        start_time = torch.tensor(0.001)
        n_timesteps = 100
        times = torch.linspace(start_time, 0.99, n_timesteps, device=x.device)

        i_0 = 0
        mu_factor = self.get_mu_factor(times[i_0])
        rho = 1 * torch.ones_like(x).to(x.device)
        mu = mu_factor * x
        x_pred = self.get_xpred(times, i_0, mu)
        for i in range(1, n_timesteps):
            mu, rho, alpha_H, alpha_A = self.bayesian_update_multi(
                x, x_pred, mu, times, i, rho
            )
            x_pred = self.get_xpred(times, i, mu)

        return x_pred, rho

    @torch.inference_mode()
    def inference_original(self, x):
        self.net.eval()

        start_time = torch.tensor(0.001)
        n_timesteps = 100
        times = torch.linspace(start_time, 0.99, n_timesteps, device=x.device)
        with torch.no_grad():
            i_0 = 0
            mu_factor = self.get_mu_factor(times[i_0])
            std_factor = self.get_std_factor(times[i_0])
            rho = 1 * torch.ones_like(x).to(x.device)
            mu = mu_factor * x + std_factor * self.noise_fn(x, times[i_0]).to(x.device)
            x_pred = self.get_xpred(times, i_0, mu)
            for i in range(1, n_timesteps):
                mu, rho, alpha_H = self.bayesian_update_alone(x_pred, mu, times, i, rho)
                x_pred = self.get_xpred(times, i, mu)
        return x_pred, rho

    def cts_eps_prediction(
        self,
        mu: Tensor["B", "D"],  # noqa: F821
        time: Tensor["B", 1],  # noqa: F821
        cond: Optional[Tensor["B", "C"]] = None,  # noqa: F821
        cond_scale: Optional[float] = None,
        rescaled_phi: Optional[float] = None,
    ) -> Tensor["B", "D"]:  # noqa: F821
        assert (time >= 0).all() and (time <= 1).all()
        assert mu.dim() == time.dim()
        if cond is not None:
            if exists(cond_scale) or exists(rescaled_phi):
                eps = self.net.forward_with_cond_scale(
                    mu,
                    time.view(-1),
                    cond,
                    cond_scale=default(cond_scale, 1.0),
                    rescaled_phi=default(rescaled_phi, 0.0),
                )
            else:
                eps = self.net(mu, time.view(-1), cond)
        else:
            eps = self.net(mu, time.view(-1))
        return eps

    def loss_eps(
        self,
        x: Tensor["B", "D"],  # noqa: F821
        cond: Optional[Tensor["B", "C"]] = None,  # noqa: F821
        sigma_1: float = 0.002,
        cond_scale: Optional[float] = None,
        rescaled_phi: Optional[float] = None,
    ) -> Tensor["B"]:  # noqa: F821
        """Continuous-time loss function; L∞(torch)

        Args:
            x: training data
            cond: an optional class / conditioning vector
            sigma_1: standard deviation at torch=1
            cond_scale: scale to apply to the conditional signal
            rescaled_phi: another lever to influence the conditioning signal

        Returns:
            Tensor["B"]: batch loss
        """
        time = torch.rand((x.size(0),), device=x.device, dtype=self.dtype)
        time = self._pad_to_dim(time)

        beta_i = self.beta(time)

        mu_factor = (beta_i) / (beta_i + self.rho_0)
        std_factor = beta_i.sqrt() / (beta_i + self.rho_0)
        eps_gt = self.noise_fn(x, time).float().to(x.device)

        mu = mu_factor * x + std_factor * eps_gt

        eps_pred = self.cts_eps_prediction(mu, time, cond, cond_scale, rescaled_phi)

        return F.mse_loss(eps_pred, eps_gt)