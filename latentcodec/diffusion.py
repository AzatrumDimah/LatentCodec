import torch


@torch.no_grad()
def predict_noise(latent, timestep, unet):
    return unet(latent, timestep, encoder_hidden_states=None).sample


@torch.no_grad()
def latent_velocity(latent, timestep, unet):
    return -predict_noise(latent, timestep, unet)


@torch.no_grad()
def reverse_step(latent, timestep, unet, scheduler):
    noise_pred = predict_noise(latent, timestep, unet)
    return scheduler.step(noise_pred, timestep, latent).prev_sample


@torch.no_grad()
def reverse_diffuse(latent, start_timestep, num_steps, unet, scheduler):
    scheduler.set_timesteps(start_timestep)
    x = latent.clone()
    for t in scheduler.timesteps[:num_steps]:
        noise_pred = unet(x, t, encoder_hidden_states=None).sample
        x = scheduler.step(noise_pred, t, x).prev_sample
    return x


@torch.no_grad()
def movement_norm(latent, timestep, unet, scheduler):
    latent_new = reverse_step(latent, timestep, unet, scheduler)
    return torch.norm(latent_new - latent).item()


@torch.no_grad()
def velocity_norm(latent, timestep, unet):
    v = latent_velocity(latent, timestep, unet)
    return torch.norm(v).item()


@torch.no_grad()
def timestep_sweep(latent, timesteps, unet, scheduler):
    return [
        {
            "timestep": int(t),
            "movement": movement_norm(latent, t, unet, scheduler),
            "velocity": velocity_norm(latent, t, unet),
        }
        for t in timesteps
    ]
