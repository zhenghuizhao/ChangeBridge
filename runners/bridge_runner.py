"""Condition routing, latent statistics and image export for bridge training."""
import os
import torch
from torch.utils.data import DataLoader

from PIL import Image
from utils.registry import Registers
from models.ChangeBridge import build_model
from runners.base_runner import BaseRunner, ValidationPlateauScheduler
from runners.utils import weights_init, get_optimizer, get_dataset, make_dir, get_image_grid, save_single_image
from tqdm.autonotebook import tqdm
import numpy as np


@Registers.runners.register_with_name('ChangeBridgeRunner')
class ChangeBridgeRunner(BaseRunner):
    # Change Bridge Runner
    def initialize_model(self, config):
        # Initialize model
        bbdmnet = build_model(config).to(config.training.device[0])
        bbdmnet.initialize_trainable_weights(weights_init)
        return bbdmnet

    def load_model_from_checkpoint(self):
        # Load model from checkpoint
        states = None
        if self.config.model.only_load_latent_mean_std:
            if getattr(self.config.model, 'model_load_path', None) is not None:
                states = torch.load(self.config.model.model_load_path, map_location='cpu')
        else:
            states = super().load_model_from_checkpoint()

        if self.config.model.normalize_latent:
            if states is not None:
                self.net.ori_latent_mean = states['ori_latent_mean'].to(self.config.training.device[0])
                self.net.ori_latent_std = states['ori_latent_std'].to(self.config.training.device[0])
                self.net.cond_latent_mean = states['cond_latent_mean'].to(self.config.training.device[0])
                self.net.cond_latent_std = states['cond_latent_std'].to(self.config.training.device[0])
            else:
                if self.config.args.train:
                    self.get_latent_mean_std()

    def print_model_summary(self, net):
        # Print model summary
        def get_parameter_number(model):
            # Get parameter number
            total_num = sum(p.numel() for p in model.parameters())
            trainable_num = sum(p.numel() for p in model.parameters() if p.requires_grad)
            return total_num, trainable_num

        total_num, trainable_num = get_parameter_number(net)
        self.logger("Total Number of parameter: %.2fM" % (total_num / 1e6))
        self.logger("Trainable Number of parameter: %.2fM" % (trainable_num / 1e6))

    def initialize_optimizer_scheduler(self, net, config):
        # Initialize optimizer scheduler
        optimizer = get_optimizer(config.model.BB.optimizer, net.get_parameters())
        scheduler_config = getattr(config.model.BB, 'lr_scheduler', None)
        params = dict(vars(scheduler_config)) if scheduler_config is not None else {}
        scheduler_type = params.pop('type', 'plateau' if params else 'constant')
        if scheduler_type == 'constant':
            if params:
                raise ValueError('Constant learning rate does not accept Plateau parameters')
            return [optimizer], []
        if scheduler_type != 'plateau':
            raise ValueError('lr_scheduler.type must be constant or plateau')
        params.setdefault('mode', 'min')
        params.setdefault('threshold_mode', 'rel')
        scheduler = ValidationPlateauScheduler(optimizer=optimizer, **params)
        return [optimizer], [scheduler]

    @torch.no_grad()
    def get_checkpoint_states(self, stage='epoch_end'):
        # Get checkpoint states
        from runners.checkpoint_io import training_state
        net = self.net.module if hasattr(self.net, 'module') else self.net
        model_states = {'net': net.state_dict(), 'training_state': training_state(self, stage)}

        optimizer_scheduler_states = {
            'optimizer': [opt.state_dict() for opt in self.optimizer],
            'scheduler': [sch.state_dict() for sch in self.scheduler]
        }

        if self.config.model.normalize_latent:
            if self.config.training.use_DDP:
                model_states['ori_latent_mean'] = self.net.module.ori_latent_mean
                model_states['ori_latent_std'] = self.net.module.ori_latent_std
                model_states['cond_latent_mean'] = self.net.module.cond_latent_mean
                model_states['cond_latent_std'] = self.net.module.cond_latent_std
            else:
                model_states['ori_latent_mean'] = self.net.ori_latent_mean
                model_states['ori_latent_std'] = self.net.ori_latent_std
                model_states['cond_latent_mean'] = self.net.cond_latent_mean
                model_states['cond_latent_std'] = self.net.cond_latent_std
        return model_states, optimizer_scheduler_states

    def get_latent_mean_std(self):
        """Legacy latent normalization; disabled in all shipped configurations."""
        train_dataset, val_dataset, test_dataset = get_dataset(self.config.data)
        train_loader = DataLoader(train_dataset,
                                  batch_size=self.config.data.train.batch_size,
                                  shuffle=True,
                                  num_workers=4,
                                  drop_last=True)

        total_x2_mean = None
        total_x2_var = None
        total_x1_mean = None
        total_x1_var = None

        def calc_mean(batch, total_x2_mean=None, total_x1_mean=None, total_control_mean=None):
            """Accumulate channel means for target B and reference A latents."""

            x2, x1 = batch['image_B'], batch['image_A']

            x2 = x2.to(self.config.training.device[0])
            x1 = x1.to(self.config.training.device[0])
            control = x1.to(self.config.training.device[0])  # Legacy context statistics use A, not the spatial layout

            x2_latent = self.net.encode(x2, cond=False, normalize=False)
            x1_mean = x2_latent.mean(axis=[0, 2, 3], keepdim=True)
            total_x2_mean = x1_mean if total_x2_mean is None else x1_mean + total_x2_mean

            x1_latent = self.net.encode(x1, cond=True, normalize=False)
            x1_mean = x1_latent.mean(axis=[0, 2, 3], keepdim=True)
            total_x1_mean = x1_mean if total_x1_mean is None else x1_mean + total_x1_mean

            control_latent = self.net.encode(control, cond=False, normalize=False)
            control_mean = control_latent.mean(axis=[0, 2, 3], keepdim=True)
            total_control_mean = control_mean if total_control_mean is None else control_mean + total_control_mean

            return total_x2_mean, total_x1_mean, total_control_mean

        def calc_var(batch, x2_latent_mean=None, x1_latent_mean=None, control_latent_mean=None,
                     total_x2_var=None, total_x1_var=None, total_control_var=None):
            """Accumulate channel variances for the legacy normalization path."""

            x2, x1 = batch['image_B'], batch['image_A']

            x2 = x2.to(self.config.training.device[0])
            x1 = x1.to(self.config.training.device[0])
            control = x1.to(self.config.training.device[0])  # Legacy context statistics use A, not the spatial layout

            x2_latent = self.net.encode(x2, cond=False, normalize=False)
            x_var = ((x2_latent - x2_latent_mean) ** 2).mean(axis=[0, 2, 3], keepdim=True)
            total_x2_var = x_var if total_x2_var is None else x_var + total_x2_var

            # Encode image_A as the denoising context used by the current U-Net.
            x1_latent = self.net.encode(x1, cond=True, normalize=False)
            x1_var = ((x1_latent - x1_latent_mean) ** 2).mean(axis=[0, 2, 3], keepdim=True)
            total_x1_var = x1_var if total_x1_var is None else x1_var + total_x1_var

            control_latent = self.net.encode(control, cond=False, normalize=False)
            control_var = ((control_latent - control_latent_mean) ** 2).mean(axis=[0, 2, 3], keepdim=True)
            total_control_var = control_var if total_control_var is None else control_var + total_control_var

            return total_x2_var, total_x1_var, total_control_var

        self.logger(f"start calculating latent mean")
        batch_count = 0
        for train_batch in tqdm(train_loader, total=len(train_loader), smoothing=0.01):
            batch_count += 1
            total_x2_mean, total_x1_mean, total_control_mean = calc_mean(train_batch, total_x2_mean,
                                                                         total_x1_mean, total_control_mean)

        x2_latent_mean = total_x2_mean / batch_count
        self.net.ori_latent_mean = x2_latent_mean

        x1_latent_mean = total_x1_mean / batch_count
        self.net.cond_latent_mean = x1_latent_mean

        control_latent_mean = total_control_mean / batch_count
        self.net.context_latent_mean = control_latent_mean

        self.logger(f"start calculating latent std")
        batch_count = 0
        for train_batch in tqdm(train_loader, total=len(train_loader), smoothing=0.01):
            batch_count += 1
            total_x2_var, total_x1_var, total_control_var = calc_var(train_batch, x2_latent_mean=x2_latent_mean,
                                                                     x1_latent_mean=x1_latent_mean,
                                                                     control_latent_mean=control_latent_mean,
                                                                     total_x2_var=total_x2_var,
                                                                     total_x1_var=total_x1_var,
                                                                     total_control_var=total_control_var)


        x2_latent_var = total_x2_var / batch_count
        x1_latent_var = total_x1_var / batch_count

        self.net.ori_latent_std = torch.sqrt(x2_latent_var)
        self.net.cond_latent_std = torch.sqrt(x1_latent_var)
        self.logger(self.net.ori_latent_mean)
        self.logger(self.net.ori_latent_std)
        self.logger(self.net.cond_latent_mean)
        self.logger(self.net.cond_latent_std)

    def _condition_kwargs(self, control, captions=None, batch=None):
        # Condition kwargs
        if getattr(self.config.model, 'model_type', 'LBBDM') == 'BBDM':
            if captions is not None:
                raise ValueError('Caption encoding requires the latent model (model_type=LBBDM)')
            params = self.config.model.BB.params
            backbone = params.DiTParams if getattr(params, 'denoiser_type', 'unet') == 'dit' else params.UNetParams
            enabled = getattr(backbone, 'spatial_condition_channels', 0) > 0
            return {'spatial_context': control if enabled else None}
        kwargs = {'control': control, 'text_raw': captions}
        if (getattr(self.config.model, 'bridge_mode', None) == 'asy'
                and self.config.data.dataset_type in ('change_detection_semantic', 'change_detection_text')):
            kwargs['layout'] = batch['layout'][:control.shape[0]].to(control)
        return kwargs

    def loss_fn(self, net, batch, epoch, step, opt_idx=0, stage='train', write=True):
        """Map B to target, composed to bridge source, and A/control to conditions."""
        device = self.config.training.device
        device = torch.device(device[0] if isinstance(device, list) else device)
        image_B, image_A = batch['image_B'], batch['image_A']
        composed, control = batch['composed'], batch['control']
        image_B, image_A, composed = [image.to(device).float()
                                      for image in (image_B, image_A, composed)]
        control = control.to(device).float() if control is not None else None
        captions = batch['caption'] if getattr(self.config.model, 'use_text', False) else None
        loss, details = net(image_B, composed, context=image_A,
                            **self._condition_kwargs(control, captions, batch))
        if write and self.is_main_process:
            self.writer.add_scalar(f'loss/{stage}', loss, step)
            for key in ('fg_loss', 'bg_loss', 'recloss_noise', 'recloss_xy'):
                if details.get(key) is not None:
                    self.writer.add_scalar(f'{key}/{stage}', details[key], step)
        return loss

    @torch.no_grad()
    def sample(self, net, batch, sample_path, stage='train'):
        """Save aligned source, target, spatial condition, captions and predictions."""
        sample_path = make_dir(os.path.join(sample_path, f'{stage}_sample'))
        image_B, image_A = batch['image_B'], batch['image_A']
        composed, control, image_names = batch['composed'], batch['control'], batch['image_name']
        batch_size = min(int(image_B.shape[0]), 16)
        if batch_size == 0:
            raise ValueError('Cannot preview an empty batch')
        device = self.config.training.device[0]
        image_B, image_A, composed = [image[:batch_size].to(device).float()
                                      for image in (image_B, image_A, composed)]
        control = control[:batch_size].to(device).float() if control is not None else None
        captions = None
        if getattr(self.config.model, 'use_text', False):
            raw_captions = batch['caption']
            captions = list(raw_captions) if isinstance(raw_captions, (list, tuple)) else [raw_captions]
            captions = captions[:batch_size]
            if len(captions) != batch_size:
                raise ValueError('Expected one caption per sampled image')
        with open(os.path.join(sample_path, 'image_names.txt'), 'w', encoding='utf-8') as stream:
            stream.writelines(str(name) + '\n' for name in image_names[:batch_size])
        if captions is not None:
            with open(os.path.join(sample_path, 'text_conditions.txt'), 'w', encoding='utf-8') as stream:
                stream.writelines(text + '\n' for text in captions)

        sample_mid_step = getattr(self.config.testing, 'sample_mid_step',
                                  getattr(self.config.testing, 'sampling', False))
        sample_kwargs = dict(context=image_A,
                             clip_denoised=getattr(self.config.testing, 'clip_denoised', False),
                             **self._condition_kwargs(control, captions, batch))
        to_normal = self.config.data.dataset_config.to_normal
        if sample_mid_step:
            samples, _ = net.sample(composed, sample_mid_step=True, **sample_kwargs)
            if not samples:
                raise ValueError('Sampler returned no intermediate outputs')
            mid_dir = make_dir(os.path.join(sample_path, 'mid_steps'))
            indices = sorted(set(np.linspace(0, len(samples) - 1, min(10, len(samples)), dtype=int)))
            for step_index in indices:
                for index in range(batch_size):
                    save_single_image(samples[step_index][index].detach().cpu(), mid_dir,
                                      f'sample_{index}_step_{step_index:03d}.bmp', to_normal=to_normal)
            for index in range(batch_size):
                save_single_image(samples[0][index].detach().cpu(), sample_path,
                                  f'first_step_sample_{index}.bmp', to_normal=to_normal)
                save_single_image(samples[-1][index].detach().cpu(), sample_path,
                                  f'last_step_sample_{index}.bmp', to_normal=to_normal)
            final_sample = samples[-1].detach().cpu()
        else:
            final_sample = net.sample(composed, **sample_kwargs).detach().cpu()
        for index in range(batch_size):
            save_single_image(final_sample[index], sample_path, f'skip_sample_{index}.bmp',
                              to_normal=to_normal)
        # Preview grid and individual files describe the same stochastic draw.
        previews = {'skip_sample.bmp': final_sample, 'x1.bmp': image_A,
                    'x2.bmp': image_B, 'composed.bmp': composed}
        if control is not None:
            previews['control.bmp'] = control
        for filename, images in previews.items():
            grid = get_image_grid(images, grid_size=4, to_normal=to_normal)
            Image.fromarray(grid).save(os.path.join(sample_path, filename))

    @torch.no_grad()
    def sample_to_eval(self, net, test_loader, sample_path):
        """Generate every record, including an incomplete final batch."""
        source_path = make_dir(os.path.join(sample_path, 'condition'))
        target_path = make_dir(os.path.join(sample_path, 'ground_truth'))
        composed_path = make_dir(os.path.join(sample_path, 'context'))
        control_path = make_dir(os.path.join(sample_path, 'spatial_condition'))
        result_path = make_dir(os.path.join(sample_path, str(self.config.model.BB.params.sample_step)))
        to_normal = self.config.data.dataset_config.to_normal
        sample_num = int(self.config.testing.sample_num)
        if sample_num < 1:
            raise ValueError('testing.sample_num must be positive')
        device = self.config.training.device[0]
        for batch in tqdm(test_loader, total=len(test_loader), smoothing=0.01):
            image_B, image_A = batch['image_B'], batch['image_A']
            composed, control, names = batch['composed'], batch['control'], batch['image_name']
            image_B, image_A, composed = [image.to(device).float()
                                          for image in (image_B, image_A, composed)]
            control = control.to(device).float() if control is not None else None
            captions = batch['caption'] if getattr(self.config.model, 'use_text', False) else None
            for sample_index in range(sample_num):
                predictions = net.sample(composed, context=image_A,
                                         clip_denoised=getattr(self.config.testing, 'clip_denoised', False),
                                         **self._condition_kwargs(control, captions, batch))
                for index in range(image_B.shape[0]):
                    name = names[index]
                    if sample_index == 0:
                        for images, folder in ((image_A, source_path), (image_B, target_path),
                                               (composed, composed_path), (control, control_path)):
                            if images is not None:
                                save_single_image(images[index], folder, f'{name}.bmp', to_normal=to_normal)
                        if captions is not None:
                            with open(os.path.join(control_path, f'{name}.txt'), 'w', encoding='utf-8') as stream:
                                stream.write(captions[index] + '\n')
                    if sample_num > 1:
                        folder = make_dir(os.path.join(result_path, name))
                        filename = f'output_{sample_index}.bmp'
                    else:
                        folder, filename = result_path, f'{name}.bmp'
                    save_single_image(predictions[index], folder, filename, to_normal=to_normal)
