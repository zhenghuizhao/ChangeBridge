"""Training lifecycle, distributed validation and complete checkpoint management."""
from runners.checkpoint_io import atomic_save, atomic_json, restore_training, restore_ema_state
import argparse
import datetime
import time

import yaml
import os
import traceback
import copy
import uuid
import math

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Sampler
from torch.utils.tensorboard import SummaryWriter
from torch.nn.parallel import DistributedDataParallel as DDP

from abc import ABC, abstractmethod
from tqdm.autonotebook import tqdm

from runners.ema import EMA, with_evaluation_weights
from runners.utils import make_save_dirs, make_dir, get_dataset, remove_file


class DistributedEvaluationSampler(Sampler):
    """Shard evaluation without padding or dropping any dataset examples."""

    def __init__(self, dataset, num_replicas=None, rank=None):
        # DistributedEvaluationSampler initialization
        self.dataset = dataset
        self.num_replicas = dist.get_world_size() if num_replicas is None else num_replicas
        self.rank = dist.get_rank() if rank is None else rank
        if self.num_replicas < 1 or not 0 <= self.rank < self.num_replicas:
            raise ValueError('Invalid distributed evaluation rank/world size')

    def __iter__(self):
        # Iteration order
        return iter(range(self.rank, len(self.dataset), self.num_replicas))

    def __len__(self):
        # Entry count
        return len(range(self.rank, len(self.dataset), self.num_replicas))

    def set_epoch(self, epoch):
        # Evaluation ordering is deliberately independent of training epochs.
        pass


class ValidationPlateauScheduler(torch.optim.lr_scheduler.ReduceLROnPlateau):
    """Plateau scheduler whose counters count complete validation passes."""

    STEP_UNIT = 'full_validation_epoch_v1'

    def state_dict(self):
        # State dict
        state = super().state_dict()
        state['changebridge_step_unit'] = self.STEP_UNIT
        return state

    def load_state_dict(self, state_dict):
        # Load state dict
        if state_dict.get('changebridge_step_unit') != self.STEP_UNIT:
            raise ValueError(
                'Incompatible scheduler state: expected complete-validation counters. '
                'Legacy batch-loss Plateau states cannot be resumed under this policy; '
                'load model weights only and start a new optimizer/scheduler explicitly.')
        state = dict(state_dict)
        state.pop('changebridge_step_unit')
        super().load_state_dict(state)

class BaseRunner(ABC):
    # Base Runner
    def __init__(self, config):
        # BaseRunner initialization
        self.net = None  # Neural Network
        self.optimizer = None  # optimizer
        self.scheduler = None  # scheduler
        self.config = config  # config from configuration file
        self.is_main_process = True if (not self.config.training.use_DDP) or self.config.training.local_rank == 0 else False
        # set training params
        self.global_epoch = 0  # global epoch
        self.optimizer_step = 0  # completed accumulation windows; global_step counts batches
        if config.args.sample_at_start:
            self.global_step = -1  # global step
        else:
            self.global_step = 0

        self.GAN_buffer = {}  # GAN buffer for Generative Adversarial Network
        self.topk_checkpoints = {}  # Top K checkpoints
        # A resumed invocation gets its own artifact namespace; it cannot
        # overwrite checkpoints produced later than the selected resume point.
        self.checkpoint_run_id = uuid.uuid4().hex

        # set log and save destination
        self.config.result = argparse.Namespace()
        self.config.result.result_path, \
        self.config.result.image_path, \
        self.config.result.ckpt_path, \
        self.config.result.log_path, \
        self.config.result.sample_path, \
        self.config.result.sample_to_eval_path = make_save_dirs(self.config.args,
                                                                prefix=self.config.data.dataset_name,
                                                                suffix=self.config.model.model_name)

        self.logger("save training results to " + self.config.result.result_path)

        self.save_config()  # save configuration file
        self.writer = SummaryWriter(self.config.result.log_path)  # initialize SummaryWriter

        # initialize model
        self.net, self.optimizer, self.scheduler = self.initialize_model_optimizer_scheduler(self.config)


        model_path = getattr(self.config.model, "model_load_path", None)
        optim_path = getattr(self.config.model, "optim_sche_load_path", None)
        if model_path is not None or optim_path is not None or getattr(self.config.model, 'resume_training', False):
            self.load_model_from_checkpoint()

        # initialize EMA
        self.use_ema = getattr(getattr(self.config.model, 'EMA', None), 'use_ema', False)
        if self.use_ema:
            self.ema = EMA(self.config.model.EMA.ema_decay)
            self.update_ema_interval = self.config.model.EMA.update_ema_interval
            self.start_ema_step = self.config.model.EMA.start_ema_step
            self.ema.register(self.net)
            if not getattr(self.config.args, 'train', False) and model_path is not None:
                shadow = getattr(self, '_pending_eval_ema', None)
                if shadow is None:
                    self.logger('[EMA] Checkpoint has no EMA state; evaluating ordinary model weights.')
                else:
                    restore_ema_state(self, shadow)
                    self.logger('[EMA] Restored checkpoint EMA for evaluation.')
                self.__dict__.pop('_pending_eval_ema', None)

        pending_training_state = self.__dict__.pop('_pending_training_state', None)
        restore_training(self, pending_training_state)
        self._best_resume_checkpoint = (model_path if pending_training_state else None)
        del pending_training_state
        if getattr(self.config.args, 'train', False):
            self._publish_best_manifest()


        # initialize DDP
        if self.config.training.use_DDP:
            self.net = DDP(
                self.net,
                device_ids=[self.config.training.local_rank],
                output_device=self.config.training.local_rank,
                find_unused_parameters=True
            )
        else:
            self.net = self.net.to(self.config.training.device[0])

    # print msg
    def logger(self, msg, **kwargs):
        # Logger
        if self.is_main_process:
            print(msg, **kwargs)

    # save configuration file
    def save_config(self):
        # Save config
        if self.is_main_process:
            save_path = os.path.join(self.config.result.ckpt_path, 'config.yaml')
            save_config = self.config
            with open(save_path, 'w') as f:
                yaml.dump(save_config, f)

    def initialize_model_optimizer_scheduler(self, config, is_test=False):
        """
        get model, optimizer, scheduler
        :param args: args
        :param config: config
        :param is_test: is_test
        :return: net: Neural Network, nn.Module;
                 optimizer: a list of optimizers;
                 scheduler: a list of schedulers or None;
        """
        net = self.initialize_model(config)
        optimizer, scheduler = None, None
        if not is_test:
            optimizer, scheduler = self.initialize_optimizer_scheduler(net, config)
        return net, optimizer, scheduler

    # load model, EMA, optimizer, scheduler from checkpoint
    def load_model_from_checkpoint(self):
        # Load model from checkpoint
        from runners.checkpoint_io import load_weights, load_states
        model_path = getattr(self.config.model, 'model_load_path', None)
        optim_path = getattr(self.config.model, 'optim_sche_load_path', None)
        states = None
        if model_path is not None:
            states = torch.load(model_path, map_location='cpu')
            load_weights(self.net, states)
            if (not getattr(self.config.args, 'train', False)
                    and getattr(getattr(self.config.model, 'EMA', None), 'use_ema', False)):
                saved_training = states.get('training_state') or {}
                self._pending_eval_ema = saved_training.get('ema')
            resume = getattr(self.config.model, 'resume_training', False)
            if resume:
                if not getattr(self.config.args, 'train', False):
                    raise ValueError('resume_training requires training mode')
                if not states.get('training_state'):
                    raise ValueError('Checkpoint has no complete epoch-end training state')
                if optim_path is not None:
                    raise ValueError('Full resume uses embedded optimizer; remove optim_sche_load_path')
                self._pending_training_state = states['training_state']
        elif getattr(self.config.model, 'resume_training', False):
            raise ValueError('resume_training requires model_load_path')
        if optim_path is not None and self.optimizer is not None:
            opt = torch.load(optim_path, map_location='cpu')
            load_states(self.optimizer, opt.get('optimizer', opt), 'optimizer')
            load_states(self.scheduler, opt.get('scheduler'), 'scheduler')
        return states

    # EMA part
    def step_ema(self):
        # Step ema
        with_decay = False if self.global_step < self.start_ema_step else True
        if self.config.training.use_DDP:
            self.ema.update(self.net.module, with_decay=with_decay)
        else:
            self.ema.update(self.net, with_decay=with_decay)

    def apply_ema(self):
        # Apply ema
        if self.use_ema:
            if self.config.training.use_DDP:
                self.ema.apply_shadow(self.net.module)
            else:
                self.ema.apply_shadow(self.net)

    def restore_ema(self):
        # Restore ema
        if self.use_ema:
            if self.config.training.use_DDP:
                self.ema.restore(self.net.module)
            else:
                self.ema.restore(self.net)

    # Evaluation and sample part
    @torch.no_grad()
    @with_evaluation_weights
    def validation_step(self, val_batch, epoch, step):
        # Validation step
        self.net.eval()
        evaluation_net = self.net.module if self.config.training.use_DDP else self.net
        loss = self.loss_fn(net=evaluation_net,
                            batch=val_batch,
                            epoch=epoch,
                            step=step,
                            opt_idx=0,
                            stage='val_step')
        if len(self.optimizer) > 1:
            loss = self.loss_fn(net=evaluation_net,
                                batch=val_batch,
                                epoch=epoch,
                                step=step,
                                opt_idx=1,
                                stage='val_step')

    @torch.no_grad()
    @with_evaluation_weights
    def validation_epoch(self, val_loader, epoch):
        # Validation epoch
        self.net.eval()
        # Ranks can have different numbers of examples with the unpadded sampler.
        # Bypass DDP forward collectives during read-only evaluation; synchronize
        # only the accumulated numerators and sample count after the local loop.
        evaluation_net = self.net.module if self.config.training.use_DDP else self.net
        device = next(evaluation_net.parameters()).device
        totals = torch.zeros(3, dtype=torch.float64, device=device)
        pbar = tqdm(val_loader, total=len(val_loader), smoothing=0.01, disable=not self.is_main_process)
        step = 0
        for val_batch in pbar:
            batch_size = int(val_batch['image_B'].shape[0])
            loss = self.loss_fn(net=evaluation_net,
                                batch=val_batch,
                                epoch=epoch,
                                step=step,
                                opt_idx=0,
                                stage='val',
                                write=False)
            totals[0] += loss.detach().double() * batch_size
            totals[2] += batch_size
            if len(self.optimizer) > 1:
                loss = self.loss_fn(net=evaluation_net,
                                    batch=val_batch,
                                    epoch=epoch,
                                    step=step,
                                    opt_idx=1,
                                    stage='val',
                                    write=False)
                totals[1] += loss.detach().double() * batch_size
            step += 1
        if self.config.training.use_DDP:
            dist.all_reduce(totals, op=dist.ReduceOp.SUM)
        if totals[2].item() <= 0:
            raise ValueError('Validation dataset is empty')
        average_loss = (totals[0] / totals[2]).item()
        average_dloss = (totals[1] / totals[2]).item() if len(self.optimizer) > 1 else None
        if not torch.isfinite(totals).all():
            raise FloatingPointError('Non-finite validation loss')
        self._last_validation_losses = [average_loss]
        if average_dloss is not None:
            self._last_validation_losses.append(average_dloss)
        if self.is_main_process:
            self.writer.add_scalar(f'val_epoch/loss', average_loss, epoch)
            if len(self.optimizer) > 1:
                self.writer.add_scalar(f'val_dloss_epoch/loss', average_dloss, epoch)
        return average_loss

    def _step_batch_scheduler(self, optimizer_index):
        """Non-metric schedulers advance only after an optimizer update."""
        if self.scheduler:
            scheduler = self.scheduler[optimizer_index]
            if not isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step()

    def _step_validation_schedulers(self):
        """Plateau consumes full, sample-weighted validation losses only."""
        for index, scheduler in enumerate(self.scheduler or []):
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(self._last_validation_losses[index])

    @torch.no_grad()
    @with_evaluation_weights
    def sample_step(self, train_batch, val_batch):
        # Sample step
        self.net.eval()
        sample_path = make_dir(os.path.join(self.config.result.image_path, str(self.global_step)))
        if self.config.training.use_DDP:
            self.sample(self.net.module, train_batch, sample_path, stage='train')
            self.sample(self.net.module, val_batch, sample_path, stage='val')
        else:
            self.sample(self.net, train_batch, sample_path, stage='train')
            self.sample(self.net, val_batch, sample_path, stage='val')

    # abstract methods
    @abstractmethod
    def print_model_summary(self, net):
        # Print model summary
        pass

    @abstractmethod
    def initialize_model(self, config):
        """
        initialize model
        :param config: config
        :return: nn.Module
        """
        pass

    @abstractmethod
    def initialize_optimizer_scheduler(self, net, config):
        """
        initialize optimizer and scheduler
        :param net: nn.Module
        :param config: config
        :return: a list of optimizers; a list of schedulers
        """
        pass

    @abstractmethod
    def loss_fn(self, net, batch, epoch, step, opt_idx=0, stage='train', write=True):
        """
        loss function
        :param net: nn.Module
        :param batch: batch
        :param epoch: global epoch
        :param step: global step
        :param opt_idx: optimizer index, default is 0; set it to 1 for GAN discriminator
        :param stage: train, val, test
        :param write: write loss information to SummaryWriter
        :return: a scalar of loss
        """
        pass

    @abstractmethod
    def sample(self, net, batch, sample_path, stage='train'):
        """
        sample a single batch
        :param net: nn.Module
        :param batch: batch
        :param sample_path: path to save samples
        :param stage: train, val, test
        :return:
        """
        pass

    @abstractmethod
    def sample_to_eval(self, net, test_loader, sample_path):
        """
        sample among the test dataset to calculate evaluation metrics
        :param net: nn.Module
        :param test_loader: test dataloader
        :param sample_path: path to save samples
        :return:
        """
        pass

    def on_save_checkpoint(self, net, train_loader, val_loader, epoch, step):
        """
        additional operations whilst saving checkpoint
        :param net: nn.Module
        :param train_loader: train data loader
        :param val_loader: val data loader
        :param epoch: epoch
        :param step: step
        :return:
        """
        pass

    def _publish_best_manifest(self, best=None):
        # Publish best manifest
        if not self.is_main_process:
            return
        best = copy.deepcopy(self.topk_checkpoints if best is None else best)
        resolved = {}
        checkpoint_directory = os.path.abspath(self.config.result.ckpt_path)
        for key, entry in best.items():
            roots = [checkpoint_directory]
            resume = getattr(self, '_best_resume_checkpoint', None)
            if resume:
                roots.append(os.path.dirname(os.path.abspath(resume)))
            if isinstance(entry.get('checkpoint_directory'), str):
                roots.append(entry['checkpoint_directory'])
            filenames = (entry['model_ckpt_name'], entry['optim_sche_ckpt_name'])
            paths = [os.path.join(roots[0], name) for name in filenames]
            for directory in roots:
                candidate = [os.path.join(directory, name) for name in filenames]
                if all(os.path.isfile(path) for path in candidate):
                    paths = candidate
                    break
            resolved[key] = {'model': paths[0], 'optimizer_scheduler': paths[1],
                             'available': all(os.path.isfile(path) for path in paths)}
        status = ('not_selected' if not best else
                  'selected' if all(item['available'] for item in resolved.values()) else 'missing_artifact')
        manifest = {'schema_version': 1, 'status': status, 'run_id': self.checkpoint_run_id,
                    'global_step': self.global_step, 'runner_epoch': self.global_epoch,
                    'resumed_from': getattr(self, '_best_resume_checkpoint', None),
                    'selection_source': 'current validation or embedded resume metadata; never read from a disk index',
                    'best_checkpoints': best, 'artifacts': resolved}
        atomic_json(manifest, os.path.join(checkpoint_directory,
                                          f'best_checkpoint_{self.checkpoint_run_id}.json'))
        atomic_json(manifest, os.path.join(checkpoint_directory, 'best_checkpoint.json'))

    def _maybe_save_best_checkpoint(self, model_states, optimizer_states, average_loss, epoch):
        """Commit both new artifacts and the index before pruning this run's old best."""
        if not self.is_main_process or average_loss is None:
            return model_states
        loss = float(average_loss)
        if not math.isfinite(loss):
            raise FloatingPointError('Cannot select a best checkpoint using non-finite validation loss')
        previous = self.topk_checkpoints.get('top')
        if previous is not None and loss >= previous['loss']:
            return model_states
        suffix = f'{self.checkpoint_run_id}_epoch_{epoch + 1}_step_{self.global_step}.pth'
        entry = {'loss': loss, 'epoch': epoch + 1, 'global_step': self.global_step,
                 'run_id': self.checkpoint_run_id,
                 'checkpoint_directory': os.path.abspath(self.config.result.ckpt_path),
                 'model_ckpt_name': 'top_model_' + suffix,
                 'optim_sche_ckpt_name': 'top_optim_sche_' + suffix,
                 'selection_weights': 'ema' if self.use_ema else 'raw'}
        prospective = {'top': entry}
        updated_states = dict(model_states)
        if model_states.get('training_state'):
            updated_states['training_state'] = dict(model_states['training_state'])
            updated_states['training_state']['best_checkpoints'] = copy.deepcopy(prospective)
        atomic_save(updated_states, os.path.join(self.config.result.ckpt_path, entry['model_ckpt_name']))
        atomic_save(optimizer_states, os.path.join(self.config.result.ckpt_path, entry['optim_sche_ckpt_name']))
        self._publish_best_manifest(prospective)
        self.topk_checkpoints = prospective
        self.logger(f'Saved best checkpoint: validation_loss={loss:.8g}, epoch={epoch + 1}')

        # Prior runs (including the loaded resume checkpoint's run), last files,
        # and explicitly loaded artifacts are retained. Prune only this run's
        # previous top pair, confined to this checkpoint directory.
        if previous is not None and previous.get('run_id') == self.checkpoint_run_id:
            directory = os.path.realpath(self.config.result.ckpt_path)
            protected = {os.path.realpath(os.path.join(directory, name))
                         for name in ('last_model.pth', 'last_optim_sche.pth')}
            for attribute in ('model_load_path', 'optim_sche_load_path'):
                path = getattr(self.config.model, attribute, None)
                if path:
                    protected.add(os.path.realpath(path))
            for key in ('model_ckpt_name', 'optim_sche_ckpt_name'):
                old_path = os.path.realpath(os.path.join(directory, previous[key]))
                if (old_path not in protected and os.path.dirname(old_path) == directory
                        and old_path != os.path.realpath(os.path.join(directory, entry[key]))):
                    try:
                        remove_file(old_path)
                    except OSError as error:
                        self.logger(f'Keeping previous best artifact after cleanup error: {error}')
        return updated_states

    def train(self):
        # Train
        self.logger(self.__class__.__name__)

        train_dataset, val_dataset, test_dataset = get_dataset(self.config.data)
        train_sampler = None
        val_sampler = None
        test_sampler = None
        if self.config.training.use_DDP:
            train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset)
            val_sampler = DistributedEvaluationSampler(val_dataset)
            test_sampler = DistributedEvaluationSampler(test_dataset)
            train_loader = DataLoader(train_dataset,
                                      batch_size=self.config.data.train.batch_size,
                                      num_workers=4,
                                      drop_last=True,
                                      sampler=train_sampler)
            val_loader = DataLoader(val_dataset,
                                    batch_size=self.config.data.val.batch_size,
                                    num_workers=4,
                                    drop_last=False,
                                    sampler=val_sampler)
            test_loader = DataLoader(test_dataset,
                                     batch_size=self.config.data.test.batch_size,
                                     num_workers=4,
                                     drop_last=False,
                                     sampler=test_sampler)
        else:
            train_loader = DataLoader(train_dataset,
                                      batch_size=self.config.data.train.batch_size,
                                      shuffle=self.config.data.train.shuffle,
                                      num_workers=4,
                                      drop_last=True)
            val_loader = DataLoader(val_dataset,
                                    batch_size=self.config.data.val.batch_size,
                                    shuffle=False,
                                    num_workers=4,
                                    drop_last=False)
            test_loader = DataLoader(test_dataset,
                                     batch_size=self.config.data.test.batch_size,
                                     shuffle=False,
                                     num_workers=4,
                                     drop_last=False)

        epoch_length = len(train_loader)
        if epoch_length == 0:
            raise ValueError('Training loader has no complete batch; reduce train batch_size')
        if len(val_dataset) == 0:
            raise ValueError('Validation dataset is empty')
        start_epoch = self.global_epoch
        self.logger(f"start training {self.config.model.model_name} on {self.config.data.dataset_name}, {len(train_loader)} iters per epoch")

        try:
            accumulate_grad_batches = self.config.training.accumulate_grad_batches
            if not isinstance(accumulate_grad_batches, int) or accumulate_grad_batches < 1:
                raise ValueError('accumulate_grad_batches must be a positive integer')
            for epoch in range(start_epoch, self.config.training.n_epochs):
                if self.global_step >= self.config.training.n_steps:
                    break

                if self.config.training.use_DDP:
                    train_sampler.set_epoch(epoch)
                    val_sampler.set_epoch(epoch)

                pbar = tqdm(train_loader, total=len(train_loader), smoothing=0.01, disable=not self.is_main_process)
                self.global_epoch = epoch
                average_loss = None
                start_time = time.time()
                active_batches = min(epoch_length, self.config.training.n_steps - self.global_step)
                for optimizer in self.optimizer:
                    optimizer.zero_grad(set_to_none=True)
                for batch_index, train_batch in enumerate(pbar):
                    self.global_step += 1
                    self.net.train()
                    window_start = (batch_index // accumulate_grad_batches) * accumulate_grad_batches
                    window_size = min(accumulate_grad_batches, active_batches - window_start)
                    update_optimizer = ((batch_index + 1) % accumulate_grad_batches == 0
                                        or batch_index + 1 == active_batches)

                    losses = []
                    for i in range(len(self.optimizer)):
                        loss = self.loss_fn(net=self.net,
                                            batch=train_batch,
                                            epoch=epoch,
                                            step=self.global_step,
                                            opt_idx=i,
                                            stage='train')

                        # Use the actual final-window length, including n_steps cutoffs.
                        (loss / window_size).backward()


                        if update_optimizer:
                            self.optimizer[i].step()
                            self.optimizer[i].zero_grad(set_to_none=True)
                            self._step_batch_scheduler(i)
                        if self.config.training.use_DDP:
                            dist.reduce(loss, dst=0, op=dist.ReduceOp.SUM)
                        losses.append(loss.detach().mean())

                    if update_optimizer:
                        self.optimizer_step += 1
                        if self.use_ema and self.optimizer_step % self.update_ema_interval == 0:
                            self.step_ema()

                    if len(self.optimizer) > 1:
                        pbar.set_description(
                            (
                                f'Epoch: [{epoch + 1} / {self.config.training.n_epochs}] '
                                f'iter: {self.global_step} loss-1: {losses[0]:.4f} loss-2: {losses[1]:.4f}'
                            )
                        )
                    else:
                        pbar.set_description(
                            (
                                f'Epoch: [{epoch + 1} / {self.config.training.n_epochs}] '
                                f'iter: {self.global_step} loss: {losses[0]:.4f}'
                            )
                        )

                    with torch.no_grad():
                        if self.global_step % 50 == 0 and len(val_loader):
                            val_batch = next(iter(val_loader))
                            self.validation_step(val_batch=val_batch, epoch=epoch, step=self.global_step)

                        if self.global_step % int(self.config.training.sample_interval * epoch_length) == 0:

                            if self.is_main_process:
                                val_batch = next(iter(val_loader))
                                self.sample_step(val_batch=val_batch, train_batch=train_batch)
                                torch.cuda.empty_cache()
                    if batch_index + 1 == active_batches:
                        break

                if active_batches < epoch_length:
                    # Gradients have been flushed, but the data cursor is mid-epoch.
                    # Preserve the explicit weights-only emergency-resume contract.
                    if self.is_main_process:
                        self._save_interrupted_checkpoint('step_limit')
                    return

                end_time = time.time()
                elapsed_rounded = int(round((end_time-start_time)))
                self.logger("training time: " + str(datetime.timedelta(seconds=elapsed_rounded)))

                # validation
                if (epoch + 1) % self.config.training.validation_interval == 0 or (
                        epoch + 1) == self.config.training.n_epochs:
                    with torch.no_grad():
                        self.logger("validating epoch...")
                        average_loss = self.validation_epoch(val_loader, epoch)
                        self._step_validation_schedulers()
                        torch.cuda.empty_cache()
                        self.logger("validating epoch success")

                # save checkpoint
                if (epoch + 1) % self.config.training.save_interval == 0 or \
                        (epoch + 1) == self.config.training.n_epochs or \
                        self.global_step >= self.config.training.n_steps:
                    if self.is_main_process:
                        with torch.no_grad():
                            self.logger("saving latest checkpoint...")
                            self.on_save_checkpoint(self.net, train_loader, val_loader, epoch, self.global_step)
                            model_states, optimizer_scheduler_states = self.get_checkpoint_states(stage='epoch_end')
                            if self.config.args.save_top and average_loss is not None:
                                model_states = self._maybe_save_best_checkpoint(
                                    model_states, optimizer_scheduler_states, average_loss, epoch)

                            # save latest checkpoint
                            atomic_save(model_states,
                                       os.path.join(self.config.result.ckpt_path,
                                                    f'latest_model_{epoch + 1}.pth'))
                            atomic_save(optimizer_scheduler_states,
                                       os.path.join(self.config.result.ckpt_path,
                                                    f'latest_optim_sche_{epoch + 1}.pth'))
                            atomic_save(model_states,
                                       os.path.join(self.config.result.ckpt_path,
                                                    f'last_model.pth'))
                            atomic_save(optimizer_scheduler_states,
                                       os.path.join(self.config.result.ckpt_path,
                                                    f'last_optim_sche.pth'))

                            # Cleanup after all replacement checkpoints are saved
                            loaded_paths = {os.path.realpath(path) for path in (
                                getattr(self.config.model, 'model_load_path', None),
                                getattr(self.config.model, 'optim_sche_load_path', None)) if path}
                            for previous_epoch in range(epoch + 1):
                                for filename in (f'latest_model_{previous_epoch}.pth',
                                                 f'latest_optim_sche_{previous_epoch}.pth'):
                                    path = os.path.join(self.config.result.ckpt_path, filename)
                                    if os.path.realpath(path) not in loaded_paths:
                                        remove_file(path)

                if self.config.training.use_DDP:
                    dist.barrier()
        except BaseException:
            try:
                if self.is_main_process:
                    self._save_interrupted_checkpoint('exception')
            except BaseException:
                traceback.print_exc()
            raise

    def _save_interrupted_checkpoint(self, stage):
        # Save interrupted checkpoint
        model_states, _ = self.get_checkpoint_states(stage=stage)
        atomic_save(model_states, os.path.join(self.config.result.ckpt_path, 'interrupted_model.pth'))

    @torch.no_grad()
    @with_evaluation_weights
    def test(self):
        # Test
        train_dataset, val_dataset, test_dataset = get_dataset(self.config.data)
        if test_dataset is None:
            test_dataset = val_dataset
        if self.config.training.use_DDP:
            test_sampler = DistributedEvaluationSampler(test_dataset)
            test_loader = DataLoader(test_dataset,
                                     batch_size=self.config.data.test.batch_size,
                                     shuffle=False,
                                     num_workers=1,
                                     drop_last=False,
                                     sampler=test_sampler)
        else:
            test_loader = DataLoader(test_dataset,
                                     batch_size=self.config.data.test.batch_size,
                                     shuffle=False,
                                     num_workers=1,
                                     drop_last=False)


        self.net.eval()
        if self.config.args.sample_to_eval:
            sample_path = self.config.result.sample_to_eval_path
            if self.config.training.use_DDP:
                self.sample_to_eval(self.net.module, test_loader, sample_path)
            else:
                self.sample_to_eval(self.net, test_loader, sample_path)
        else:
            # This mode is a preview; --sample_to_eval processes the entire split.
            if len(test_loader) == 0:
                return
            test_iter = iter(test_loader)
            for i in tqdm(range(1), initial=0, dynamic_ncols=True, smoothing=0.01):
                test_batch = next(test_iter)
                sample_path = os.path.join(self.config.result.sample_path, str(i))
                if self.config.training.use_DDP:
                    self.sample(self.net.module, test_batch, sample_path, stage='test')
                else:
                    self.sample(self.net, test_batch, sample_path, stage='test')
