"""Aligned A/B datasets for layout, semantic and text-conditioned generation."""
import glob
import json
import os
import random
from pathlib import Path

import torch
import torchvision.transforms as transforms
import torchvision.transforms.functional as F
from PIL import Image
from torch.utils.data import Dataset

from utils.registry import Registers

try:
    from torchvision.transforms import InterpolationMode
except Exception:
    from torchvision.transforms.functional import InterpolationMode


def get_image_triplets_from_list(list_dir, split, A_dir, B_dir, label_dir):
    """Read a split list and require a complete A/B/label triplet per row."""
    list_file = os.path.join(list_dir, f"{split}.txt")
    image_triplets = []

    if not os.path.exists(list_file):
        raise FileNotFoundError(f"List file {list_file} does not exist.")

    with open(list_file, 'r', encoding='utf-8-sig') as f:
        lines = f.readlines()

    seen = set()
    for line in lines:
        filename = line.strip()
        if not filename:
            continue
        if filename in seen:
            raise ValueError(f"Duplicate sample {filename!r} in {list_file}")
        seen.add(filename)

        A_path = os.path.abspath(os.path.join(A_dir, filename))
        B_path = os.path.abspath(os.path.join(B_dir, filename))
        label_path = os.path.abspath(os.path.join(label_dir, filename))
        missing = []
        if not os.path.isfile(A_path):
            missing.append('A')
        if not os.path.isfile(B_path):
            missing.append('B')
        if not os.path.isfile(label_path):
            missing.append('label')

        if not missing:
            image_triplets.append((A_path, B_path, label_path))
        else:
            raise FileNotFoundError(
                f"Missing {', '.join(missing)} image(s) for {filename!r} in {list_file}; "
                "refusing to silently change the dataset split"
            )

    if not image_triplets:
        raise ValueError(f"No samples listed in {list_file}")
    return image_triplets


class SyncTransform:
    """Synchronized image and mask transforms."""

    def __init__(self, image_size, stage='train', scale_range=None, p_rot90=0.5, p_hflip=0.5, p_vflip=0.25,
                 component_safe=False, component_retries=16, ensure_fg=False, is_scaled=False):
        # SyncTransform initialization
        self.image_size = image_size
        self.stage = stage

        if scale_range is None:
            scale_range = (1.0, 1.0) if is_scaled else (1.0, 1.0)
        self.scale_range = scale_range

        self.component_safe = component_safe
        self.component_retries = component_retries
        self.ensure_fg = ensure_fg

        self.p_rot90 = p_rot90
        self.p_hflip = p_hflip
        self.p_vflip = p_vflip

    def __call__(self, image_A: Image.Image, image_B: Image.Image, mask: Image.Image):
        """Apply the same sampled geometry to A, B and the categorical mask."""
        A = F.to_tensor(image_A)
        B = F.to_tensor(image_B)
        M = F.to_tensor(mask)


        if self.stage == 'train':
            A, B, M = self._train(A, B, M)
        else:
            A, B, M = self._eval(A, B, M)

        return A, B, M

    def _train(self, A, B, M):
        # Training transforms
        Ht, Wt = self.image_size

        s_min, s_max = self.scale_range
        s = random.uniform(s_min, s_max)
        new_h, new_w = max(int(Ht * s), Ht), max(int(Wt * s), Wt)

        A = F.resize(A, (new_h, new_w), interpolation=InterpolationMode.BILINEAR)
        B = F.resize(B, (new_h, new_w), interpolation=InterpolationMode.BILINEAR)
        M = F.resize(M, (new_h, new_w), interpolation=InterpolationMode.NEAREST)

        # 2) crop
        if self.component_safe and (new_h > Ht or new_w > Wt):
            i, j = self._sample_component_safe_coords(M, Ht, Wt)
            h, w = Ht, Wt
        else:
            i, j, h, w = transforms.RandomCrop.get_params(A, output_size=(Ht, Wt))

        A = F.crop(A, i, j, h, w)
        B = F.crop(B, i, j, h, w)
        M = F.crop(M, i, j, h, w)

        # 3) random 90-degree rotation
        if random.random() < self.p_rot90:
            k = random.choice([0, 1, 2, 3])
            if k:
                angle = 90 * k
                A = F.rotate(A, angle, interpolation=InterpolationMode.BILINEAR, expand=False, fill=0)
                B = F.rotate(B, angle, interpolation=InterpolationMode.BILINEAR, expand=False, fill=0)
                M = F.rotate(M, angle, interpolation=InterpolationMode.NEAREST,  expand=False, fill=0)

        # 4) flips
        if random.random() < self.p_hflip:
            A = F.hflip(A); B = F.hflip(B); M = F.hflip(M)
        if random.random() < self.p_vflip:
            A = F.vflip(A); B = F.vflip(B); M = F.vflip(M)

        return A, B, M

    def _eval(self, A, B, M):
        # Evaluation transforms
        Ht, Wt = self.image_size
        A = F.resize(A, (Ht, Wt), interpolation=InterpolationMode.BILINEAR)
        B = F.resize(B, (Ht, Wt), interpolation=InterpolationMode.BILINEAR)
        M = F.resize(M, (Ht, Wt), interpolation=InterpolationMode.NEAREST)
        return A, B, M

    def _sample_component_safe_coords(self, M: torch.Tensor, out_h: int, out_w: int):
        """Try crops without foreground on their border, then use a random crop."""
        mb = (M.mean(dim=0) > 0.5).to(torch.uint8)

        H, W = mb.shape
        max_i, max_j = H - out_h, W - out_w
        if max_i < 0 or max_j < 0:
            return 0, 0
        for _ in range(self.component_retries):
            i = random.randint(0, max_i)
            j = random.randint(0, max_j)
            crop = mb[i:i+out_h, j:j+out_w]

            if crop[0, :].any(): continue
            if crop[-1, :].any():    continue
            if crop[:, 0].any():     continue
            if crop[:, -1].any():    continue

            if self.ensure_fg and crop.sum().item() == 0:
                continue
            return i, j

        i = random.randint(0, max_i)
        j = random.randint(0, max_j)
        return i, j


def configured_spatial_transform(dataset_config, stage):
    """Keep the release path deterministic unless synchronized augmentation is explicit."""
    image_size = (dataset_config.image_size, dataset_config.image_size)
    augmentation = getattr(dataset_config, 'augmentation', None)
    if augmentation is None or augmentation is False:
        options = {}
    elif isinstance(augmentation, dict):
        options = augmentation
    elif hasattr(augmentation, '__dict__'):
        options = vars(augmentation)
    else:
        raise ValueError('augmentation must be a mapping with an explicit enabled flag')
    enabled = options.get('enabled', False)
    if not isinstance(enabled, bool):
        raise ValueError('augmentation.enabled must be true or false')
    if stage != 'train' or not enabled:
        return SyncTransform(image_size, stage='eval')
    scale_range = tuple(options.get('scale_range', (1.0, 1.0)))
    if (len(scale_range) != 2 or not all(isinstance(x, (int, float)) for x in scale_range)
            or not 1.0 <= scale_range[0] <= scale_range[1]):
        raise ValueError('augmentation.scale_range must satisfy 1 <= min <= max')
    probabilities = {key: options.get(key, 0.0)
                     for key in ('p_rot90', 'p_hflip', 'p_vflip')}
    if any(not isinstance(value, (int, float)) or not 0 <= value <= 1
           for value in probabilities.values()):
        raise ValueError('augmentation probabilities must be in [0, 1]')
    return SyncTransform(image_size, stage=stage, scale_range=scale_range,
                         component_safe=False, ensure_fg=False, **probabilities)


@Registers.datasets.register_with_name('change_detection_layout')
class ChangeDetectionLayoutDataset(Dataset):
    """
    WHU-CD building-change mask between A and B: white for change, black elsewhere.
    """
    _debug_printed = False

    def __init__(self, dataset_config, stage='train'):
        # ChangeDetectionLayoutDataset initialization
        super().__init__()
        self.image_size = (dataset_config.image_size, dataset_config.image_size)
        self.stage = stage
        self.to_normal = dataset_config.to_normal

        list_dir = os.path.join(dataset_config.dataset_path, 'list')
        A_dir = os.path.join(dataset_config.dataset_path, 'A')
        B_dir = os.path.join(dataset_config.dataset_path, 'B')
        mask_dir = os.path.join(dataset_config.dataset_path, 'label')
        self.image_pairs = get_image_triplets_from_list(list_dir, stage, A_dir, B_dir, mask_dir)

        self.original_length = len(self.image_pairs)
        self._length = self.original_length
        self.transform_original = configured_spatial_transform(dataset_config, stage)
        self.transform_scaled = self.transform_original

    def __len__(self):
        # Entry count
        return self._length

    def __getitem__(self, index):
        # Aligned sample and conditioning data
        if index < 0:
            index += self.original_length
        if not 0 <= index < self.original_length:
            raise IndexError(index)
        real_index = index
        is_scaled = False

        A_path, B_path, mask_path = self.image_pairs[real_index]
        image_name = Path(A_path).stem

        image_A = Image.open(A_path).convert("RGB")
        image_B = Image.open(B_path).convert('RGB')
        mask = Image.open(mask_path).convert('RGB')


        transform = self.transform_scaled if is_scaled else self.transform_original
        image_A, image_B, mask = transform(image_A, image_B, mask)


        if self.to_normal:
            image_A = (image_A - 0.5) * 2.
            image_B = (image_B - 0.5) * 2.
            image_A.clamp_(-1.0, 1.0)
            image_B.clamp_(-1.0, 1.0)

            mask = (mask- 0.5) * 2.
            mask.clamp_(-1.0, 1.0)


        fb_mask = (mask[:1, ...] == 1.0).float()


        # fb_mask is binary in {0, 1}; zero denotes background.
        bg = (fb_mask == 0.0)
        composed = torch.where(bg.expand_as(image_A), image_A, mask)
        control = mask  # Original layout condition.


        if not type(self)._debug_printed:
            try:
                from torch.utils.data import get_worker_info
                wi = get_worker_info()
                is_main_worker = (wi is None) or (wi.id == 0)
            except Exception:
                is_main_worker = True
            if is_main_worker:
                type(self)._debug_printed = True


        # ChangeBridge composed bridge initialization:
        # the source image background is combined with the spatial condition
        # so that the mask/layout information is already present in composed.
        # BBDM source state: source-image background plus layout foreground.
        return dict(image_A=image_A, image_B=image_B, composed=composed,
                    control=control, layout=mask, image_name=image_name, caption='')


@Registers.datasets.register_with_name('change_detection_semantic')
class ChangeDetectionSemanticDataset(Dataset):
    """
    SECOND labels use the post-event (B) class color in changed regions
    (e.g., the building color for vegetation converted to buildings) and white elsewhere.
    """
    _debug_printed = False

    def __init__(self, dataset_config, stage='train'):
        # ChangeDetectionSemanticDataset initialization
        super().__init__()
        self.image_size = (dataset_config.image_size, dataset_config.image_size)
        self.stage = stage
        self.to_normal = dataset_config.to_normal

        list_dir = os.path.join(dataset_config.dataset_path, 'list')
        A_dir = os.path.join(dataset_config.dataset_path, 'A')
        B_dir = os.path.join(dataset_config.dataset_path, 'B')
        mask_dir = os.path.join(dataset_config.dataset_path, 'label')
        self.image_pairs = get_image_triplets_from_list(list_dir, stage, A_dir, B_dir, mask_dir)

        self.original_length = len(self.image_pairs)
        self._length = self.original_length
        self.transform_original = configured_spatial_transform(dataset_config, stage)
        self.transform_scaled = self.transform_original

    def __len__(self):
        # Entry count
        return self._length

    def __getitem__(self, index):
        # Aligned sample and conditioning data
        if index < 0:
            index += self.original_length
        if not 0 <= index < self.original_length:
            raise IndexError(index)
        real_index = index
        is_scaled = False

        A_path, B_path, mask_path = self.image_pairs[real_index]
        image_name = Path(A_path).stem

        image_A = Image.open(A_path).convert("RGB")
        image_B = Image.open(B_path).convert('RGB')
        mask = Image.open(mask_path).convert('RGB')
        transform = self.transform_scaled if is_scaled else self.transform_original
        image_A, image_B, mask = transform(image_A, image_B, mask)

        if self.to_normal:
            image_A = (image_A - 0.5) * 2.
            image_B = (image_B - 0.5) * 2.
            image_A.clamp_(-1.0, 1.0)
            image_B.clamp_(-1.0, 1.0)

            mask = (mask - 0.5) * 2.
            mask.clamp_(-1.0, 1.0)

        is_bg = (mask == 1.0).all(dim=0, keepdim=True)

        fb_mask = (~is_bg).float()

        bg = (fb_mask == 0.0)
        composed = torch.where(bg.expand_as(image_A), image_A, mask)
        control = mask  # Original semantic condition; composed is the BBDM source.

        if not type(self)._debug_printed:
            try:
                from torch.utils.data import get_worker_info
                wi = get_worker_info()
                is_main_worker = (wi is None) or (wi.id == 0)
            except Exception:
                is_main_worker = True
            if is_main_worker:
                type(self)._debug_printed = True

        # Semantic foreground + source background
        return dict(image_A=image_A, image_B=image_B, composed=composed,
                    control=control, layout=mask, image_name=image_name, caption='')


@Registers.datasets.register_with_name('change_detection_text')
class ChangeDetectionTextDataset(Dataset):
    """
    ChangeBridge building corners and road polylines for LEVIR-CC are rendered in cond/.
    These controls yield label/ masks with white buildings and gray roads on black.
    Captions come from LevirCC_Coords.json.
    """
    _debug_printed = False

    def __init__(self, dataset_config, stage='train'):
        # ChangeDetectionTextDataset initialization
        super().__init__()
        self.image_size = (dataset_config.image_size, dataset_config.image_size)
        self.stage = stage
        self.to_normal = dataset_config.to_normal

        list_dir = os.path.join(dataset_config.dataset_path, 'list')
        A_dir = os.path.join(dataset_config.dataset_path, 'A')
        B_dir = os.path.join(dataset_config.dataset_path, 'B')
        mask_dir = os.path.join(dataset_config.dataset_path, 'label')
        self.cond_dir = os.path.join(dataset_config.dataset_path, 'cond')
        self.image_pairs = get_image_triplets_from_list(list_dir, stage, A_dir, B_dir, mask_dir)

        # Keep all non-empty captions; training samples one, evaluation uses the first.
        # All branches share the same keys; only this branch populates caption.
        self.caption_map = {}
        caption_path = os.path.join(dataset_config.dataset_path,
                                     'LevirCC_Coords.json')
        if os.path.isfile(caption_path):
            with open(caption_path, 'r', encoding='utf-8') as f:
                caption_data = json.load(f)
            records = caption_data.get('images', caption_data) if isinstance(caption_data, dict) else caption_data
            if isinstance(records, list):
                for record in records:
                    if not isinstance(record, dict):
                        continue
                    key = record.get('filename', record.get('file_name', record.get('filepath', '')))
                    key = Path(str(key)).stem
                    captions = record.get('captions', record.get('caption', record.get('text', '')))
                    if not captions and isinstance(record.get('sentences'), list):
                        captions = [s.get('raw', '') for s in record['sentences']
                                    if isinstance(s, dict) and s.get('raw')]
                    if isinstance(captions, str):
                        captions = [captions]
                    elif not isinstance(captions, list):
                        captions = []
                    self.caption_map[key] = [text.strip() for text in captions
                                             if isinstance(text, str) and text.strip()]

        self.original_length = len(self.image_pairs)
        self._length = self.original_length
        # Text describes the full image: preserve orientation, extent and object counts.
        # The deterministic path resizes images bilinearly and masks with nearest neighbor.
        self.transform_original = SyncTransform(self.image_size, stage='eval')
        self.transform_scaled = self.transform_original

    def __len__(self):
        # Entry count
        return self._length

    def __getitem__(self, index):
        # Aligned sample and conditioning data
        if index < 0:
            index += self.original_length
        if not 0 <= index < self.original_length:
            raise IndexError(index)
        real_index = index
        is_scaled = False

        A_path, B_path, mask_path = self.image_pairs[real_index]
        image_name = Path(A_path).stem

        image_A = Image.open(A_path).convert("RGB")
        image_B = Image.open(B_path).convert('RGB')
        cond_candidates = sorted(path for path in glob.glob(os.path.join(self.cond_dir, f'{image_name}.*'))
                                 if os.path.isfile(path))
        if not cond_candidates:
            raise FileNotFoundError(f'Condition image for {image_name} not found in {self.cond_dir}')
        if len(cond_candidates) != 1:
            raise ValueError(f'Ambiguous condition images for {image_name}: {cond_candidates}')
        cond = Image.open(cond_candidates[0]).convert('RGB')
        mask = Image.open(mask_path).convert('RGB')
        transform = self.transform_scaled if is_scaled else self.transform_original
        image_A, image_B, mask = transform(image_A, image_B, mask)
        cond = F.to_tensor(cond)
        cond = F.resize(cond, image_A.shape[-2:], interpolation=InterpolationMode.NEAREST)

        if self.to_normal:
            image_A = (image_A - 0.5) * 2.
            image_B = (image_B - 0.5) * 2.
            image_A.clamp_(-1.0, 1.0)
            image_B.clamp_(-1.0, 1.0)

            mask = (mask - 0.5) * 2.
            mask.clamp_(-1.0, 1.0)


        is_bg = (mask == (-1.0 if self.to_normal else 0.0)).all(dim=0, keepdim=True)

        fb_mask = (~is_bg).float()

        bg = (fb_mask == 0.0)
        composed = torch.where(bg.expand_as(image_A), image_A, mask)
        control = (cond - 0.5) * 2.0 if self.to_normal else cond

        if not type(self)._debug_printed:
            try:
                from torch.utils.data import get_worker_info
                wi = get_worker_info()
                is_main_worker = (wi is None) or (wi.id == 0)
            except Exception:
                is_main_worker = True
            if is_main_worker:
                type(self)._debug_printed = True

        # The label defines composed; the separate cond image informs the denoiser.
        captions = self.caption_map.get(image_name, [])
        if not captions:
            raise ValueError(f'No non-empty caption for {image_name}')
        text_raw = random.choice(captions) if self.stage == 'train' else captions[0]
        return dict(image_A=image_A, image_B=image_B, composed=composed,
                    control=control, layout=mask, image_name=image_name, caption=text_raw)
