import torch
import pytorch_lightning as pl

from models.autoencoders.vqgan.model import Encoder, Decoder
from models.autoencoders.vqgan.quantize import VectorQuantizer2 as VectorQuantizer
import importlib


def get_obj_from_str(string, reload=False):
    # Get obj from str
    module, cls = string.rsplit(".", 1)
    if reload:
        module_imp = importlib.import_module(module)
        importlib.reload(module_imp)
    return getattr(importlib.import_module(module, package=None), cls)


def instantiate_from_config(config):
    # Instantiate from config
    if not "target" in config:
        raise KeyError("Expected key `target` to instantiate.")
    if config.__contains__('params'):
        return get_obj_from_str(config["target"])(**vars(config['params']))
    else:
        return get_obj_from_str(config["target"])()


class VQModel(pl.LightningModule):
    # VQModel
    def __init__(self,
                 ddconfig,
                 lossconfig,
                 n_embed,
                 embed_dim,
                 ckpt_path=None,
                 ignore_keys=[],
                 image_key="image",
                 colorize_nlabels=None,
                 monitor=None,
                 remap=None,
                 sane_index_shape=False,  # tell vector quantizer to return indices as bhw
                 ):
        # VQModel initialization
        super().__init__()
        self.image_key = image_key
        self.encoder = Encoder(**vars(ddconfig))
        self.decoder = Decoder(**vars(ddconfig))
        self.loss = instantiate_from_config(vars(lossconfig))
        self.quantize = VectorQuantizer(n_embed, embed_dim, beta=0.25,
                                        remap=remap, sane_index_shape=sane_index_shape)
        self.quant_conv = torch.nn.Conv2d(ddconfig.z_channels, embed_dim, 1)
        self.post_quant_conv = torch.nn.Conv2d(embed_dim, ddconfig.z_channels, 1)
        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)
        self.image_key = image_key
        if colorize_nlabels is not None:
            assert type(colorize_nlabels)==int
            self.register_buffer("colorize", torch.randn(3, colorize_nlabels, 1, 1))
        if monitor is not None:
            self.monitor = monitor

    def init_from_ckpt(self, path, ignore_keys=list()):
        # Init from ckpt
        sd = torch.load(path, map_location="cpu")["state_dict"]
        keys = list(sd.keys())
        for k in keys:
            for ik in ignore_keys:
                if k.startswith(ik):
                    print("Deleting key {} from state_dict.".format(k))
                    del sd[k]
        self.load_state_dict(sd, strict=False)
        print(f"Restored from {path}")

    def encode(self, x):
        # Encode
        h = self.encoder(x)
        h = self.quant_conv(h)
        quant, emb_loss, info = self.quantize(h)
        return quant, emb_loss, info

    def decode(self, quant):
        # Decode
        quant = self.post_quant_conv(quant)
        dec = self.decoder(quant)
        return dec

    def forward(self, input):
        # VQModel forward pass
        quant, diff, _ = self.encode(input)
        dec = self.decode(quant)
        return dec, diff

