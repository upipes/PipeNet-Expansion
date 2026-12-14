import torch
import utility.data_preparation as data_preparation
from regressor import REGRESSOR
import torchvision
import torch.nn as nn
import os

class Baseline(REGRESSOR):
    def __init__(self, opt, **kwargs):
        super().__init__(opt=opt, **kwargs)
        self.attribute = getattr(self, "attribute_new", None)

    def evaluate_weights(self, pred_weights):
        self.unseen_model.fc.weight.data[:, :] = pred_weights[:, : self.input_dim]
        self.unseen_model.fc.bias.data[:] = pred_weights[:, self.input_dim]

        self.ext_model.fc.weight.data[len(self.seenclasses) :, :] = pred_weights[:, : self.input_dim]
        self.ext_model.fc.bias.data[len(self.seenclasses) :] = pred_weights[:, self.input_dim]

        if getattr(self.opt, "zst", True):
            acc_target, acc_zst_unseen = self.val_zst()
            self.acc_target = acc_target
            self.acc_zst_unseen = acc_zst_unseen
            self.acc_unseen_zsl = acc_target
            self.acc_gzsl = acc_target
            self.acc_unseen = acc_target
            self.acc_seen = acc_target.new_zeros(())
            self.H = acc_target.new_zeros(())
        else:
            self.acc_gzsl, self.acc_seen, self.acc_unseen, self.H, self.acc_unseen_zsl = self.val_gzsl()