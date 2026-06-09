import random
import shutil
import warnings
import os
import timm
import math
import sys
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
from datetime import datetime
from models.tensor_cv import save_batch_images, show_batch_images
from models.gconv import GatedConv2d
from models.laplacian import *
import numpy as np
import cv2
from add.canny import *
import matplotlib
import torch
import torch.nn as nn
from torch.nn import init
import torch.nn.functional as F
from functools import partial
from torch.optim import lr_scheduler
import matplotlib.pyplot as plt
import numpy as np
import cv2
import functools
from einops import rearrange
from torchvision import models
# from deeplabv3.deeplab import DeeplabV3


# from deeplabv3.nets.deeplabv3_plus import DeepLab as DeeplabV3

# from compare.FC_EF import Unet
# from compare.FC_Siam_conc import SiamUnet_conc
# from compare.FC_Siam_diff import SiamUnet_diff
# from compare.NestedUNet import NestedUNet
# from compare.SNUNet import SNUNet_ECAM
# from compare.DTCDSCN import CDNet_model
# from compare.HGInet import HGINet,pvt_v2_b2,pvt_v2_b22
# from compare.ChangeFormer import ChangeFormerV6
# from compare.A2Net import A2Net
# from compare.DMINet import DMINet
# from compare.IFNet import DSIFN
# from compare.TFI_GR import TFI_GR
# from compare.DsferNet import MyNet
# from compare.CGNet import CGNet
from . import resnet
# from compare.MobileNet import mobilenet_v2
# from compare.ChangeFormer import EncoderTransformer_v3
from models.CBAM import *
from models.tensor_cv import visualize_feature

import torch
import torch.nn as nn
import torch.nn.functional as F
from .xception import xception
from .mobilenetv2 import mobilenetv2


class MobileNetV2(nn.Module):
    def __init__(self, downsample_factor=8, pretrained=True):
        super(MobileNetV2, self).__init__()
        from functools import partial

        model = mobilenetv2(pretrained)
        self.features = model.features[:-1]

        self.total_idx = len(self.features)
        self.down_idx = [2, 4, 7, 14]

        if downsample_factor == 8:
            for i in range(self.down_idx[-2], self.down_idx[-1]):
                self.features[i].apply(
                    partial(self._nostride_dilate, dilate=2)
                )
            for i in range(self.down_idx[-1], self.total_idx):
                self.features[i].apply(
                    partial(self._nostride_dilate, dilate=4)
                )
        elif downsample_factor == 16:
            for i in range(self.down_idx[-1], self.total_idx):
                self.features[i].apply(
                    partial(self._nostride_dilate, dilate=2)
                )

    def _nostride_dilate(self, m, dilate):
        classname = m.__class__.__name__
        if classname.find('Conv') != -1:
            if m.stride == (2, 2):
                m.stride = (1, 1)
                if m.kernel_size == (3, 3):
                    m.dilation = (dilate // 2, dilate // 2)
                    m.padding = (dilate // 2, dilate // 2)
            else:
                if m.kernel_size == (3, 3):
                    m.dilation = (dilate, dilate)
                    m.padding = (dilate, dilate)

    def forward(self, x):
        low_level_features = self.features[:4](x)
        x = self.features[4:](low_level_features)
        return low_level_features, x

    # -----------------------------------------#


#   ASPP特征提取模块
#   利用不同膨胀率的膨胀卷积进行特征提取
# -----------------------------------------#
class ASPP(nn.Module):
    def __init__(self, dim_in, dim_out, rate=1, bn_mom=0.1):
        super(ASPP, self).__init__()
        self.branch1 = nn.Sequential(
            nn.Conv2d(dim_in, dim_out, 1, 1, padding=0, dilation=rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.branch2 = nn.Sequential(
            nn.Conv2d(dim_in, dim_out, 3, 1, padding=6 * rate, dilation=6 * rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(dim_in, dim_out, 3, 1, padding=12 * rate, dilation=12 * rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.branch4 = nn.Sequential(
            nn.Conv2d(dim_in, dim_out, 3, 1, padding=18 * rate, dilation=18 * rate, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )
        self.branch5_conv = nn.Conv2d(dim_in, dim_out, 1, 1, 0, bias=True)
        self.branch5_bn = nn.BatchNorm2d(dim_out, momentum=bn_mom)
        self.branch5_relu = nn.ReLU(inplace=True)

        self.conv_cat = nn.Sequential(
            nn.Conv2d(dim_out * 5, dim_out, 1, 1, padding=0, bias=True),
            nn.BatchNorm2d(dim_out, momentum=bn_mom),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        [b, c, row, col] = x.size()
        # -----------------------------------------#
        #   一共五个分支
        # -----------------------------------------#
        conv1x1 = self.branch1(x)
        conv3x3_1 = self.branch2(x)
        conv3x3_2 = self.branch3(x)
        conv3x3_3 = self.branch4(x)
        # -----------------------------------------#
        #   第五个分支，全局平均池化+卷积
        # -----------------------------------------#
        global_feature = torch.mean(x, 2, True)
        global_feature = torch.mean(global_feature, 3, True)
        global_feature = self.branch5_conv(global_feature)
        global_feature = self.branch5_bn(global_feature)
        global_feature = self.branch5_relu(global_feature)
        global_feature = F.interpolate(global_feature, (row, col), None, 'bilinear', True)

        # -----------------------------------------#
        #   将五个分支的内容堆叠起来
        #   然后1x1卷积整合特征。
        # -----------------------------------------#
        feature_cat = torch.cat([conv1x1, conv3x3_1, conv3x3_2, conv3x3_3, global_feature], dim=1)
        result = self.conv_cat(feature_cat)
        return result


class DeepLab(nn.Module):
    def __init__(self, num_classes, backbone="mobilenet", pretrained=True, downsample_factor=16):
        super(DeepLab, self).__init__()
        if backbone == "xception":
            # ----------------------------------#
            #   获得两个特征层
            #   浅层特征    [128,128,256]
            #   主干部分    [30,30,2048]
            # ----------------------------------#
            self.backbone = xception(downsample_factor=downsample_factor, pretrained=pretrained)
            in_channels = 2048
            low_level_channels = 256
        elif backbone == "mobilenet":
            # ----------------------------------#
            #   获得两个特征层
            #   浅层特征    [128,128,24]
            #   主干部分    [30,30,320]
            # ----------------------------------#
            self.backbone = MobileNetV2(downsample_factor=downsample_factor, pretrained=pretrained)
            in_channels = 320
            low_level_channels = 24
        else:
            raise ValueError('Unsupported backbone - `{}`, Use mobilenet, xception.'.format(backbone))

        # -----------------------------------------#
        #   ASPP特征提取模块
        #   利用不同膨胀率的膨胀卷积进行特征提取
        # -----------------------------------------#
        self.aspp = ASPP(dim_in=in_channels, dim_out=256, rate=16 // downsample_factor)

        # ----------------------------------#
        #   浅层特征边
        # ----------------------------------#
        self.shortcut_conv = nn.Sequential(
            nn.Conv2d(low_level_channels, 48, 1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True)
        )

        self.cat_conv = nn.Sequential(
            nn.Conv2d(48 + 256, 256, 3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),

            nn.Conv2d(256, 256, 3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            nn.Dropout(0.1),
        )
        self.cls_conv = nn.Conv2d(256, num_classes, 1, stride=1)

    def forward(self, x):
        H, W = x.size(2), x.size(3)
        # -----------------------------------------#
        #   获得两个特征层
        #   low_level_features: 浅层特征-进行卷积处理
        #   x : 主干部分-利用ASPP结构进行加强特征提取
        # -----------------------------------------#
        low_level_features, x = self.backbone(x)
        x = self.aspp(x)
        low_level_features = self.shortcut_conv(low_level_features)

        # -----------------------------------------#
        #   将加强特征边上采样
        #   与浅层特征堆叠后利用卷积进行特征提取
        # -----------------------------------------#
        x = F.interpolate(x, size=(low_level_features.size(2), low_level_features.size(3)), mode='bilinear',
                          align_corners=True)
        x = self.cat_conv(torch.cat((x, low_level_features), dim=1))
        x = self.cls_conv(x)
        x = F.interpolate(x, size=(H, W), mode='bilinear', align_corners=True)
        return x

    def detect_tensor(self, x):
        """适配 Trainer 的预测接口"""
        # 1. 获得原始输出 (Logits)
        out = self.forward(x)
        # 2. 通过 argmax 获得单通道掩码 [B, 1, H, W]
        mask = torch.argmax(out, dim=1, keepdim=True)
        return out, mask


class TwoLayerConv2d(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__(nn.Conv2d(in_channels, in_channels, kernel_size=kernel_size,
                                   padding=kernel_size // 2, stride=1, bias=False),
                         nn.BatchNorm2d(in_channels),
                         nn.ReLU(),
                         nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size,
                                   padding=kernel_size // 2, stride=1)
                         )


# 尺度变换
def resize(input,
           size=None,
           scale_factor=None,
           mode='nearest',
           align_corners=None,
           warning=True):
    if warning:
        if size is not None and align_corners:
            input_h, input_w = tuple(int(x) for x in input.shape[2:])
            output_h, output_w = tuple(int(x) for x in size)
            if output_h > input_h or output_w > output_h:
                if ((output_h > 1 and output_w > 1 and input_h > 1
                     and input_w > 1) and (output_h - 1) % (input_h - 1)
                        and (output_w - 1) % (input_w - 1)):
                    warnings.warn(
                        f'When align_corners={align_corners}, '
                        'the output would more aligned if '
                        f'input size {(input_h, input_w)} is `x+1` and '
                        f'out size {(output_h, output_w)} is `nx+1`')
    return F.interpolate(input, size, scale_factor, mode, align_corners)


#########Difference Enhancement Module###########

class h_sigmoid(nn.Module):
    def __init__(self, inplace=True):
        super(h_sigmoid, self).__init__()
        self.relu = nn.ReLU6(inplace=inplace)

    def forward(self, x):
        return self.relu(x + 3) / 6


class h_swish(nn.Module):
    def __init__(self, inplace=True):
        super(h_swish, self).__init__()
        self.sigmoid = h_sigmoid(inplace=inplace)

    def forward(self, x):
        return x * self.sigmoid(x)


class CoordAtt(nn.Module):
    def __init__(self, inp, oup, reduction=32):
        super(CoordAtt, self).__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        mip = max(8, inp // reduction)

        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = h_swish()

        self.conv_h = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        n, c, h, w = x.size()
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)

        y = torch.cat([x_h, x_w], dim=2)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)

        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()
        a_h = a_h.expand(-1, -1, h, w)
        a_w = a_w.expand(-1, -1, h, w)

        # out = identity * a_w * a_h

        return a_w, a_h


def kernel_size(in_channel):
    """Compute kernel size for one dimension convolution in eca-net"""
    k = int((math.log2(in_channel) + 1) // 2)  # parameters from ECA-net
    if k % 2 == 0:
        return k + 1
    else:
        return k

class Double_conv(nn.Module):  #双卷积模块
    def __init__(self, in_ch, out_ch):
        super(Double_conv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x = self.conv(x)
        return x





class ConvLayer(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super(ConvLayer, self).__init__()
        #         reflection_padding = kernel_size // 2
        #         self.reflection_pad = nn.ReflectionPad2d(reflection_padding)
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)

    def forward(self, x):
        #         out = self.reflection_pad(x)
        out = self.conv2d(x)
        return out


class ResidualBlock(torch.nn.Module):
    def __init__(self, channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = ConvLayer(channels, channels, kernel_size=3, stride=1, padding=1)
        self.conv2 = ConvLayer(channels, channels, kernel_size=3, stride=1, padding=1)
        self.relu = nn.ReLU()

    def forward(self, x):
        residual = x
        out = self.relu(self.conv1(x))
        out = self.conv2(out) * 0.1
        out = torch.add(out, residual)
        return out


class ChannelAttention(nn.Module):
    def __init__(self, in_channels, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(in_channels, in_channels // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_channels // ratio, in_channels, 1, bias=False)
        self.sigmod = nn.Sigmoid()

    def forward(self, x):
        avg_pool_out = self.avg_pool(x)
        max_out_out = self.max_pool(x)
        avg_out = self.fc2(self.relu1(self.fc1(avg_pool_out)))
        max_out = self.fc2(self.relu1(self.fc1(max_out_out)))
        # avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        # max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmod(out)


class FFAM2(nn.Module):
    '''
    最新版本的FFAM 4.21
    '''

    def __init__(self, channel_L, channel_H):
        super(FFAM2, self).__init__()

        self.conv1 = nn.Conv2d(in_channels=channel_H, out_channels=channel_L, kernel_size=1, stride=1, padding=0)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

        self.conv = nn.Conv2d(in_channels=2 * channel_L, out_channels=channel_L, kernel_size=1, stride=1, padding=0)
        self.BN = nn.BatchNorm2d(channel_L)
        self.relu = nn.ReLU(inplace=True)
        self.ca = ChannelAttention(in_channels=channel_L, ratio=16)

    def forward(self, f_low, f_high):
        # _,c,h,w = f_low.shape
        # f4上采样，通道数变成原来的1/2,长宽变为原来的2倍
        f_high = self.relu(self.BN(self.conv1(self.up(f_high))))

        f_cat = f_high + f_low

        adaptive_w = self.ca(f_cat)

        out = f_low * adaptive_w + f_high * (1 - adaptive_w)  # B,C_l,h,w
        return out


class CatUP(nn.Module):
    def __init__(self, channel_L, channel_H):
        super(CatUP, self).__init__()

        self.conv1 = nn.Conv2d(in_channels=channel_H, out_channels=channel_L, kernel_size=1, stride=1, padding=0)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

        self.Conv = nn.Sequential(
            nn.Conv2d(channel_L + channel_H, channel_L, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(channel_L),
            nn.ReLU(),
            nn.Conv2d(channel_L, channel_L, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(channel_L),
        )
        self.sigmod = nn.Sigmoid()
        self.ca = ChannelAttention(in_channels=channel_L, ratio=16)

    def forward(self, f_low, f_high):
        # _,c,h,w = f_low.shape
        # f4上采样，通道数变成原来的1/2,长宽变为原来的2倍
        f_high = self.up(f_high)

        f_cat = torch.cat((f_low, f_high), dim=1)
        out = self.Conv(f_cat)

        att = self.ca(out)
        output = att * out

        return output


class SupervisedAttentionModule(nn.Module):
    def __init__(self, mid_d):
        super(SupervisedAttentionModule, self).__init__()
        self.mid_d = mid_d

        self.cbam = CBAM(channel=self.mid_d)

        self.conv2 = nn.Sequential(
            nn.Conv2d(self.mid_d, self.mid_d, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(self.mid_d),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        context = self.cbam(x)

        x_out = self.conv2(context)

        return x_out


###############################################################################
# Helper Functions
###############################################################################

def get_scheduler(optimizer, args):
    """Return a learning rate scheduler
    Parameters:
        optimizer          -- the optimizer of the network
        args (option class) -- stores all the experiment flags; needs to be a subclass of BaseOptions．　
                              opt.lr_policy is the name of learning rate policy: linear | step | plateau | cosine
    For 'linear', we keep the same learning rate for the first <opt.niter> epochs
    and linearly decay the rate to zero over the next <opt.niter_decay> epochs.
    For other schedulers (step, plateau, and cosine), we use the default PyTorch schedulers.
    See https://pytorch.org/docs/stable/optim.html for more details.
    """
    if args.lr_policy == 'linear':
        def lambda_rule(epoch):
            lr_l = 1.0 - epoch / float(args.max_epochs + 1)
            return lr_l

        scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda_rule)
    elif args.lr_policy == 'step':
        step_size = args.max_epochs // 3
        # args.lr_decay_iters
        scheduler = lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=0.1)
    else:
        return NotImplementedError('learning rate policy [%s] is not implemented', args.lr_policy)
    return scheduler


class Identity(nn.Module):
    def forward(self, x):
        return x


def get_norm_layer(norm_type='instance'):
    """Return a normalization layer
    Parameters:
        norm_type (str) -- the name of the normalization layer: batch | instance | none
    For BatchNorm, we use learnable affine parameters and track running statistics (mean/stddev).
    For InstanceNorm, we do not use learnable affine parameters. We do not track running statistics.
    """
    if norm_type == 'batch':
        norm_layer = functools.partial(nn.BatchNorm2d, affine=True, track_running_stats=True)
    elif norm_type == 'instance':
        norm_layer = functools.partial(nn.InstanceNorm2d, affine=False, track_running_stats=False)
    elif norm_type == 'none':
        norm_layer = lambda x: Identity()
    else:
        raise NotImplementedError('normalization layer [%s] is not found' % norm_type)
    return norm_layer


def init_weights(net, init_type='normal', init_gain=0.02):
    """Initialize network weights.
    Parameters:
        net (network)   -- network to be initialized
        init_type (str) -- the name of an initialization method: normal | xavier | kaiming | orthogonal
        init_gain (float)    -- scaling factor for normal, xavier and orthogonal.
    We use 'normal' in the original pix2pix and CycleGAN paper. But xavier and kaiming might
    work better for some applications. Feel free to try yourself.
    """

    def init_func(m):  # define the initialization function
        classname = m.__class__.__name__
        if hasattr(m, 'weight') and (classname.find('Conv') != -1 or classname.find('Linear') != -1):
            if init_type == 'normal':
                init.normal_(m.weight.data, 0.0, init_gain)
            elif init_type == 'xavier':
                init.xavier_normal_(m.weight.data, gain=init_gain)
            elif init_type == 'kaiming':
                init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
            elif init_type == 'orthogonal':
                init.orthogonal_(m.weight.data, gain=init_gain)
            else:
                raise NotImplementedError('initialization method [%s] is not implemented' % init_type)
            if hasattr(m, 'bias') and m.bias is not None:
                init.constant_(m.bias.data, 0.0)
        elif classname.find(
                'BatchNorm2d') != -1:  # BatchNorm Layer's weight is not a matrix; only normal distribution applies.
            init.normal_(m.weight.data, 1.0, init_gain)
            init.constant_(m.bias.data, 0.0)

    print('initialize network with %s' % init_type)
    net.apply(init_func)  # apply the initialization function <init_func>


def init_net(net, init_type='normal', init_gain=0.02, gpu_ids=[]):
    """Initialize a network: 1. register CPU/GPU device (with multi-GPU support); 2. initialize the network weights
    Parameters:
        net (network)      -- the network to be initialized
        init_type (str)    -- the name of an initialization method: normal | xavier | kaiming | orthogonal
        gain (float)       -- scaling factor for normal, xavier and orthogonal.
        gpu_ids (int list) -- which GPUs the network runs on: e.g., 0,1,2
    Return an initialized network.
    """
    if len(gpu_ids) > 0:
        assert (torch.cuda.is_available())
        net.to(gpu_ids[0])
        if len(gpu_ids) > 1:
            net = torch.nn.DataParallel(net, gpu_ids)  # multi-GPUs
    init_weights(net, init_type, init_gain=init_gain)
    return net


def define_G(args, init_type='normal', init_gain=0.02, gpu_ids=[]):
    # 不管 args.net_G 是什么，都直接初始化 PublicChangeNet
    net = PublicChangeNet(args, input_nc=3, output_nc=2)
    return init_net(net, init_type, init_gain, gpu_ids)


###############################################################################
# main Functions
###############################################################################


class BasicConv2d(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1):
        super(BasicConv2d, self).__init__()

        self.conv = nn.Conv2d(in_planes, out_planes,
                              kernel_size=kernel_size, stride=stride,
                              padding=padding, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(out_planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class AttentionModule(nn.Module):
    def __init__(self, in_dim, out_dim):
        super(AttentionModule, self).__init__()
        self.query = nn.Conv2d(in_dim, out_dim, kernel_size=1)
        self.key = nn.Conv2d(in_dim, out_dim, kernel_size=1)
        self.value = nn.Conv2d(in_dim, out_dim, kernel_size=1)
        self.softmax = nn.Softmax(dim=-1)
        self.scale = out_dim ** 0.5

    def forward(self, x, diff):
        # Q, K, V
        Q = self.query(x)  # [B, C', H, W]
        K = self.key(diff)  # [B, C', H, W]
        V = self.value(diff)  # [B, C', H, W]

        # Flatten H and W
        B, C, H, W = Q.shape
        Q = Q.view(B, C, -1)  # [B, C, H*W]
        K = K.view(B, C, -1)  # [B, C, H*W]
        V = V.view(B, C, -1)  # [B, C, H*W]

        # Compute attention
        attn = torch.bmm(Q.permute(0, 2, 1), K) / self.scale  # [B, H*W, H*W]
        attn = self.softmax(attn)  # Apply softmax
        out = torch.bmm(V, attn.permute(0, 2, 1))  # [B, C, H*W]

        # Reshape back to [B, C, H, W]
        out = out.view(B, C, H, W)
        return out


class AdaptiveMaskGate(nn.Module):
    def __init__(self, in_channels):
        super(AdaptiveMaskGate, self).__init__()
        self.conv_mask = nn.Conv2d(1, in_channels, kernel_size=1)
        self.conv_feat = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.conv_gate = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, feature_map, auxiliary_mask):
        """
        feature_map: [B, C, H, W]  # 变化检测特征
        auxiliary_mask: [B, 1, H', W']  # 耕地掩码（可能与 feature_map 形状不同）
        """
        # 调整 auxiliary_mask 大小，使其匹配 feature_map 的 H 和 W
        auxiliary_mask = F.interpolate(auxiliary_mask, size=feature_map.shape[2:], mode='bilinear', align_corners=False)

        mask_embed = self.conv_mask(auxiliary_mask)  #
        feat_embed = self.conv_feat(feature_map)  #
        gate = self.conv_gate(mask_embed + feat_embed)  #
        gate = self.sigmoid(gate)  #
        gated_feature = feature_map * gate  #
        return gated_feature





class MaskGate(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(MaskGate, self).__init__()
        self.gated_conv = GatedConv2d(in_channels, out_channels, kernel_size, stride, padding, activation='lrelu',
                                      norm='in')

    def forward(self, x, auxiliary_mask):
        # auxiliary_mask 需要调整大小，使其与 x 形状匹配
        auxiliary_mask_resized = F.interpolate(auxiliary_mask, size=x.shape[2:], mode='bilinear', align_corners=False)

        # 通过门控机制控制 x
        return self.gated_conv(x * auxiliary_mask_resized)

# class CoordinateAttention(nn.Module):
#     def __init__(self, inp, oup, reduction=32):
#         super(CoordinateAttention, self).__init__()
#         self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
#         self.pool_w = nn.AdaptiveAvgPool2d((1, None))
#         mip = max(8, inp // reduction)
#         self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
#         self.bn1 = nn.BatchNorm2d(mip)
#         self.act = h_swish()
#         self.conv_h = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
#         self.conv_w = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
#
#     def forward(self, x):
#         identity = x
#         n, c, h, w = x.size()
#         x_h = self.pool_h(x)
#         x_w = self.pool_w(x).permute(0, 1, 3, 2)
#         y = torch.cat([x_h, x_w], dim=2)
#         y = self.conv1(y)
#         y = self.bn1(y)
#         y = self.act(y)
#         x_h, x_w = torch.split(y, [h, w], dim=2)
#         x_w = x_w.permute(0, 1, 3, 2)
#         a_h = self.conv_h(x_h).sigmoid()
#         a_w = self.conv_w(x_w).sigmoid()
#         return identity * a_w * a_h

class Channel_Attention(nn.Module):
    def __init__(self, in_ch, reduction=16):
        super(Channel_Attention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1   = nn.Conv2d(in_ch, in_ch // reduction, 1, bias=False)
        self.relu1 = nn.ReLU(inplace=True)
        self.fc2   = nn.Conv2d(in_ch // reduction, in_ch, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = self.avg_pool(x)
        max = self.max_pool(x)
        avg = self.fc2(self.relu1(self.fc1(avg)))
        max = self.fc2(self.relu1(self.fc1(max)))
        out = avg + max
        out = self.sigmoid(out)
        return out

class Spatial_Attention(nn.Module):
    def __init__(self, kernel_size=7):
        super(Spatial_Attention, self).__init__()
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        out = self.conv1(out)
        out = self.sigmoid(out)
        return out

class CBAM_Attention(nn.Module):
    def __init__(self, in_ch, reduction=16):
        super(CBAM_Attention, self).__init__()
        self.cha = Channel_Attention(in_ch, reduction=reduction)
        self.spa = Spatial_Attention()
        self.conv = nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1,groups=in_ch,bias=False)
        self.bn = nn.BatchNorm2d(in_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.cha(x) * x
        out = self.bn(self.conv(out))+out
        out = self.spa(out) * out
        out = self.relu(out)
        return out

class FFAM_Optimized(nn.Module):
    def __init__(self, channel_L, channel_H):
        super(FFAM_Optimized, self).__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv_fuse = nn.Sequential(
            nn.Conv2d(channel_L + channel_H, channel_L, kernel_size=3, padding=1),
            nn.BatchNorm2d(channel_L),
            nn.ReLU(inplace=True)
        )
        self.ca = CBAM_Attention(channel_L, channel_L)

    def forward(self, f_low, f_high):
        f_high_up = self.up(f_high)
        # 针对 PVT 特征图尺寸可能不完全匹配的情况进行 resize 对齐
        if f_high_up.shape[2:] != f_low.shape[2:]:
            f_high_up = F.interpolate(f_high_up, size=f_low.shape[2:], mode='bilinear', align_corners=True)

        f_combined = torch.cat([f_low, f_high_up], dim=1)
        f_out = self.conv_fuse(f_combined)
        return self.ca(f_out)


# ==========================================
# 3. 改进后的注意力监督模块 (方案 B: 坐标注意力)
# ==========================================
class SAM_Optimized(nn.Module):
    def __init__(self, in_d):
        super(SAM_Optimized, self).__init__()
        self.coord_att = CBAM_Attention(in_d, in_d)
        self.conv = nn.Sequential(
            nn.Conv2d(in_d, in_d, kernel_size=3, padding=1),
            nn.BatchNorm2d(in_d),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(self.coord_att(x))





class SegModule_New(nn.Module):
    def __init__(self, stage_dims):
        super().__init__()
        self.stage_dims = stage_dims

        # 逐层融合器
        self.FFAM3 = FFAM_Optimized(stage_dims[2], stage_dims[3])
        self.FFAM2 = FFAM_Optimized(stage_dims[1], stage_dims[2])
        self.FFAM1 = FFAM_Optimized(stage_dims[0], stage_dims[1])

        # 坐标注意力监督
        self.sam_p4 = SAM_Optimized(stage_dims[3])
        self.sam_p3 = SAM_Optimized(stage_dims[2])
        self.sam_p2 = SAM_Optimized(stage_dims[1])
        self.sam_p1 = SAM_Optimized(stage_dims[0])

        # 聚合特征输出头 (统一聚合到 stage_dims[0])
        self.conv1_up = nn.Conv2d(stage_dims[0], 64, kernel_size=1)
        self.conv2_up = nn.Conv2d(stage_dims[1], 64, kernel_size=1)
        self.conv3_up = nn.Conv2d(stage_dims[2], 64, kernel_size=1)
        self.conv4_up = nn.Conv2d(stage_dims[3], 64, kernel_size=1)
        self.conv_final = nn.Conv2d(64, 2, kernel_size=1)

    def forward(self, features):
        f0, f1, f2, f3 = features  # PVT 分别是 1/4, 1/8, 1/16, 1/32 尺寸

        p4 = self.sam_p4(f3)
        p3 = self.sam_p3(self.FFAM3(f2, p4))
        p2 = self.sam_p2(self.FFAM2(f1, p3))
        p1 = self.sam_p1(self.FFAM1(f0, p2))

        # 特征聚合输出 (对齐到 p1 的 128x128 尺度)
        fused = self.conv1_up(p1) + \
                F.interpolate(self.conv2_up(p2), size=p1.shape[2:], mode='bilinear') + \
                F.interpolate(self.conv3_up(p3), size=p1.shape[2:], mode='bilinear') + \
                F.interpolate(self.conv4_up(p4), size=p1.shape[2:], mode='bilinear')

        # 最终语义分割图上采样回 512x512
        final_seg = F.interpolate(self.conv_final(fused), size=(512, 512), mode='bilinear', align_corners=True)

        return [p1, p2, p3, p4], final_seg



class mf_att(nn.Module):
    def __init__(self, in_channels, bias=False): # 🚀 修改参数：只传入通道数
        super(mf_att, self).__init__()
        # 让卷积作用在通道维上
        self.conv1 = nn.Conv1d(in_channels, in_channels, kernel_size=1)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(in_channels, in_channels, kernel_size=1, bias=bias)

    def forward(self, x):
        # x shape: [B, C, N]
        h = self.conv1(x)
        h = h - x # 残差
        h = self.relu(self.conv2(h))
        return h


class MFRM(nn.Module):
    def __init__(self, num_state):
        super().__init__()
        self.num_state = num_state

        self.max_pool = nn.AdaptiveAvgPool2d(1)  # 改为平均池化，梯度更平滑
        self.mlp = nn.Sequential(
            nn.Conv2d(num_state, num_state // 16, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_state // 16, num_state, 1, bias=False),
            nn.Sigmoid()  # 显式 Sigmoid
        )

        self.mf_att_layer = mf_att(num_state)

        # 🚀 新增：残差分支的调整层（保证恒等映射的质量）
        self.res_conv = nn.Conv2d(num_state, num_state, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(num_state)

    def forward(self, d):
        # identity 路径
        identity = d

        n, c, h, w = d.size()

        # 1. 空间精炼路径 (Spatial Refinement)
        d_out = d.view(n, c, -1)
        feat_refined = self.mf_att_layer(d_out)
        maps = feat_refined.view(n, c, h, w)

        # 2. 通道注意力路径 (Channel Excitation)
        # 🚀 改进：让 att 同时作用于 maps 和 identity
        att = self.mlp(self.max_pool(d))

        # 3. 🚀 改进后的残差连接：门控融合
        # 让模型决定保留多少原始特征，吸收多少精炼特征
        out = maps * att

        # 最终输出：(精炼特征 * 权重) + 原始输入
        # 这种写法在级联中能有效防止梯度消失
        return self.bn(out + identity)

# class HybridMaskGate(nn.Module):
#     def __init__(self, in_channels, use_residual=True):
#         super(HybridMaskGate, self).__init__()
#         self.use_residual = use_residual
#
#         self.soft_att = nn.Sequential(
#             nn.Conv2d(1, in_channels, kernel_size=1),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(in_channels, in_channels, kernel_size=1),
#             nn.Sigmoid()
#         )
#
#         self.binary_gate = nn.Conv2d(1, 1, kernel_size=1)
#
#         self.feature_proj = nn.Conv2d(in_channels, in_channels, kernel_size=1)
#
#     def forward(self, feature_map, soft_mask, binary_mask):
#         """
#         feature_map:   [B, C, H, W]
#         soft_mask:     [B, 1, H', W']  # 概率图（DeepLab输出）
#         binary_mask:   [B, 1, H', W']  # 二值图（阈值化后）
#         """
#
#         soft_mask = F.interpolate(soft_mask, size=feature_map.shape[2:], mode='bilinear', align_corners=False)
#         binary_mask = F.interpolate(binary_mask, size=feature_map.shape[2:], mode='nearest')
#
#         att_map = self.soft_att(soft_mask)  # [B, C, H, W]
#
#         binary_gate = (binary_mask > 0.5).float()  # 保证是 0/1
#
#         proj_feat = self.feature_proj(feature_map)
#
#         gated_feat = proj_feat * att_map * binary_gate
#
#         if self.use_residual:
#             gated_feat = gated_feat + feature_map
#
#         return gated_feat

class HybridMaskGate(nn.Module):
    def __init__(self, in_channels, use_residual=True, alpha=0.4):  # 🚀 略微调高 alpha
        super(HybridMaskGate, self).__init__()
        self.use_residual = use_residual
        self.alpha = alpha

        # 改进1：多尺度掩码编码 (增强对农田边界的感知)
        self.mask_encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, in_channels, kernel_size=1),
            nn.Sigmoid()
        )

        # 改进2：特征重构支路 (加上 BatchNorm 稳定级联后的数值分布)
        self.feature_proj = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, 1, bias=False),
            nn.BatchNorm2d(in_channels)
        )

    def forward(self, feature_map, soft_mask, binary_mask=None):
        # 1. 尺寸对齐
        soft_mask = F.interpolate(soft_mask, size=feature_map.shape[2:], mode='bilinear', align_corners=True)

        # 2. 生成农田注意力权重 (att_map 代表语义上的农田可信度)
        att_map = self.mask_encoder(soft_mask)

        # 3. 特征投影
        proj_feat = self.feature_proj(feature_map)

        # 4. 🚀 改进的混合门控公式
        # 原逻辑：proj_feat * (alpha + gate)
        # 改进逻辑：利用 (1-mask) 保留基础特征，mask 强化变化特征
        # 这样即使 mask 预测非农田，也会保留一部分基础信号流，防止梯度消失

        gate = att_map * soft_mask.expand_as(att_map)
        # 将 alpha 作为一个基础通过率，gate 作为一个增益
        gated_feat = proj_feat * gate + feature_map * self.alpha

        # 5. 🚀 强制残差连接（级联架构必备）
        if self.use_residual:
            return F.relu(gated_feat + feature_map, inplace=True)

        return F.relu(gated_feat, inplace=True)


class DFM(nn.Module):  # DFFM：增强版双分支特征融合模块
    def __init__(self, in_ch, out_ch):
        super(DFM, self).__init__()
        self.avgpool = nn.AdaptiveAvgPool2d(1)

        # 1. 支路1：x1 的自特征提取
        self.conv_S1 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(True),
            nn.Conv2d(out_ch, out_ch, kernel_size=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(True),
        )
        self.conv_s2 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(True),
        )
        self.conv_s3 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(True),
        )

        # 2. 支路2：x2 的自特征提取与通道对齐
        self.conv_align_x2 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(True),
        )
        self.conv_c1 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(True),
        )
        self.conv_c2 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(True),
        )

        # 3. 🚀 改进：显式差异路径 (Absolute Difference Path)
        # 它可以捕捉 x1, x2 之间的原始剧烈波动
        self.conv_diff = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(True),
        )

        # 4. 支路3：交互融合路径
        # 🚀 输入通道改为 in_ch * 3 (x1, x2, 以及 abs_diff)
        self.conv_fuse = nn.Sequential(
            nn.Conv2d(in_ch * 3, out_ch * 2, kernel_size=1),
            nn.BatchNorm2d(out_ch * 2),
            nn.ReLU(True),
            nn.Dropout(p=0.2),
            nn.Conv2d(out_ch * 2, out_ch, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(True),
        )

        self.conv_out = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(True),
        )

    def forward(self, x1, x2):
        # --- x1 路径 ---
        branch1_l = self.conv_S1(self.avgpool(x1))
        branch2_l_ = self.conv_s2(x1)
        branch2_l = self.conv_s3(branch2_l_)
        score1 = branch1_l * branch2_l

        # --- x2 路径 ---
        x2_aligned = self.conv_align_x2(x2)
        branch1_r = self.conv_c1(x2_aligned)
        branch2_r = self.conv_c2(x2_aligned)
        score2 = branch1_r + branch2_r

        # --- 🚀 显式差异提取 ---
        # 农田变化检测的核心：捕获两期之间的光谱绝对跳变
        diff_map = self.conv_diff(torch.abs(x1 - x2))

        # --- 拼接融合 (x1, x2, diff) ---
        # 包含：原始状态 + 变化后的状态 + 变化的强度
        x_all = torch.cat([x1, x2, torch.abs(x1 - x2)], dim=1)
        score3 = self.conv_fuse(x_all)

        # --- 总融合 ---
        # 加入 diff_map 作为额外的残差补充
        out = score1 + score2 + score3 + branch2_l_ + diff_map
        out = self.conv_out(out)

        # 残差连接：加上对齐后的 x2
        return out + x2_aligned


# class ChangeDetectionModule_xiaorong(nn.Module):
#     def __init__(self, stage_dims, output_nc):
#         super().__init__()
#         # 1. 保持通道定义一致
#         out_dims = [32, 64, 160, 256]
#
#         # 2. 差异提取层
#         self.diff1 = DFM(stage_dims[0], out_dims[0])
#         self.diff2 = DFM(stage_dims[1], out_dims[1])
#         self.diff3 = DFM(stage_dims[2], out_dims[2])
#         self.diff4 = DFM(stage_dims[3], out_dims[3])
#
#         # 3. 特征精炼层 (放在 Gate 之前，先全局建模，再进行农田过滤)
#         self.mf1 = MFRM(out_dims[0])
#         self.mf2 = MFRM(out_dims[1])
#         self.mf3 = MFRM(out_dims[2])
#         self.mf4 = MFRM(out_dims[3])
#
#         # 4. 农田门控层
#         self.mask_gate_p1 = HybridMaskGate(out_dims[0])
#         self.mask_gate_p2 = HybridMaskGate(out_dims[1])
#         self.mask_gate_p3 = HybridMaskGate(out_dims[2])
#         self.mask_gate_p4 = HybridMaskGate(out_dims[3])
#
#         # 5. 🚀 级联融合层：自上而下对齐通道
#         # 目的是让深层特征在上采样后能与浅层特征相加
#         self.up_p4_to_p3 = nn.Conv2d(out_dims[3], out_dims[2], kernel_size=1)
#         self.up_p3_to_p2 = nn.Conv2d(out_dims[2], out_dims[1], kernel_size=1)
#         self.up_p2_to_p1 = nn.Conv2d(out_dims[1], out_dims[0], kernel_size=1)
#
#         # 6. 最终输出映射
#         self.conv_final = nn.Conv2d(out_dims[0], output_nc, kernel_size=1)
#         self.upsample_final = nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True)
#
#     def forward(self, p1, p2, auxiliary_soft, auxiliary_mask):
#         # --- 步骤 1: 差异提取 ---
#         d1 = self.diff1(p1[0], p2[0])  # 1/4  (32 ch)
#         d2 = self.diff2(p1[1], p2[1])  # 1/8  (64 ch)
#         d3 = self.diff3(p1[2], p2[2])  # 1/16 (160 ch)
#         d4 = self.diff4(p1[3], p2[3])  # 1/32 (256 ch)
#
#         # --- 步骤 2: 特征精炼 ---
#         d1 = self.mf1(d1)
#         d2 = self.mf2(d2)
#         d3 = self.mf3(d3)
#         d4 = self.mf4(d4)
#
#         # --- 步骤 3: 农田先验过滤 ---
#         d1 = self.mask_gate_p1(d1, auxiliary_soft, auxiliary_mask)
#         d2 = self.mask_gate_p2(d2, auxiliary_soft, auxiliary_mask)
#         d3 = self.mask_gate_p3(d3, auxiliary_soft, auxiliary_mask)
#         d4 = self.mask_gate_p4(d4, auxiliary_soft, auxiliary_mask)
#
#         # --- 步骤 4: 🚀 级联引导融合 (Top-Down Fusion) ---
#         # 从最深层开始，逐级融合到最浅层
#
#         # d4 (1/32) -> d3 (1/16)
#         d3 = d3 + F.interpolate(self.up_p4_to_p3(d4), size=d3.shape[2:], mode='bilinear', align_corners=True)
#
#         # d3 (1/16) -> d2 (1/8)
#         d2 = d2 + F.interpolate(self.up_p3_to_p2(d3), size=d2.shape[2:], mode='bilinear', align_corners=True)
#
#         # d2 (1/8) -> d1 (1/4)
#         d1 = d1 + F.interpolate(self.up_p2_to_p1(d2), size=d1.shape[2:], mode='bilinear', align_corners=True)
#
#         # --- 步骤 5: 最终输出 ---
#         # 此时 d1 已经包含了从 d4 传下来的强语义约束
#         output = self.conv_final(d1)
#         output = self.upsample_final(output)
#
#         return output


class ChangeDetectionModule_xiaorong(nn.Module):
    def __init__(self, stage_dims, output_nc):
        super().__init__()
        # 中间通道定义
        out_dims = [32, 64, 160, 256]

        # 1. 差异提取层 (保留，因为这是 CD 的基础)
        self.diff1 = DFM(stage_dims[0], out_dims[0])
        self.diff2 = DFM(stage_dims[1], out_dims[1])
        self.diff3 = DFM(stage_dims[2], out_dims[2])
        self.diff4 = DFM(stage_dims[3], out_dims[3])

        # 2. 🚀 第一招：削减复杂度
        # 只为 Stage 3 和 Stage 4 定义 MFRM 和 Gate
        self.mf3 = MFRM(out_dims[2])
        self.mf4 = MFRM(out_dims[3])

        # 🚀 第二招：加大 alpha 值 (0.4 -> 0.8)
        # 0.8 的 alpha 意味着即便掩码认为不是农田，也强制保留 80% 的特征，极大保护 Recall
        self.mask_gate_p3 = HybridMaskGate(out_dims[2], alpha=0.8)
        self.mask_gate_p4 = HybridMaskGate(out_dims[3], alpha=0.8)

        # 3. 级联融合层
        self.up_p4_to_p3 = nn.Conv2d(out_dims[3], out_dims[2], kernel_size=1)
        self.up_p3_to_p2 = nn.Conv2d(out_dims[2], out_dims[1], kernel_size=1)
        self.up_p2_to_p1 = nn.Conv2d(out_dims[1], out_dims[0], kernel_size=1)

        # 4. 🚀 第三招：强化残差
        # 定义一个最终的对齐层，把最原始的差异信号 d1 加回来
        self.conv_final = nn.Conv2d(out_dims[0], output_nc, kernel_size=1)
        self.upsample_final = nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True)

    def forward(self, p1, p2, auxiliary_soft, auxiliary_mask):
        # --- 步骤 1: 差异提取 ---
        d1 = self.diff1(p1[0], p2[0])  # 原始细节差异
        d2 = self.diff2(p1[1], p2[1])
        d3 = self.diff3(p1[2], p2[2])
        d4 = self.diff4(p1[3], p2[3])

        # 🚀 记录 d1 的初始状态，用于最后的强残差
        d1_original = d1

        # --- 步骤 2: 🚀 局部精炼 (只折腾深层) ---
        # Stage 4 & 3: 语义强，适合精炼和过滤
        d4 = self.mask_gate_p4(self.mf4(d4), auxiliary_soft, auxiliary_mask)
        d3 = self.mask_gate_p3(self.mf3(d3), auxiliary_soft, auxiliary_mask)

        # Stage 2 & 1: 🚀 直接放过，不跑 MFRM 和 Gate，保持像素纯净度

        # --- 步骤 3: 级联引导融合 ---
        # P4 -> P3
        d3 = d3 + F.interpolate(self.up_p4_to_p3(d4), size=d3.shape[2:], mode='bilinear', align_corners=True)
        # P3 -> P2
        d2 = d2 + F.interpolate(self.up_p3_to_p2(d3), size=d2.shape[2:], mode='bilinear', align_corners=True)
        # P2 -> P1
        d1 = d1 + F.interpolate(self.up_p2_to_p1(d2), size=d1.shape[2:], mode='bilinear', align_corners=True)

        # --- 步骤 4: 🚀 强化残差连接 ---
        # 核心：将经过级联加工后的 d1 与 纯净差异信号 d1_original 再次融合
        # 这样即使级联过程弄丢了细节，原始信号也能把它补回来
        d_final = d1 + d1_original

        output = self.conv_final(d_final)
        output = self.upsample_final(output)

        return output
import torch.nn as nn


class PublicChangeNet(nn.Module):
    """
    搭载dsfr模块的SEIF网络
    """

    def __init__(self, args, input_nc, output_nc,
                 decoder_softmax=False, embed_dim=64,
                 Building_Bool=False, beta=2.0,
                 numhead=1, n_classes=2, pretrained_path=None, drop_rate=0.4):
        # 删掉括号里的 args, input_nc, output_nc
        super(PublicChangeNet, self).__init__()
        self.diff_enhanced_channels = 3
        self.stage_dims = [64, 128, 320, 512]
        self.output_nc = output_nc

        self.drop = nn.Dropout2d(drop_rate)
        # features_only=True 表示只取特征图，不取最后的分类层
        self.backbone = timm.create_model('pvt_v2_b2', pretrained=False, features_only=True)
        pretrained_path = getattr(args, 'pretrained_backbone', pretrained_path)
        if pretrained_path:
            save_model = torch.load(pretrained_path, map_location='cpu')
            model_dict = self.backbone.state_dict()
            state_dict = {k: v for k, v in save_model.items() if k in model_dict.keys()}
            model_dict.update(state_dict)
            self.backbone.load_state_dict(model_dict)

        self.deeplab = DeepLab(num_classes=2)

        self.cd = ChangeDetectionModule_xiaorong(self.stage_dims, output_nc)
        self.seg1 = SegModule_New(self.stage_dims)
        self.seg2 = SegModule_New(self.stage_dims)

    def forward(self, x1, x2):
        # 3. 传入主干网络
        f1 = self.backbone(x1)
        f2 = self.backbone(x2)

        aux_score_t1, aux_mask_t1 = self.deeplab.detect_tensor(x1)  # 形状 [B, 256, 256]
        aux_score_t2, aux_mask_t2 = self.deeplab.detect_tensor(x2)

        # 取出
        aux_score_t1 = aux_score_t1[:, 1:2, :, :]  # 保留维度，shape -> [8, 1, 512, 512]
        aux_score_t2 = aux_score_t2[:, 1:2, :, :]

        auxiliary_soft = torch.max(aux_score_t1, aux_score_t2)

        auxiliary_mask = torch.logical_or(aux_mask_t1.bool(), aux_mask_t2.bool()).float()
        # FFAM
        p1, p1_out = self.seg1(f1)
        p2, p2_out = self.seg2(f2)

        # DFM
        cd_out = self.cd(p1, p2, auxiliary_soft, auxiliary_mask)

        return cd_out, p1_out, p2_out, aux_mask_t1, aux_mask_t2





