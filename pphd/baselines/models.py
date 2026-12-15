from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class AODNet(nn.Module):
    """Five-layer AOD-Net formulation with the original K reconstruction."""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 3, 1, bias=True)
        self.conv2 = nn.Conv2d(3, 3, 3, padding=1, bias=True)
        self.conv3 = nn.Conv2d(6, 3, 5, padding=2, bias=True)
        self.conv4 = nn.Conv2d(6, 3, 7, padding=3, bias=True)
        self.conv5 = nn.Conv2d(12, 3, 3, padding=1, bias=True)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x1 = self.relu(self.conv1(x))
        x2 = self.relu(self.conv2(x1))
        x3 = self.relu(self.conv3(torch.cat((x1, x2), 1)))
        x4 = self.relu(self.conv4(torch.cat((x2, x3), 1)))
        k = self.conv5(torch.cat((x1, x2, x3, x4), 1))
        return (k * x - k + 1.0)


class MakeDense(nn.Module):
    def __init__(self, in_channels, growth_rate, kernel_size=3):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, growth_rate, kernel_size, padding=(kernel_size-1)//2)
    def forward(self, x):
        return torch.cat((x, F.relu(self.conv(x))), dim=1)


class RDB(nn.Module):
    def __init__(self, in_channels, num_dense_layer=4, growth_rate=16):
        super().__init__()
        modules=[]; current=in_channels
        for _ in range(num_dense_layer):
            modules.append(MakeDense(current, growth_rate)); current += growth_rate
        self.residual_dense_layers=nn.Sequential(*modules)
        self.conv_1x1=nn.Conv2d(current,in_channels,1)
    def forward(self,x):
        return self.conv_1x1(self.residual_dense_layers(x))+x


class DownSample(nn.Module):
    def __init__(self,in_channels,kernel_size=3,stride=2):
        super().__init__()
        self.conv1=nn.Conv2d(in_channels,in_channels,kernel_size,stride=stride,padding=(kernel_size-1)//2)
        self.conv2=nn.Conv2d(in_channels,stride*in_channels,kernel_size,padding=(kernel_size-1)//2)
    def forward(self,x): return F.relu(self.conv2(F.relu(self.conv1(x))))


class UpSample(nn.Module):
    def __init__(self,in_channels,kernel_size=3,stride=2):
        super().__init__()
        self.deconv=nn.ConvTranspose2d(in_channels,in_channels,kernel_size,stride=stride,padding=1)
        self.conv=nn.Conv2d(in_channels,in_channels//stride,kernel_size,padding=(kernel_size-1)//2)
    def forward(self,x,output_size): return F.relu(self.conv(F.relu(self.deconv(x,output_size=output_size))))


class GridDehazeNet(nn.Module):
    """Official 3-row x 6-column attention grid, 4-layer RDB, growth rate 16."""
    def __init__(self,in_channels=3,depth_rate=16,kernel_size=3,stride=2,height=3,width=6,num_dense_layer=4,growth_rate=16,attention=True):
        super().__init__()
        self.rdb_module=nn.ModuleDict(); self.upsample_module=nn.ModuleDict(); self.downsample_module=nn.ModuleDict()
        self.height=height; self.width=width; self.stride=stride; self.depth_rate=depth_rate
        self.coefficient=nn.Parameter(torch.ones(height,width,2,depth_rate*stride**(height-1)),requires_grad=attention)
        self.conv_in=nn.Conv2d(in_channels,depth_rate,kernel_size,padding=(kernel_size-1)//2)
        self.conv_out=nn.Conv2d(depth_rate,in_channels,kernel_size,padding=(kernel_size-1)//2)
        self.rdb_in=RDB(depth_rate,num_dense_layer,growth_rate); self.rdb_out=RDB(depth_rate,num_dense_layer,growth_rate)
        rdb_channels=depth_rate
        for i in range(height):
            for j in range(width-1):
                self.rdb_module[f'{i}_{j}']=RDB(rdb_channels,num_dense_layer,growth_rate)
            rdb_channels *= stride
        in_channels_grid=depth_rate
        for i in range(height-1):
            for j in range(width//2): self.downsample_module[f'{i}_{j}']=DownSample(in_channels_grid)
            in_channels_grid *= stride
        for i in range(height-2,-1,-1):
            for j in range(width//2,width): self.upsample_module[f'{i}_{j}']=UpSample(in_channels_grid)
            in_channels_grid //= stride

    def forward(self,x):
        x_index=[[None for _ in range(self.width)] for _ in range(self.height)]
        x_index[0][0]=self.rdb_in(self.conv_in(x))
        for j in range(1,self.width//2): x_index[0][j]=self.rdb_module[f'0_{j-1}'](x_index[0][j-1])
        for i in range(1,self.height): x_index[i][0]=self.downsample_module[f'{i-1}_0'](x_index[i-1][0])
        for i in range(1,self.height):
            for j in range(1,self.width//2):
                channels=int(2**(i-1)*self.stride*self.depth_rate)
                horizontal=self.rdb_module[f'{i}_{j-1}'](x_index[i][j-1])
                vertical=self.downsample_module[f'{i-1}_{j}'](x_index[i-1][j])
                x_index[i][j]=self.coefficient[i,j,0,:channels][None,:,None,None]*horizontal+self.coefficient[i,j,1,:channels][None,:,None,None]*vertical
                x_index[i][j+1]=self.rdb_module[f'{i}_{j}'](x_index[i][j])
        k=self.width//2-1
        for j in range(self.width//2+1,self.width): x_index[self.height-1][j]=self.rdb_module[f'{self.height-1}_{j-1}'](x_index[self.height-1][j-1])
        for i in range(self.height-2,-1,-1):
            channels=int(2**(i-1)*self.stride*self.depth_rate)
            horizontal=self.rdb_module[f'{i}_{k}'](x_index[i][k])
            vertical=self.upsample_module[f'{i}_{k+1}'](x_index[i+1][k+1],x_index[i][k].size())
            x_index[i][k+1]=self.coefficient[i,k+1,0,:channels][None,:,None,None]*horizontal+self.coefficient[i,k+1,1,:channels][None,:,None,None]*vertical
        for i in range(self.height-2,-1,-1):
            for j in range(self.width//2+1,self.width):
                channels=int(2**(i-1)*self.stride*self.depth_rate)
                horizontal=self.rdb_module[f'{i}_{j-1}'](x_index[i][j-1])
                vertical=self.upsample_module[f'{i}_{j}'](x_index[i+1][j],x_index[i][j-1].size())
                x_index[i][j]=self.coefficient[i,j,0,:channels][None,:,None,None]*horizontal+self.coefficient[i,j,1,:channels][None,:,None,None]*vertical
        return F.relu(self.conv_out(self.rdb_out(x_index[0][self.width-1])))


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        self.body=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Conv2d(channels,max(channels//reduction,1),1),nn.ReLU(True),nn.Conv2d(max(channels//reduction,1),channels,1),nn.Sigmoid())
    def forward(self,x): return x*self.body(x)


class PixelAttention(nn.Module):
    def __init__(self,channels:int):
        super().__init__(); self.pa=nn.Sequential(nn.Conv2d(channels,channels//8,1),nn.ReLU(True),nn.Conv2d(channels//8,1,1),nn.Sigmoid())
    def forward(self,x): return x*self.pa(x)


class FFABlock(nn.Module):
    def __init__(self,channels:int=64,kernel_size:int=3):
        super().__init__(); self.conv1=nn.Conv2d(channels,channels,kernel_size,padding=kernel_size//2); self.act=nn.ReLU(True); self.conv2=nn.Conv2d(channels,channels,kernel_size,padding=kernel_size//2); self.ca=ChannelAttention(channels); self.pa=PixelAttention(channels)
    def forward(self,x):
        residual=self.act(self.conv1(x))+x
        residual=self.pa(self.ca(self.conv2(residual)))
        return residual+x


class FFAGroup(nn.Module):
    def __init__(self,channels:int=64,blocks:int=19):
        super().__init__(); self.body=nn.Sequential(*[FFABlock(channels) for _ in range(blocks)],nn.Conv2d(channels,channels,3,padding=1))
    def forward(self,x): return self.body(x)+x


class FFANet(nn.Module):
    """Standard FFA-Net with 3 groups, 19 blocks per group, 64 feature channels."""
    def __init__(self,channels:int=3,dim:int=64,groups:int=3,blocks_per_group:int=19):
        super().__init__(); self.groups=groups; self.dim=dim
        self.pre=nn.Conv2d(channels,dim,3,padding=1)
        self.g1=FFAGroup(dim,blocks_per_group); self.g2=FFAGroup(dim,blocks_per_group); self.g3=FFAGroup(dim,blocks_per_group)
        self.ca=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Conv2d(dim*groups,dim//16,1),nn.ReLU(True),nn.Conv2d(dim//16,dim*groups,1),nn.Sigmoid())
        self.pa=PixelAttention(dim)
        self.post=nn.Sequential(nn.Conv2d(dim,dim,3,padding=1),nn.Conv2d(dim,3,3,padding=1))
    def forward(self,x):
        feature=self.pre(x); r1=self.g1(feature); r2=self.g2(r1); r3=self.g3(r2)
        weights=self.ca(torch.cat((r1,r2,r3),dim=1)).reshape(-1,self.groups,self.dim,1,1)
        fused=weights[:,0]*r1+weights[:,1]*r2+weights[:,2]*r3
        return x+self.post(self.pa(fused))


class ConvFFN(nn.Module):
    def __init__(self, dim: int, expansion: int = 2):
        super().__init__()
        hidden = dim * expansion
        self.net = nn.Sequential(
            nn.Conv2d(dim, hidden, 1), nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden), nn.GELU(),
            nn.Conv2d(hidden, dim, 1),
        )

    def forward(self, x):
        return self.net(x)


class WindowAttention(nn.Module):
    def __init__(self, dim: int, heads: int = 4, window: int = 8):
        super().__init__()
        self.heads, self.window = heads, window
        self.scale = (dim // heads) ** -0.5
        self.qkv = nn.Conv2d(dim, 3 * dim, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        pad_h, pad_w = (-h) % self.window, (-w) % self.window
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate") if pad_h or pad_w else x
        _, _, hp, wp = x.shape
        q, k, v = self.qkv(x).chunk(3, 1)
        d = c // self.heads
        def partition(t):
            return t.reshape(b, self.heads, d, hp // self.window, self.window, wp // self.window, self.window).permute(0, 3, 5, 1, 4, 6, 2).reshape(-1, self.heads, self.window**2, d)
        q, k, v = partition(q), partition(k), partition(v)
        attn = torch.softmax((q * self.scale) @ k.transpose(-2, -1), dim=-1)
        out = (attn @ v).reshape(b, hp // self.window, wp // self.window, self.heads, self.window, self.window, d).permute(0, 3, 6, 1, 4, 2, 5).reshape(b, c, hp, wp)
        out = self.proj(out)
        return out[..., :h, :w]


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int = 4, window: int = 8):
        super().__init__()
        self.norm1 = nn.GroupNorm(1, dim)
        self.attn = WindowAttention(dim, heads, window)
        self.norm2 = nn.GroupNorm(1, dim)
        self.ffn = ConvFFN(dim)
        self.scale1 = nn.Parameter(torch.ones(1, dim, 1, 1) * 1e-2)
        self.scale2 = nn.Parameter(torch.ones(1, dim, 1, 1) * 1e-2)

    def forward(self, x):
        x = x + self.scale1 * self.attn(self.norm1(x))
        return x + self.scale2 * self.ffn(self.norm2(x))


class DehazeFormerS(nn.Module):
    """Compact four-stage window-transformer dehazing model (S-sized)."""
    def __init__(self, dim: int = 32, depths=(2, 2, 4, 2), heads=(1, 2, 4, 4)):
        super().__init__()
        self.stem = nn.Conv2d(3, dim, 3, padding=1)
        self.enc1 = nn.Sequential(*[TransformerBlock(dim, heads[0]) for _ in range(depths[0])])
        self.down1 = nn.Conv2d(dim, dim * 2, 3, stride=2, padding=1)
        self.enc2 = nn.Sequential(*[TransformerBlock(dim * 2, heads[1]) for _ in range(depths[1])])
        self.down2 = nn.Conv2d(dim * 2, dim * 4, 3, stride=2, padding=1)
        self.enc3 = nn.Sequential(*[TransformerBlock(dim * 4, heads[2]) for _ in range(depths[2])])
        self.down3 = nn.Conv2d(dim * 4, dim * 8, 3, stride=2, padding=1)
        self.mid = nn.Sequential(*[TransformerBlock(dim * 8, heads[3]) for _ in range(depths[3])])
        self.up3 = nn.Conv2d(dim * 8, dim * 4, 1)
        self.dec3 = nn.Sequential(*[TransformerBlock(dim * 4, heads[2]) for _ in range(2)])
        self.up2 = nn.Conv2d(dim * 4, dim * 2, 1)
        self.dec2 = nn.Sequential(*[TransformerBlock(dim * 2, heads[1]) for _ in range(2)])
        self.up1 = nn.Conv2d(dim * 2, dim, 1)
        self.dec1 = nn.Sequential(*[TransformerBlock(dim, heads[0]) for _ in range(2)])
        self.tail = nn.Conv2d(dim, 3, 3, padding=1)

    def forward(self, x):
        e1 = self.enc1(self.stem(x))
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))
        mid = self.mid(self.down3(e3))
        d3 = self.dec3(self.up3(F.interpolate(mid, size=e3.shape[-2:], mode="bilinear", align_corners=False)) + e3)
        d2 = self.dec2(self.up2(F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False)) + e2)
        d1 = self.dec1(self.up1(F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)) + e1)
        return (x + self.tail(d1)).clamp(0.0, 1.0)


def build_baseline(name: str) -> nn.Module:
    if name == "MixDehazeNet-S":
        from .mixdehazenet_adapter import MixDehazeNetRGB
        return MixDehazeNetRGB()
    if name == "DehazeFormer-S":
        from .dehazeformer_official import dehazeformer_s
        return dehazeformer_s()
    models = {"AOD-Net": AODNet, "GridDehazeNet": GridDehazeNet, "FFA-Net": FFANet}
    try:
        return models[name]()
    except KeyError as exc:
        raise ValueError(f"unknown baseline: {name}") from exc
