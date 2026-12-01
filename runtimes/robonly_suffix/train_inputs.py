"""OpenPI training augmentation with a private CPU RNG and no device scalar reads."""
import torch
from torch.nn import functional as F

CAMERAS=('base_0_rgb','left_wrist_0_rgb','right_wrist_0_rgb')

def augment(images, seed):
    rng=torch.Generator(device='cpu').manual_seed(seed)
    output=[]
    for key in CAMERAS:
        x=images[key].permute(0,2,3,1)/2.+.5
        if 'wrist' not in key:
            b,h,w,_=x.shape
            ch,cw=int(.95*h),int(.95*w)
            y=int(torch.randint(h-ch+1,(),generator=rng))
            z=int(torch.randint(w-cw+1,(),generator=rng))
            x=F.interpolate(x[:,y:y+ch,z:z+cw].permute(0,3,1,2),size=(h,w),mode='bilinear',align_corners=False).permute(0,2,3,1)
            angle=torch.rand((),generator=rng)*10-5
            if abs(float(angle))>.1:
                radians=angle*torch.pi/180.
                cos_a,sin_a=float(radians.cos()),float(radians.sin())
                gy,gx=torch.meshgrid(torch.linspace(-1,1,h,device=x.device),torch.linspace(-1,1,w,device=x.device),indexing='ij')
                grid=torch.stack((gx*cos_a-gy*sin_a,gx*sin_a+gy*cos_a),dim=-1)
                x=F.grid_sample(x.permute(0,3,1,2),grid[None].expand(b,-1,-1,-1),mode='bilinear',
                                padding_mode='zeros',align_corners=False).permute(0,2,3,1)
        values=torch.rand(3,generator=rng)
        b,c,s=float(.7+.6*values[0]),float(.6+.8*values[1]),float(.5+values[2])
        x=x*b
        mean=x.mean(dim=(1,2,3),keepdim=True)
        x=(x-mean)*c+mean
        gray=x.mean(dim=-1,keepdim=True)
        x=gray+(x-gray)*s
        output.append((x.clamp(0,1)*2.-1.).permute(0,3,1,2))
    return output

def draws(device, batch, action_dim, seed):
    rng=torch.Generator(device=device).manual_seed(seed)
    normal=lambda shape:torch.randn(shape,device=device,generator=rng)
    uniform=lambda:torch.rand(batch,device=device,generator=rng)
    ea=normal((batch,50,action_dim))
    # Inverse CDF for exactly OpenPI's Beta(1.5,1.0), followed by its affine offset.
    sa=uniform().pow(2./3.)*.999+.001
    eg=normal((batch,9,12))
    from .policy import clocks
    sg,drop=clocks(sa,uniform(),uniform())
    return ea,sa,eg,sg,drop

def to_device(tree,device):
    if isinstance(tree,dict):return {k:to_device(v,device) for k,v in tree.items()}
    return tree.to(device,non_blocking=True) if torch.is_tensor(tree) else tree
