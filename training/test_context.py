import numpy as np
import pytest
import torch
from .context import inflate, neighbors, stack_slices, predict_context
from .dataset import augment
from .model import UNet2D


def test_triples_keep_singletons_and_gaps():
    assert neighbors([2,3,4,7,10,11]).tolist()==[[0,0,1],[0,1,2],[1,2,2],[3,3,3],[4,4,5],[4,5,5]]
    assert neighbors([17]).tolist()==[[0,0,0]]
    for z in ([], [-1], [1,1], [3,2], [1.1,2.1]):
        with pytest.raises(ValueError):
            neighbors(z)


def test_channel_order_and_augmentation():
    data=np.arange(12,dtype=np.float32).reshape(3,4,1,1)
    x=stack_slices(data,neighbors([4,5,6]))
    assert x[1,:,0,0].tolist()==list(range(12))
    assert np.array_equal(x[:,4:8],data)
    repeated=torch.rand(8,4,16,16).repeat(1,3,1,1)
    y=(repeated[:,:1]>.5).float()
    out,label=augment(repeated,y)
    torch.testing.assert_close(out[:,:4],out[:,4:8])
    torch.testing.assert_close(out[:,:4],out[:,8:12])
    torch.testing.assert_close(label.sum(),y.sum())


def test_inflation_and_batch_boundaries():
    net=UNet2D(4,base=2).eval()
    context=UNet2D(12,base=2).eval()
    context.load_state_dict(inflate(net.state_dict()))
    data=np.random.default_rng(4).normal(size=(5,4,32,32)).astype(np.float32)
    z=[2,3,4,5,6]
    with torch.inference_mode():
        left=net(torch.from_numpy(data))
        right=context(torch.from_numpy(stack_slices(data,neighbors(z))))
        torch.testing.assert_close(left,right)
    class Next(torch.nn.Module):
        def forward(self,x):
            return x[:,8:9]
    pred=predict_context(Next(),data,z,torch.device("cpu"),batch=2)
    assert np.array_equal(pred,data[[1,2,3,4,4],0]>=0)
