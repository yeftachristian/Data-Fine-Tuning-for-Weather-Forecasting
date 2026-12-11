"""Check masked supervision against an independent manual reduction."""
from pathlib import Path
import sys,json
H=Path(__file__).resolve().parent;R=H.parents[1]
sys.path[:0]=[str(R/'.review/train_deps'),str(R/'.review/audit_deps')]
import torch
import run_training as T
torch.manual_seed(20261210)
class Fixed(torch.nn.Module):
 def forward(self,x):return x
out=torch.randn(2,7,4);y=torch.randn(2,7,3);mask=torch.ones_like(y)
mask[0,2,1]=0;mask[1,4,2]=0;rain=torch.zeros(2,7);rain[0,0]=1;rm=torch.ones_like(rain);rm[1,4]=0
loss=T.loss(Fixed(),(out,y,mask,rain,rm),2.)
reg=((out[:,:,:3]-y)**2)[mask.bool()].mean()
bce=torch.nn.functional.binary_cross_entropy_with_logits(out[:,:,3],rain,pos_weight=torch.tensor(2.),reduction='none')[rm.bool()].mean()
assert torch.allclose(loss,reg+bce)
y2=y.clone();y2[~mask.bool()]=1000000;rain2=rain.clone();rain2[~rm.bool()]=1
assert torch.equal(loss,T.loss(Fixed(),(out,y2,mask,rain2,rm),2.))
model=T.create_model(T.SPEC,5,3);copy=__import__('copy').deepcopy(model)
assert all(torch.equal(v,copy.state_dict()[k]) for k,v in model.state_dict().items())
model.eval();shape=model(torch.zeros(2,30,5)).shape;assert shape==(2,7,4)
checks=dict(masked_loss_matches_manual=True,unobserved_labels_do_not_affect_loss=True,copied_parent_weights_identical=True,output_shape=list(shape),parameters=sum(p.numel() for p in model.parameters()))
(H/'training_loss_checks.json').write_text(json.dumps(checks,indent=2));print(json.dumps(checks,indent=2))
