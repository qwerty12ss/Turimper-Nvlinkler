"""Measure off-policy MTP agreement with full-vocabulary target greedy tokens.
Run only on synthetic prompts. Draft logits are never returned to a user.
"""
from decode.mtp import Weights
from batch.group import grouped,organize
from batch.prefill import mm
from reference import rms,activation
import torch

class MTP(Weights):
    def block(self,hidden,tokens,history):
        n=len(tokens)
        w=self.w
        def weight(s):
            return w['mtp_layers.0.'+s+'.weight']
        embeds=self.target.emb[tokens.cpu()].to(0).float()
        input=torch.cat([rms(embeds,w['mtp_norm_e.weight']),rms(hidden,w['mtp_norm_h.weight'])],dim=-1)
        x=mm(input.half(),w['mtp_linear.weight'])
        z=rms(x,weight("attention_norm")).half()
        q,k,v=[mm(z,weight("attention.w"+p)) for p in "qkv"]
        q=q.view(n,16,256)
        history.append((k,v))
        keys,values=history[0]
        scores=torch.mm(q.reshape(-1,256),keys.T).view(n,16,-1)*(1/16)
        mask=torch.arange(len(keys),device=0).view(1,1,-1)>torch.arange(n,device=0).view(-1,1,1)
        scores.masked_fill_(mask,-torch.inf)
        if len(history)>1:
            tail=torch.stack([(q*keys2[:n,None,:]).sum(-1)/16 for keys2,_ in history[1:]],dim=-1)
            scores=torch.cat([scores,tail],dim=-1)
        p=scores.softmax(-1)
        y=p[:,:,:len(keys)] @ values
        for j,(_,past) in enumerate(history[1:]):
            y=y+p[:,:,len(keys)+j,None]*past[:n,None,:]
        stream=x+mm(y.flatten(1).half(),weight("attention.wo"))
        shared_input=rms(stream,weight("ffn_norm")).half()
        shared=mm(activation(mm(shared_input,weight("shared_experts.w1"))).half(),weight("shared_experts.w2"))
        shortcut=rms(x,weight("shortcut_moe_pre_norm")).half()
        prob=mm(shortcut,weight('gate')).sigmoid()
        ids=(prob+w['mtp_layers.0.router_biases']).topk(10).indices
        prob=prob.gather(1,ids)
        prob=prob*(3.16/prob.sum(1,keepdim=True))
        latent=mm(shortcut,weight('routed_expert_down_proj')).half()
        parts=organize(ids)
        lo=grouped(self.banks[0],parts,prob,latent)
        hi=grouped(self.banks[1],[t.to(1) for t in parts],prob.to(1),latent.to(1))
        routed=mm(rms(lo+hi.to(0),weight("routed_expert_norm")).half(),weight("routed_expert_up_proj"))
        return rms(stream+shared+routed,w["mtp_norm.weight"])

    def argmax(self,x):
        left=mm(x.half(),self.target.head[0]).max(-1)
        right=mm(x.to(1,dtype=torch.half),self.target.head[1]).max(-1)
        return torch.where(left.values >= right.values.to(0),left.indices,right.indices.to(0)+131072)

    def agreement(self,hidden,tokens,prompt,depth=4):
        # Hidden state h[t] and actual token t+1 predict t+2. Score only on
        # model-generated output and only until the first mismatch.
        history=[]
        keep=torch.ones(len(tokens)-depth-1,dtype=torch.bool,device=0)
        accepted=torch.zeros_like(keep,dtype=torch.int)
        rates=[]
        tokens=torch.tensor(tokens,device=0)
        for k in range(depth):
            hidden=self.block(hidden[:-1],tokens[k+1:],history)
            predictions=self.argmax(hidden)
            keep &= predictions[:len(keep)]==tokens[k+2:k+2+len(keep)]
            accepted+=keep.int()
            rates.append(round(keep[prompt-1:].float().mean().item(),4))
        pos=prompt-1
        windows=[]
        while pos<len(accepted):
            step=accepted[pos].item()+1
            windows.append(step)
            pos+=step
        return dict(cumulative=rates,per_window=sum(windows)/len(windows),windows=windows)
