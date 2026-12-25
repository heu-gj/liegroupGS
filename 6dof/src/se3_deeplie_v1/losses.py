"""Shared anti-collapse supervision, plus C-only SE(3) equivariance."""
import torch
from .representation import relative_left,physical_embedding

def representation_terms(model,Ti,Tj,weights,variance_floor=.01):
 zi=model(Ti);zj=model(Tj);target_i=model.normalizer.target(Ti);target_j=model.normalizer.target(Tj);yi=model.decode(zi);yj=model.decode(zj)
 # Translation and complete rotation-column blocks have equal aggregate weight.
 rec=.5*((yi[...,:3]-target_i[...,:3]).square().mean()+(yj[...,:3]-target_j[...,:3]).square().mean())+.5*((yi[...,3:]-target_i[...,3:]).square().mean()+(yj[...,3:]-target_j[...,3:]).square().mean())
 physical_i=physical_embedding(model.normalizer,Ti);physical_j=physical_embedding(model.normalizer,Tj);target_distance=(physical_j-physical_i).square().sum(-1);latent_distance=(zj-zi).square().sum(-1);metric=torch.nn.functional.smooth_l1_loss(latent_distance,target_distance)
 z=torch.cat((zi,zj));mean_variance=z.var(0,unbiased=False).mean();var=torch.relu(z.new_tensor(variance_floor)-mean_variance)
 loss=weights['reconstruction']*rec+weights['metric']*metric+weights['variance_floor']*var
 return loss,{'reconstruction':rec,'metric':metric,'variance_floor':var,'mean_variance':mean_variance},zi,zj

def representation_loss(model,Ti,Tj,weights,variance_floor=.01):
 loss,parts,zi,zj=representation_terms(model,Ti,Tj,weights,variance_floor)
 prediction=model.action(relative_left(Ti,Tj),zi);equivariance=(prediction-zj).square().mean()
 if model.kind=='C':loss=loss+weights['lie_equivariance_C_only']*equivariance
 return loss,dict(parts,equivariance=equivariance)
