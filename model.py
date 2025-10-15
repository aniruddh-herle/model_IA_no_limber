import numpy as np
from scipy.interpolate import interp1d

# import fastpt
import fastpt as fpt
import fastpt.HT as HT

import pyccl as ccl
import pyccl.ccllib as lib
import pyccl.nl_pt as pt

import pandas as pd
from nautilus import Sampler, Prior  # <<< moved Prior import here
from multiprocessing import Pool

from astropy.cosmology import FlatLambdaCDM
y3fid = FlatLambdaCDM(H0=69., Om0=0.25, Ob0=0.044)
from astropy.constants import c
from astropy import units as u
import scipy
from scipy.interpolate import splev, splrep
import scipy.optimize as opt

from scipy.optimize import minimize
import argparse
import h5py
import re
from scipy.stats import norm
import os
os.environ["OMP_NUM_THREADS"] = "1"


min_rp_scale_Mpc_h_wgg = 10
min_rp_scale_Mpc_h_wgp = 10
max_rp_scale_Mpc_h_wgg = 100
max_rp_scale_Mpc_h_wgp = 100

# print(max_rp_scale_Mpc_h_wgg)

run = 'L2800N5040'  # or 'L1000N1800'

wgg_measured = pd.read_hdf(f'/disks/shear16/herle/correlations1/correlations_galaxy_{run}_HYDRO_FIDUCIAL_0.0.h5')[['wgg_rp', 'wgg_xip']]
wgp_measured = pd.read_hdf(f'/disks/shear16/herle/correlations1/correlations_galaxy_{run}_HYDRO_FIDUCIAL_0.0.h5')[['wgp_rp', 'wgp_xip']]


wgg_JK_measured = np.load(f'/disks/shear16/herle/correlations1/wgg_xip_jk_galaxy_{run}_HYDRO_FIDUCIAL_0.0.npy')
wgp_JK_measured = np.load(f'/disks/shear16/herle/correlations1/wgp_xip_jk_galaxy_{run}_HYDRO_FIDUCIAL_0.0.npy')

min_rp_scale_wgg = min_rp_scale_Mpc_h_wgg / y3fid.h
min_rp_scale_wgp = min_rp_scale_Mpc_h_wgp / y3fid.h
max_rp_scale_wgg = max_rp_scale_Mpc_h_wgg / y3fid.h
max_rp_scale_wgp = max_rp_scale_Mpc_h_wgp / y3fid.h

wgg_rp = wgg_measured["wgg_rp"].values / y3fid.h
wgp_rp = wgp_measured["wgp_rp"].values / y3fid.h

mask_wgg = (wgg_rp >= min_rp_scale_wgg) & (wgg_rp <= max_rp_scale_wgg)
mask_wgp = (wgp_rp >= min_rp_scale_wgp) & (wgp_rp <= max_rp_scale_wgp)

wgg_measured = wgg_measured[mask_wgg].reset_index(drop=True)
wgp_measured = wgp_measured[mask_wgp].reset_index(drop=True)

wgg_rp_cut = wgg_rp[mask_wgg]
wgp_rp_cut = wgp_rp[mask_wgp]

wgg_JK_measured = wgg_JK_measured[:, mask_wgg]
wgp_JK_measured = wgp_JK_measured[:, mask_wgp]

wgg_mean = np.mean(wgg_JK_measured, axis=0)
wgp_mean = np.mean(wgp_JK_measured, axis=0)

wgg_diff = pd.DataFrame(wgg_JK_measured - wgg_mean, columns=wgg_rp_cut)
wgp_diff = pd.DataFrame(wgp_JK_measured - wgp_mean, columns=wgp_rp_cut)

NPatches = 125
corr_diff = pd.concat([wgg_diff, wgp_diff], axis=1)
cov_mat = ((NPatches - 1) / NPatches) * np.sum(np.einsum('ij,ik->ijk', corr_diff, corr_diff), axis=0)
cov_mat = pd.DataFrame(data=cov_mat, columns=np.concatenate([wgg_rp_cut, wgp_rp_cut]))
cov_mat.set_index(np.concatenate([wgg_rp_cut, wgp_rp_cut]), inplace=True)


# Put back into a DataFrame with the same structure
cov_mat = pd.DataFrame(cov_mat, index=cov_mat.index, columns=cov_mat.columns)

cov_mat = cov_mat / (y3fid.h ** 2)
cov_arr = cov_mat.values  # <<< cache numeric array
inv_cov = np.linalg.pinv(cov_arr)  # <<< cache inverse once


wgg_measured["wgg_xip"] /= y3fid.h
wgp_measured["wgp_xip"] /= y3fid.h

corr = pd.concat([wgg_measured.wgg_xip, wgp_measured.wgp_xip]).to_numpy()
##

# set a cosmology
cosmo = ccl.Cosmology(Omega_c=0.306-0.0486, Omega_b=0.0486, h=0.681, sigma8 = 0.807, n_s=0.967)

rp = wgg_rp_cut #np.logspace(np.log10(0.145), np.log10(26.09), bins_rp)


sim_outputdir = '/disks/shear16/herle/models/dennis2/'
wgg_model_d = np.loadtxt(sim_outputdir+'w_gg_z0.0.txt')[:, 1] / y3fid.h
rp_d = np.loadtxt(sim_outputdir+'w_gg_z0.0.txt')[:, 0]/ y3fid.h

wgp_model_d = np.loadtxt(sim_outputdir+'w_gp_z0.0.txt')[:, 1]/ y3fid.h

def model_wgg_spec(p):

    b = p[0]
    return rp_d, (b**2)*(wgg_model_d)

def model_wgp_spec(p):

    b = p[0]
    A = p[1]

    return rp_d, (A * b) * wgp_model_d    



def log_likelihood(p):
    
    r_model, corr_model_wgg = model_wgg_spec(p)
    corr_model_wgg_interpol = np.interp(rp, r_model, corr_model_wgg)
    
    r_model, corr_model_wgp = model_wgp_spec(p)
    corr_model_wgp_interpol = np.interp(rp, r_model, corr_model_wgp)
    
    corr_model_interpol = np.concatenate([corr_model_wgg_interpol, corr_model_wgp_interpol])

    delta = (corr - corr_model_interpol)
    inv_cov = np.linalg.pinv(cov_mat)
    chisq = delta.dot(inv_cov.dot(delta.T))
    ll = -0.5 * chisq
    if np.isnan(ll):
        return -np.inf, chisq
    return ll, chisq

prior_obj = Prior()  

param_names = ['b1', 'a1']
prior_obj.add_parameter('b1', dist=(0, 3.0))
prior_obj.add_parameter('a1', dist=(0.0, 10.0))


def loglikelihood_fn(p_dict):
    # p_dict keys follow prior_obj keys order
    p = np.array([p_dict[key] for key in param_names])
    logl, _ = log_likelihood(p)
    return logl


box_size = 2800  # or 1000
n_cores = 80

def run():
    n_live = 5000

    output_path = '/disks/shear16/herle/models/'
   
    filename = output_path + f"nautilus_chain_dennis_NLA_{box_size}_{min_rp_scale_Mpc_h_wgg}_{max_rp_scale_Mpc_h_wgg}.h5"
    
    sampler = Sampler(
        prior_obj,
        loglikelihood_fn,
        n_live=n_live,
        pool=n_cores if n_cores > 1 else None,
        filepath=filename,
        resume=False,
        n_networks=16,
    )

    sampler.run(verbose=True)
    points, log_w, log_l = sampler.posterior()
    weights = np.exp(log_w)
    logz = sampler.log_z
    output_file = (output_path +
                   f"nautilus_chain_dennis_NLA_{box_size}_{min_rp_scale_Mpc_h_wgg}_{max_rp_scale_Mpc_h_wgg}.npz")

    np.savez(output_file,
             samples=points,
             logl=log_l,
             weights=weights,
             logz=logz)
    
    print(f"Saved results to {output_file}")


if __name__ == '__main__':
    run()


