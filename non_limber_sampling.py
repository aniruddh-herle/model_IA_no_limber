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



parser = argparse.ArgumentParser()
parser.add_argument('-box_size', type=float, default=2800, help='Size of the box.')
parser.add_argument('-min_rp_scale_Mpc_h', type=float, default=5, help='Minimum rp scale to fit.')
parser.add_argument('-max_rp_scale_Mpc_h', type=float, default=100, help='Maximum rp scale to fit.')
parser.add_argument('-n_cores', type=int, default=80, help='Number of CPU cores to use for multiprocessing.')
parser.add_argument('-IA_model', type=str, default='TATT', help='Which IA model to use: NLA or TATT')
args = parser.parse_args()

min_rp_scale_Mpc_h_wgg = args.min_rp_scale_Mpc_h
min_rp_scale_Mpc_h_wgp = args.min_rp_scale_Mpc_h
max_rp_scale_Mpc_h_wgg = args.max_rp_scale_Mpc_h
max_rp_scale_Mpc_h_wgp = args.max_rp_scale_Mpc_h


# print(max_rp_scale_Mpc_h_wgg)

run = 'L2800N5040'  # or 'L1000N1800'

wgg_measured = pd.read_hdf(f'/disks/shear16/herle/correlations1/correlations_galaxy_{run}_HYDRO_FIDUCIAL_0.0.h5')[['wgg_rp', 'wgg_xip']]
wgp_measured = pd.read_hdf(f'/disks/shear16/herle/correlations1/correlations_galaxy_{run}_HYDRO_FIDUCIAL_0.0.h5')[['wgp_rp', 'wgp_xip']]


wgg_JK_measured = np.load(f'/disks/shear16/herle/correlations1/wgg_xip_jk_galaxy_{run}_HYDRO_FIDUCIAL_0.0.npy')
wgp_JK_measured = np.load(f'/disks/shear16/herle/correlations1/wgp_xip_jk_galaxy_{run}_HYDRO_FIDUCIAL_0.0.npy')

min_rp_scale_wgg = min_rp_scale_Mpc_h_wgg 
min_rp_scale_wgp = min_rp_scale_Mpc_h_wgp 
max_rp_scale_wgg = max_rp_scale_Mpc_h_wgg 
max_rp_scale_wgp = max_rp_scale_Mpc_h_wgp 

wgg_rp = wgg_measured["wgg_rp"].values 
wgp_rp = wgp_measured["wgp_rp"].values 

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

cov_mat = cov_mat 
cov_arr = cov_mat.values  # <<< cache numeric array
inv_cov = np.linalg.pinv(cov_arr)  # <<< cache inverse once


wgg_measured["wgg_xip"] 
wgp_measured["wgp_xip"]

corr = pd.concat([wgg_measured.wgg_xip, wgp_measured.wgp_xip]).to_numpy()
##

# set a cosmology
cosmo = ccl.Cosmology(Omega_c=0.306-0.0486, Omega_b=0.0486, h=0.681, sigma8 = 0.815, n_s=0.967)
h = 0.681
rp = wgg_rp_cut #np.logspace(np.log10(0.145), np.log10(26.09), bins_rp)

IA_model = args.IA_model

wgg_1 = np.load('/disks/shear16/herle/models/non_limber/pimax100_2/wgg_1.npy')
wgg_2 = np.load('/disks/shear16/herle/models/non_limber/pimax100_2/wgg_2.npy')
wgg_3 = np.load('/disks/shear16/herle/models/non_limber/pimax100_2/wgg_3.npy')
wgg_4 = np.load('/disks/shear16/herle/models/non_limber/pimax100_2/wgg_4.npy')
wgg_5 = np.load('/disks/shear16/herle/models/non_limber/pimax100_2/wgg_5.npy')
wgg_6 = np.load('/disks/shear16/herle/models/non_limber/pimax100_2/wgg_6.npy')
wgg_7 = np.load('/disks/shear16/herle/models/non_limber/pimax100_2/wgg_7.npy')
rp_non_limber = np.loadtxt('/disks/shear16/herle/models/non_limber/pimax100_2/w_gg_z0.0.txt')[:, 0]

scaling_wgg = 1.0/(np.pi**2)

wgg_1 *= scaling_wgg
wgg_2 *= scaling_wgg
wgg_3 *= scaling_wgg
wgg_4 *= scaling_wgg
wgg_5 *= scaling_wgg
wgg_6 *= scaling_wgg
wgg_7 *= scaling_wgg

wgp_1 = np.load('/disks/shear16/herle/models/non_limber/pimax100_2/wgp_1.npy')
wgp_2 = np.load('/disks/shear16/herle/models/non_limber/pimax100_2/wgp_2.npy')
wgp_3 = np.load('/disks/shear16/herle/models/non_limber/pimax100_2/wgp_3.npy')

wgp_1 *= -1.0*scaling_wgg
wgp_2 *= -1.0*scaling_wgg
wgp_3 *= -1.0*scaling_wgg

wgg_1 = np.interp(rp, rp_non_limber, wgg_1)
wgg_2 = np.interp(rp, rp_non_limber, wgg_2)
wgg_3 = np.interp(rp, rp_non_limber, wgg_3)
wgg_4 = np.interp(rp, rp_non_limber, wgg_4)
wgg_5 = np.interp(rp, rp_non_limber, wgg_5)
wgg_6 = np.interp(rp, rp_non_limber, wgg_6)
wgg_7 = np.interp(rp, rp_non_limber, wgg_7)

wgp_1 = np.interp(rp, rp_non_limber, wgp_1)
wgp_2 = np.interp(rp, rp_non_limber, wgp_2)
wgp_3 = np.interp(rp, rp_non_limber, wgp_3)


def model_wgg_spec(p):

    # Galaxy biases   
    b_1 = p[0]
    b_2 = p[1]
    b_s = (-4/7)*(b_1 - 1)
    b_3nl = b_1 - 1


    wgg = (b_1**2 * wgg_1) + (b_1*b_2*wgg_2) + (0.25*b_2**2*wgg_3)+ (b_1*b_s*wgg_4) + (0.5 * b_2*b_s*wgg_5) + (0.25*b_s**2 * wgg_6)+(b_1*b_3nl*wgg_7) 
    return rp, wgg

def model_wgp_spec(p):

    b_1 = p[0]

    # Biases for IAs.
    if IA_model == 'NLA':
        a_1 = p[2]
        a_2 = 0.0
        a_d = 0.0
    elif IA_model == 'TATT':   
        a_1 = p[2]
        a_2 = p[3]
        a_d = p[4]

    z_i = 0.0
    # Let's convert the a_IA values into the correctly normalized c_IA values

    c_1,c_d,c_2 = pt.translate_IA_norm(cosmo, z_i, a1=a_1, a1delta=a_d, a2=a_2, Om_m2_for_c2 = False)

    wgp = (b_1*((c_1 *wgp_1) + (c_d*wgp_2) + (c_2*wgp_3)))

    return rp, wgp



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

if IA_model == 'NLA':
    param_names = ['b1', 'b2', 'a1']
    # prior_obj.add_parameter('b1', dist=(0, 5.0))
    # prior_obj.add_parameter('b2', dist=(-5.0, 5.0))
    # prior_obj.add_parameter('a1', dist=(-50.0, 50.0))
    prior_obj.add_parameter('b1', dist=(0, 3.0))
    prior_obj.add_parameter('b2', dist=(-5.0, 5.0))
    prior_obj.add_parameter('a1', dist=(0.0, 10.0))
else:
    param_names = ['b1', 'b2', 'a1', 'a2', 'ad']
    prior_obj.add_parameter('b1', dist=(0, 5.0))
    prior_obj.add_parameter('b2', dist=(-5.0, 5.0))
    prior_obj.add_parameter('a1', dist=(-50.0, 50.0))
    prior_obj.add_parameter('a2', dist=(-50.0, 50.0))
    prior_obj.add_parameter('ad', dist=(-50.0, 50.0))
    # prior_obj.add_parameter('b1', dist=(0, 3.0))
    # prior_obj.add_parameter('b2', dist=norm(0.0, 0.5))
    # prior_obj.add_parameter('a1', dist=(0.0, 10.0))
    # prior_obj.add_parameter('a2', dist=(-1.0, 15.0))
    # prior_obj.add_parameter('ad', dist=(-2.0, 2.0))


def loglikelihood_fn(p_dict):
    # p_dict keys follow prior_obj keys order
    p = np.array([p_dict[key] for key in param_names])
    logl, _ = log_likelihood(p)
    return logl


box_size = args.box_size  # or 1000
n_cores = args.n_cores

def run():
    n_live = 5000

    output_path = '/disks/shear16/herle/models/'
   
    filename = output_path + f"nautilus_chain_{IA_model}_{box_size}_{min_rp_scale_Mpc_h_wgg}_{max_rp_scale_Mpc_h_wgg}_splitcalc_scaling_hac.h5"
    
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
                   f"nautilus_chain_{IA_model}_{box_size}_{min_rp_scale_Mpc_h_wgg}_{max_rp_scale_Mpc_h_wgg}_splitcalc_scaling_hac.npz")

    np.savez(output_file,
             samples=points,
             logl=log_l,
             weights=weights,
             logz=logz)
    
    print(f"Saved results to {output_file}")


if __name__ == '__main__':
    run()
