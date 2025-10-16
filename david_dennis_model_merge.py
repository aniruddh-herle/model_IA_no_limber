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


def read_flamingo_power_spectrum(file_path):
    with h5py.File(file_path, 'r') as f:
        z_keys = sorted([key for key in f.keys() if re.match(r"z=\d+\.\d+", key)],
                        key=lambda k: float(k.split('=')[1]))
        a_list, pk_list, k_list = [], [], []
        for zkey in z_keys:
            z = float(zkey.split('=')[1])
            a = 1.0 / (1.0 + z)
            k = f[f"{zkey}/k"][:]
            p = f[f"{zkey}/P(k)"][:]
            k_list.append(k)
            pk_list.append(p)
            a_list.append(a)

    a_array = np.array(a_list)
    k_array = k_list[0]
    P_array = np.array(pk_list).T

    sort_idx = np.argsort(a_array)
    a_array = a_array[sort_idx]
    P_array = P_array[:, sort_idx]

    return P_array, k_array, a_array


def interpolate_flamingo_to_fastpt_grid(P_flamingo, k_flamingo, k_target):
    """Interpolate Flamingo P(k) onto a log-spaced FAST-PT k-grid."""
    P_interp = np.zeros((len(k_target), P_flamingo.shape[1]))
    for i in range(P_flamingo.shape[1]):
        valid = (P_flamingo[:, i] > 0) & (k_flamingo > 0)
        if np.sum(valid) < 2:
            raise ValueError(f"Too few valid points to interpolate at redshift index {i}")
        pk_interp = interp1d(
            np.log(k_flamingo[valid]),
            np.log(P_flamingo[valid, i]),
            kind='linear',
            bounds_error=False,
            fill_value="extrapolate"
        )
        P_interp[:, i] = np.exp(pk_interp(np.log(k_target)))
    return P_interp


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
cosmo = ccl.Cosmology(Omega_c=0.306-0.0486, Omega_b=0.0486, h=0.681, sigma8 = 0.807, n_s=0.967)

rp = wgg_rp_cut #np.logspace(np.log10(0.145), np.log10(26.09), bins_rp)

z = 0

log10kmin = -5
log10kmax = 2
k=np.logspace(log10kmin, log10kmax, 10001)



IA_model = args.IA_model  # or 'NLA'

z_i = 0.0

flamingo_file_path = f'/disks/shear16/herle/power_spectra/L2p8_m9.hdf5'

P_flamingo, k_flamingo, a_flamingo = read_flamingo_power_spectrum(flamingo_file_path)
P_flamingo_resampled = interpolate_flamingo_to_fastpt_grid(P_flamingo, k_flamingo, k)

ptc_wgg = pt.PTCalculator(with_NC=True, with_IA=False, file_path=flamingo_file_path,
                        log10k_min=log10kmin, log10k_max=log10kmax, nk_per_decade=20)


ptc_wgp = pt.PTCalculator(with_NC=True, with_IA=True, file_path=flamingo_file_path,
                        log10k_min=log10kmin, log10k_max=log10kmax, nk_per_decade=20)


def get_Pgg_terms():

    

    # Galaxy biases   
    b_1 = 1.0
    b_2 = 1.0
    b_s = (-4/7)*(b_1 - 1)
    b_3nl = b_1 - 1

    # Number counts (galaxy clustering)
    ptt_g = pt.PTNumberCountsTracer(b1=b_1, b2=b_2, bs=b_s, b3nl = b_3nl)

    # Calculate some power spectra with FAST-PT
    # Galaxies x galaxies.
    pk_gg = pt.get_pt_pk2d(cosmo, ptt_g, ptc=ptc_wgg, nonlin_pk_type='flamingo', a_arr=a_flamingo)

    

    z_i = 0.0
    #pk_gg_z = pk_gg.eval(k,1./(1+z_i),cosmo)


    pk_gg_z1 = pk_gg.components["term1"].eval(k, 1./(1+z_i), cosmo)
    pk_gg_z2 = pk_gg.components["term2"].eval(k, 1./(1+z_i), cosmo)
    pk_gg_z3 = pk_gg.components["term3"].eval(k, 1./(1+z_i), cosmo)
    pk_gg_z4 = pk_gg.components["term4"].eval(k, 1./(1+z_i), cosmo)
    pk_gg_z5 = pk_gg.components["term5"].eval(k, 1./(1+z_i), cosmo)
    pk_gg_z6 = pk_gg.components["term6"].eval(k, 1./(1+z_i), cosmo)
    pk_gg_z7 = pk_gg.components["term7"].eval(k, 1./(1+z_i), cosmo)
    

    return rp, pk_gg_z1, pk_gg_z2, pk_gg_z3, pk_gg_z4, pk_gg_z5, pk_gg_z6, pk_gg_z7

def get_Pgi_terms():

    # Galaxy biases   
    b_1 = 1.0
    b_2 = 1.0
    b_s = (-4/7)*(b_1 - 1)
    b_3nl = b_1 - 1

    # Biases for IAs.
    if IA_model == 'NLA':
        a_1 = 1.0
        a_2 = 0.0
        a_d = 0.0
    elif IA_model == 'TATT':   
        a_1 = 1.0
        a_2 = 1.0
        a_d = 1.0

    z_i = 0.0
    # Let's convert the a_IA values into the correctly normalized c_IA values

    c_1,c_d,c_2 = pt.translate_IA_norm(cosmo, z_i, a1=a_1, a1delta=a_d, a2=a_2, Om_m2_for_c2 = False)

    # Number counts (galaxy clustering)
    ptt_g = pt.PTNumberCountsTracer(b1=b_1, b2=b_2, bs=b_s, b3nl = b_3nl)
    #ptt_g = pt.PTNumberCountsTracer(b1=b_1)
    
    # Intrinsic alignments
    if IA_model == 'NLA':
        ptt_i = pt.PTIntrinsicAlignmentTracer(c1=c_1)
    else:
        ptt_i = pt.PTIntrinsicAlignmentTracer(c1=c_1, c2=c_2, cdelta=c_d)
    pk_gi = pt.get_pt_pk2d(cosmo, ptt_g, tracer2=ptt_i, ptc=ptc_wgp, nonlin_pk_type='flamingo', a_arr=a_flamingo)
    

    #pk_gi_z = pk_gi.eval(k,1./(1+z_i),cosmo)

    # Evaluate individual terms
    pk_gi_z1 = pk_gi.components["term1"].eval(k,1./(1+z_i),cosmo)
    pk_gi_z2 = pk_gi.components["term2"].eval(k, 1./(1+z_i), cosmo)
    pk_gi_z3 = pk_gi.components["term3"].eval(k, 1./(1+z_i), cosmo)

    

    return rp, pk_gi_z1, pk_gi_z2, pk_gi_z3


# Dictionary with the cosmological parameters, must be compatible as pyccl cosmology input
cosmology_dict = {'Omega_c':0.306-0.0486, 'Omega_b':0.0486, 'h':0.681, 'A_s':2.099e-9, 'n_s':0.967}
integration_options={'kmin':1e-5, 'kmax':500, 'rel_eps':1e-5, 'n_spline':300}
redshift = [0.]
interpolation_settings = {'r_min_over_h':min_rp_scale_Mpc_h_wgg, 'r_max_over_h':max_rp_scale_Mpc_h_wgg, 'number_of_points':len(rp)}
multipoles_options = {'mu_r_spline_number':50, 'perpendicular_scale_cut_over_h': 0.1}
simulation_settings = {'pi_max_over_h':100}
workdir = '.'
sim_outputdir = '/disks/shear16/herle/models/dennis3/'

import logging

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
ch = logging.StreamHandler()
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
ch.setFormatter(formatter)
logger.addHandler(ch)

from calculate_prediction_base import fitIntrinsicAlignmentAmplitude


def get_wgg_terms(pgg_i):

    prediction_calculator = fitIntrinsicAlignmentAmplitude(
        cosmology_dict=cosmology_dict, 
        integration_options=integration_options, 
        redshift=redshift, 
        interpolation_settings=interpolation_settings, 
        k_user=k,
        multipoles_options=multipoles_options,
        simulation_settings=simulation_settings, 
        use_nonlinear_power_spectrum = pgg_i,
        logger=logger,
        workdir=workdir,
        sim_outputdir=sim_outputdir)

    # Simulate the model for later use. Takes roughly 2 min per redshift, but only needs to be done once.
    # EXCEPT IF YOU CHANGE CLASS INPUT PARAMETERS AND THE CODE DOES NOT CHECK FOR THIS. If you do, then put resimulate=True
    resimulate=True
    prediction_calculator.simulate_projection(resimulate=resimulate, projection_type='gg', n_cores=args.n_cores)

    _, w_gg = prediction_calculator.load_projection(redshift=0., projection_type='gg')

    return np.asarray(w_gg)


def get_wgp_terms(pgp_i):

    prediction_calculator = fitIntrinsicAlignmentAmplitude(
        cosmology_dict=cosmology_dict, 
        integration_options=integration_options, 
        redshift=redshift, 
        interpolation_settings=interpolation_settings, 
        k_user=k,
        multipoles_options=multipoles_options,
        simulation_settings=simulation_settings, 
        use_nonlinear_power_spectrum = pgp_i,
        logger=logger,
        workdir=workdir,
        sim_outputdir=sim_outputdir,
        overwrite_settings=True)

    # Simulate the model for later use. Takes roughly 2 min per redshift, but only needs to be done once.
    # EXCEPT IF YOU CHANGE CLASS INPUT PARAMETERS AND THE CODE DOES NOT CHECK FOR THIS. If you do, then put resimulate=True
    resimulate=True
    prediction_calculator.simulate_projection(resimulate=resimulate, projection_type='gp', n_cores=args.n_cores)

    _, w_gp = prediction_calculator.load_projection(redshift=0., projection_type='gp')

    return np.asarray(w_gp)

rp, pk_gg_z1, pk_gg_z2, pk_gg_z3, pk_gg_z4, pk_gg_z5, pk_gg_z6, pk_gg_z7 = get_Pgg_terms()

wgg_1 = get_wgg_terms(pk_gg_z1)
wgg_2 = get_wgg_terms(pk_gg_z2)
wgg_3 = get_wgg_terms(pk_gg_z3)
wgg_4 = get_wgg_terms(pk_gg_z4)
wgg_5 = get_wgg_terms(pk_gg_z5)
wgg_6 = get_wgg_terms(pk_gg_z6)
wgg_7 = get_wgg_terms(pk_gg_z7)

rp, pk_gp_z1, pk_gp_z2, pk_gp_z3 = get_Pgi_terms()

wgp_1 = get_wgp_terms(pk_gp_z1)
wgp_2 = get_wgp_terms(pk_gp_z2)
wgp_3 = get_wgp_terms(pk_gp_z3)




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
   
    filename = output_path + f"nautilus_chain_{IA_model}_{box_size}_{min_rp_scale_Mpc_h_wgg}_{max_rp_scale_Mpc_h_wgg}_splitpk_dennis_highac.h5"
    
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
                   f"nautilus_chain_{IA_model}_{box_size}_{min_rp_scale_Mpc_h_wgg}_{max_rp_scale_Mpc_h_wgg}_splitpk_dennis_highac.npz")

    np.savez(output_file,
             samples=points,
             logl=log_l,
             weights=weights,
             logz=logz)
    
    print(f"Saved results to {output_file}")


if __name__ == '__main__':
    run()


