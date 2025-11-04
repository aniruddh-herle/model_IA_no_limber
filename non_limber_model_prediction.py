import numpy as np
from scipy.interpolate import interp1d

# import fastpt
import fastpt as fpt
import fastpt.HT as HT

import pyccl as ccl
import pyccl.ccllib as lib
import pyccl.nl_pt as pt

import pandas as pd

import argparse
import h5py
import re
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

cosmo = ccl.Cosmology(Omega_c=0.306-0.0486, Omega_b=0.0486, h=0.681, sigma8 = 0.815, n_s=0.967)

parser = argparse.ArgumentParser()
parser.add_argument('-n_cores', type=int, default=80, help='Number of CPU cores to use for multiprocessing.')
args = parser.parse_args()


log10kmin = -5
log10kmax = 3
k=np.logspace(log10kmin, log10kmax, 1000001)



IA_model = 'TATT' # or 'NLA'


flamingo_file_path = f'/disks/shear16/herle/power_spectra/L2p8_m9.hdf5'
P_flamingo, k_flamingo, a_flamingo = read_flamingo_power_spectrum(flamingo_file_path)



ptc_wgg = pt.PTCalculator(with_NC=True, with_IA=False, file_path=flamingo_file_path,
                        log10k_min=log10kmin, log10k_max=log10kmax, nk_per_decade=20)


ptc_wgp = pt.PTCalculator(with_NC=True, with_IA=True, file_path=flamingo_file_path,
                        log10k_min=log10kmin, log10k_max=log10kmax, nk_per_decade=20)

z_i = 0.0 

def get_Pgg_terms():

    

    # Galaxy biases   
    b_1 = 1.0
    b_2 = 1.0
    # b_s = (-4/7)*(b_1 - 1)
    # b_3nl = b_1 - 1
    b_s = 1.0
    b_3nl = 1.0

    # Number counts (galaxy clustering)
    ptt_g = pt.PTNumberCountsTracer(b1=b_1, b2=b_2, bs=b_s, b3nl = b_3nl)

    # Calculate some power spectra with FAST-PT
    # Galaxies x galaxies.
    pk_gg = pt.get_pt_pk2d(cosmo, ptt_g, ptc=ptc_wgg, nonlin_pk_type='flamingo', a_arr=a_flamingo)


    pk_gg_z1 = pk_gg.components["term1"].eval(k, 1./(1+z_i), cosmo)
    pk_gg_z2 = pk_gg.components["term2"].eval(k, 1./(1+z_i), cosmo)
    pk_gg_z3 = pk_gg.components["term3"].eval(k, 1./(1+z_i), cosmo)
    pk_gg_z4 = pk_gg.components["term4"].eval(k, 1./(1+z_i), cosmo)

    
    pk_gg_z5 = pk_gg.components["term5"].eval(k, 1./(1+z_i), cosmo)
    pk_gg_z6 = pk_gg.components["term6"].eval(k, 1./(1+z_i), cosmo)
    pk_gg_z7 = pk_gg.components["term7"].eval(k, 1./(1+z_i), cosmo)
    

    return pk_gg_z1, pk_gg_z2, pk_gg_z3, pk_gg_z4, pk_gg_z5, pk_gg_z6, pk_gg_z7

def get_Pgi_terms():

    # Galaxy biases   
    b_1 = 1.0
    b_2 = 1.0
    # b_s = (-4/7)*(b_1 - 1)
    # b_3nl = b_1 - 1
    b_s = 1.0
    b_3nl = 1.0

    # Biases for IAs.
    if IA_model == 'NLA':
        a_1 = 1.0
        a_2 = 0.0
        a_d = 0.0
    elif IA_model == 'TATT':   
        a_1 = 1.0
        a_2 = 1.0
        a_d = 1.0

   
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
    

    # Evaluate individual terms
    pk_gi_z1 = pk_gi.components["term1"].eval(k, 1./(1+z_i), cosmo)
    pk_gi_z2 = pk_gi.components["term2"].eval(k, 1./(1+z_i), cosmo)
    pk_gi_z3 = pk_gi.components["term3"].eval(k, 1./(1+z_i), cosmo)

    

    return pk_gi_z1, pk_gi_z2, pk_gi_z3


# Dictionary with the cosmological parameters, must be compatible as pyccl cosmology input
cosmology_dict = {'Omega_c':0.306-0.0486, 'Omega_b':0.0486, 'h':0.681, 'A_s':2.099e-9, 'n_s':0.967}
integration_options={'kmin':1e-5, 'kmax':1e3, 'rel_eps':1e-5, 'n_spline':500}
redshift = [0.]
interpolation_settings = {'r_min_over_h':1, 'r_max_over_h':100, 'number_of_points':20}
multipoles_options = {'mu_r_spline_number':50, 'perpendicular_scale_cut_over_h': 0.1}
simulation_settings = {'pi_max_over_h':20}
workdir = '.'
sim_outputdir = '/disks/shear16/herle/models/non_limber/pimax20/'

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

pk_gg_z1, pk_gg_z2, pk_gg_z3, pk_gg_z4, pk_gg_z5, pk_gg_z6, pk_gg_z7 = get_Pgg_terms()

# np.save('/disks/shear16/herle/code/ps_comp/pk_gg_z1_nlimber.npy', pk_gg_z1)
# np.save('/disks/shear16/herle/code/ps_comp/pk_gg_z2_nlimber.npy', pk_gg_z2)
# np.save('/disks/shear16/herle/code/ps_comp/pk_gg_z3_nlimber.npy', pk_gg_z3)
# np.save('/disks/shear16/herle/code/ps_comp/pk_gg_z4_nlimber.npy', pk_gg_z4)
# np.save('/disks/shear16/herle/code/ps_comp/pk_gg_z5_nlimber.npy', pk_gg_z5)
# np.save('/disks/shear16/herle/code/ps_comp/pk_gg_z6_nlimber.npy', pk_gg_z6)
# np.save('/disks/shear16/herle/code/ps_comp/pk_gg_z7_nlimber.npy', pk_gg_z7)


print('wgg_1')
wgg_1 = get_wgg_terms(pk_gg_z1)
np.save(sim_outputdir+'/wgg_1.npy', wgg_1)

print('wgg_2')
wgg_2 = get_wgg_terms(pk_gg_z2)
np.save(sim_outputdir+'/wgg_2.npy', wgg_2)

print('wgg_3')
wgg_3 = get_wgg_terms(pk_gg_z3)
np.save(sim_outputdir+'/wgg_3.npy', wgg_3)

print('wgg_4')
wgg_4 = get_wgg_terms(pk_gg_z4)
np.save(sim_outputdir+'/wgg_4.npy', wgg_4)

print('wgg_5')
wgg_5 = get_wgg_terms(pk_gg_z5)
np.save(sim_outputdir+'/wgg_5.npy', wgg_5)

print('wgg_6')
wgg_6 = get_wgg_terms(pk_gg_z6)
np.save(sim_outputdir+'/wgg_6.npy', wgg_6)

print('wgg_7')
wgg_7 = get_wgg_terms(pk_gg_z7)
np.save(sim_outputdir+'/wgg_7.npy', wgg_7)

pk_gp_z1, pk_gp_z2, pk_gp_z3 = get_Pgi_terms()

# np.save('/disks/shear16/herle/code/ps_comp/pk_gp_z1_nlimber.npy', pk_gp_z1)
# np.save('/disks/shear16/herle/code/ps_comp/pk_gp_z2_nlimber.npy', pk_gp_z2)
# np.save('/disks/shear16/herle/code/ps_comp/pk_gp_z3_nlimber.npy', pk_gp_z3)


print('wgp_1')
wgp_1 = get_wgp_terms(pk_gp_z1)
np.save(sim_outputdir+'/wgp_1.npy', wgp_1)

print('wgp_2')
wgp_2 = get_wgp_terms(pk_gp_z2)
np.save(sim_outputdir+'/wgp_2.npy', wgp_2)

print('wgp_3')
wgp_3 = get_wgp_terms(pk_gp_z3)
np.save(sim_outputdir+'/wgp_3.npy', wgp_3)