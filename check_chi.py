import numpy as np
import pandas as pd

from astropy.cosmology import FlatLambdaCDM
y3fid = FlatLambdaCDM(H0=69., Om0=0.25, Ob0=0.044)
import re
import h5py


def compute_peak_IA_values(sample, weights=None):
    hist_values_b1, bin_b1_edges=np.histogram(sample[:, 0], range = [0, 5], weights=weights, bins=1000)
    hist_values_b2, bin_b2_edges=np.histogram(sample[:, 1], range = [-5, 5], weights=weights, bins=1000)
    hist_values_a1, bin_a1_edges=np.histogram(sample[:, 2], range = [-50, 50], weights=weights, bins=1000)
    hist_values_a2, bin_a2_edges=np.histogram(sample[:, 3], range = [-50, 50], weights=weights, bins=1000)
    hist_values_a1d, bin_a1d_edges=np.histogram(sample[:, 4], range = [-50, 50], weights=weights, bins=1000)
    
    bin_b1_mids = (bin_b1_edges[1:]+bin_b1_edges[:-1])/2
    bin_b2_mids = (bin_b2_edges[1:]+bin_b2_edges[:-1])/2
    bin_a1_mids = (bin_a1_edges[1:]+bin_a1_edges[:-1])/2
    bin_a2_mids = (bin_a2_edges[1:]+bin_a2_edges[:-1])/2
    bin_a1d_mids = (bin_a1d_edges[1:]+bin_a1d_edges[:-1])/2
    
    b1_hist = pd.DataFrame(data={'x':bin_b1_mids, 'y':hist_values_b1})
    b2_hist = pd.DataFrame(data={'x':bin_b2_mids, 'y':hist_values_b2})
    a1_hist = pd.DataFrame(data={'x':bin_a1_mids, 'y':hist_values_a1})
    a2_hist = pd.DataFrame(data={'x':bin_a2_mids, 'y':hist_values_a2})
    a1d_hist = pd.DataFrame(data={'x':bin_a1d_mids, 'y':hist_values_a1d})
    

    b1_sample = b1_hist[b1_hist.index==b1_hist.y.idxmax()].x.values
    b2_sample = b2_hist[b2_hist.index==b2_hist.y.idxmax()].x.values
    a1_sample = a1_hist[a1_hist.index==a1_hist.y.idxmax()].x.values
    a2_sample = a2_hist[a2_hist.index==a2_hist.y.idxmax()].x.values
    a1d_sample = a1d_hist[a1d_hist.index==a1d_hist.y.idxmax()].x.values

    p = [np.round(b1_sample[0], 2), np.round(b2_sample[0], 2), np.round(a1_sample[0], 2), np.round(a2_sample[0], 2), np.round(a1d_sample[0], 2)]

    #return np.round(b1_sample[0], 2), np.round(b2_sample[0], 2), np.round(a1_sample[0], 2), np.round(a2_sample[0], 2), np.round(a1d_sample[0], 2)
    return p

def read_nautilus_samples(npz_filename):
    data = np.load(npz_filename)
    samples = data['samples']        # shape (Nsamples, Nparams)
    weights = data['weights']        # shape (Nsamples,)
    logl = data['logl']              # shape (Nsamples,)
    # You can ignore logz here for plotting
    
    # If you want unweighted samples (e.g., median estimates), you can do weighted resampling or use the weights directly.
    # For simplicity, here we just return samples and weights.
    return samples, weights, logl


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

##
min_rp_scale_Mpc_h_wgg = 5.0
min_rp_scale_Mpc_h_wgp = 5.0
max_rp_scale_Mpc_h_wgg = 100.0
max_rp_scale_Mpc_h_wgp = 100.0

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

h = 0.681

filename = '/disks/shear16/herle/models/nautilus_chain_TATT_2800_5_100_splitcalc_scaling_hac.npz'

samples, weights, logl = read_nautilus_samples(filename)

b_1, b_2, a_1, a_2, a_d = compute_peak_IA_values(samples, weights)
b_s = (-4/7)*(b_1 - 1)
b_3nl = b_1 - 1

wgg_1 = np.load('/disks/shear16/herle/models/non_limber/pimax100_2/wgg_1.npy')
wgg_2 = np.load('/disks/shear16/herle/models/non_limber/pimax100_2/wgg_2.npy')
wgg_3 = np.load('/disks/shear16/herle/models/non_limber/pimax100_2/wgg_3.npy')
wgg_4 = np.load('/disks/shear16/herle/models/non_limber/pimax100_2/wgg_4.npy')
wgg_5 = np.load('/disks/shear16/herle/models/non_limber/pimax100_2/wgg_5.npy')
wgg_6 = np.load('/disks/shear16/herle/models/non_limber/pimax100_2/wgg_6.npy')
wgg_7 = np.load('/disks/shear16/herle/models/non_limber/pimax100_2/wgg_7.npy')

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

nonlimber_rp = np.loadtxt('/disks/shear16/herle/models/non_limber/pimax100_2/w_gg_z0.0.txt')[:, 0]/ h

nonlimber_wgg = (b_1**2 * wgg_1) + (b_1*b_2*wgg_2) + (0.25*b_2**2*wgg_3)+ (b_1*b_s*wgg_4) + (0.5 * b_2*b_s*wgg_5) + (0.25*b_s**2 * wgg_6)+(b_1*b_3nl*wgg_7) 
nonlimber_wgg /= h

import pyccl as ccl
import pyccl.nl_pt as pt
cosmo = ccl.Cosmology(Omega_c=0.306-0.0486, Omega_b=0.0486, h=0.681, sigma8 = 0.807, n_s=0.967)

c_1,c_d,c_2 = pt.translate_IA_norm(cosmo, 0.0, a1=a_1, a1delta=a_d, a2=a_2, Om_m2_for_c2 = False)
nonlimber_wgp = (b_1*((c_1 *wgp_1) + (c_d*wgp_2) + (c_2*wgp_3)))
nonlimber_wgp /= h



corr_model_wgg_interpol = np.interp(wgp_rp_cut, nonlimber_rp, nonlimber_wgg)

corr_model_wgp_interpol = np.interp(wgp_rp_cut, nonlimber_rp, nonlimber_wgp)

corr_model_interpol = np.concatenate([corr_model_wgg_interpol, corr_model_wgp_interpol])


delta = (corr - corr_model_interpol)
inv_cov = np.linalg.pinv(cov_mat)
chisq = delta.dot(inv_cov.dot(delta.T))

p = [b_1, b_2, a_1, a_2, a_d]
print('Best-fit parameters: ', p)
print('Chi2: ', chisq) 
print('Reduced Chi2: ', chisq/(len(corr)-len(p)))
