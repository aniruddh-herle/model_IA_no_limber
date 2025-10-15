import logging

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
ch = logging.StreamHandler()
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
ch.setFormatter(formatter)
logger.addHandler(ch)

import numpy as np
import matplotlib.pyplot as plt
import h5py

 # Dictionary with the cosmological parameters, must be compatible as pyccl cosmology input
cosmology_dict = {'Omega_c':0.27, 'Omega_b':0.045, 'h':0.67, 'A_s':2.1e-9, 'n_s':0.96}

# k-range for the power spectrum integration. The humongous kmax is a numerical necessity at the moment, but does not affect the results
# rel_eps is the allowed relative error in the integration before it is stopped. n_spline is the number of points in the spline interpolation.
# Best to keep your hands away from this. rel_eps=1e-5 and n_spline=300 is safe, but slow.
integration_options={'kmin':1e-5, 'kmax':500, 'rel_eps':1e-5, 'n_spline':300}

# The redshifts at which correlations will be calculated. This has to be a list.
redshift = [0.]

# The scale range at which the correlation will be calculated. The range should be in Mpc/h. (Obligatory *insert swear word of choice here* little h)
# The range should be at least slightly larger than the data range.
interpolation_settings = {'r_min_over_h':1, 'r_max_over_h':140, 'number_of_points':20}

# This are parameters for multipole estimation. Leave them if you are just interested in projection # ALSO DEPRECATED SINCE WE USE HANKEL TRANSFORM NOW
multipoles_options = {'mu_r_spline_number':50, 'perpendicular_scale_cut_over_h': 0.1}

# Properties of the simulation in use. As of now this is only pi_max_over_h, which is the maximum value of the line of sight separation in Mpc/h.
simulation_settings = {'pi_max_over_h':50}

# Working directory
workdir = '.'

# Path to store calculated predictions for faster subsequent runs
sim_outputdir = '/disks/shear16/herle/models/dennis/'

# Number of cores to use for calculating the predictions
n_cores = 1

from calculate_prediction_base import fitIntrinsicAlignmentAmplitude

prediction_calculator = fitIntrinsicAlignmentAmplitude(
    cosmology_dict=cosmology_dict, 
    integration_options=integration_options, 
    redshift=redshift, 
    interpolation_settings=interpolation_settings, 
    multipoles_options=multipoles_options,
    simulation_settings=simulation_settings, 
    logger=logger,
    workdir=workdir,
    sim_outputdir=sim_outputdir,
    )

# Simulate the model for later use. Takes roughly 2 min per redshift, but only needs to be done once.
# EXCEPT IF YOU CHANGE CLASS INPUT PARAMETERS AND THE CODE DOES NOT CHECK FOR THIS. If you do, then put resimulate=True
resimulate=False
prediction_calculator.simulate_projection(resimulate=resimulate, projection_type='gp', n_cores=n_cores)
prediction_calculator.simulate_projection(resimulate=resimulate, projection_type='gg', n_cores=n_cores)

# # currently only the gp22 multipole is implemented.
# prediction_calculator.simulate_xi_gp22(resimulate=resimulate, n_cores=n_cores)

r_gp, w_gp = prediction_calculator.load_projection(redshift=0., projection_type='gp')
r_gg, w_gg = prediction_calculator.load_projection(redshift=0., projection_type='gg')

# Plot the results
plt.loglog(r_gp, w_gp, label=r'projected position-shape correlation  $w_{g+}$ [Mpc/h]')
plt.loglog(r_gg, w_gg, label=r'projected position-position correlation $w_{gg}$ [Mpc/h]')
plt.legend()
plt.xlabel('r [Mpc/h]')
plt.ylabel('correlation')
plt.show()
plt.close()