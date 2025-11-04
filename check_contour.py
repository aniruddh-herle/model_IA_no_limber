import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from getdist import plots, MCSamples

plt.rcdefaults()
plt.rcParams['figure.figsize'] = (10, 10)
plt.rcParams['font.size'] = 22

def read_nautilus_samples(npz_filename):
    data = np.load(npz_filename)
    samples = data['samples']        # shape (Nsamples, Nparams)
    weights = data['weights']        # shape (Nsamples,)
    logl = data['logl']              # shape (Nsamples,)
    return samples, weights, logl




ranges = {
    'b1': [1.45, 1.6],
    'b2': [-0.6, 0.5],
    'a1': [4.0, 5.4],
    'a2': [-1.0, 3.0],
    'ad': [-2.0, 0.2]  # <-- add whatever limits you want for b_TA/ad
}

# names = ['b1','b2','a1']  
# labels = ['b_1','b_2','A_1']

names = ['b1','b2','a1', 'a2', 'a1d']  
labels = ['b_1','b_2','A_1', 'A_2', 'A_{1\delta}']

filename = '/disks/shear16/herle/models/nautilus_chain_TATT_2800_5_100_pimax20_redshift1.npz'

samples, weights, logl = read_nautilus_samples(filename)
getdist = MCSamples(samples=samples, 
                            weights=weights,
                            names=names, 
                            labels=labels, 
                            ignore_rows=0)

g = plots.get_subplot_plotter()
g.settings.fig_width_inch = 12
g.settings.legend_fontsize = 25
g.settings.fontsize = 25
g.settings.axes_labelsize = 30
g.settings.axes_fontsize = 25


g.triangle_plot(
    [getdist],
    ['b1','b2','a1', 'a2', 'a1d'],
    filled=[True],
    marker_args={'lw':1.5},
    contour_colors=['red'],
    legend_kwargs={'frameon': False, 'ncol': 2}
    )

plt.savefig('/disks/shear16/herle/code/plots/check_contours_z1.png')
plt.close()


