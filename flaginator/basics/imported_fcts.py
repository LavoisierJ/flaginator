import numpy as np
import matplotlib.pyplot as plt

# from scipy.fft import rfftfreq, rfft, irfft
from grand import ECEF, Geodetic, GRANDCS, LTP
# from grand.grandlib_classes.grandlib_classes import *
import grand.dataio.data_handling as rt

from scipy.optimize import differential_evolution

sigma_time_antennas = 5 # in nanoseconds, the time resolution of the antennas
c_light = 299792458.0 # in m/s, the speed of light in vacuum
c_air = 299792458.0/1.0003 # in m/s, the speed of light in air at sea level

coord_DAQ = Geodetic(latitude=40.99434, longitude=93.94177, height=1262)

coord_origin = coord_DAQ

# Number of points in the traces
nb_points_trace = 512

# Position of parameters in the files
# In Rec_coinctable:
pos_time = 2
pos_peak_trace = 3
# In Recons_param_table:
pos_phi = 2
pos_theta = 3
pos_PWF_error = 4
pos_chi2_PWF = 5
pos_chi2_SWF = 6
pos_eV_eB = 7
pos_eV_k = 8
pos_chi2_ADF = 9


"""
The values of the Geomagnetic field are taken on the following site :
https://www.ngdc.noaa.gov/geomag/calculators/magcalc.shtml#igrfwmm

Besides the date, the information that are put in are :
Latitude : 40.993726, N
Longitude : 93.95408339, E
Elevation : GPS, 1205.9284000000027, meters
Model : WMM

The values are usually picked on the 15th of the month.

The geomagnetic field is then expressed in the base (N, E, Up), which is the same basis as the antennas.
"""

B_geo_dict = {202411 : np.array([26581.9, +40.0, - 50077.7])/np.linalg.norm(np.array([26581.9, +40.0, - 50077.7])),
              202412 : np.array([26581.7, +39.4, - 50082.8])/np.linalg.norm(np.array([26581.7, +39.4, - 50082.8])),
              202501 : np.array([26581.5, +38.8, - 50088.1])/np.linalg.norm(np.array([26581.5, +38.8, - 50088.1])),
              202502 : np.array([26581.3, +38.2, - 50093.3])/np.linalg.norm(np.array([26581.3, +38.2, - 50093.3])),
              202503 : np.array([26581.1, +37.6, - 50098.1])/np.linalg.norm(np.array([26581.1, +37.6, - 50098.1])),
              202504 : np.array([26581.0, +37.0, - 50103.4])/np.linalg.norm(np.array([26581.0, +37.0, - 50103.4])),
              202505 : np.array([26580.8, +36.4, - 50108.5])/np.linalg.norm(np.array([26580.8, +36.4, - 50108.5])),
              202506 : np.array([26580.6, +35.8, - 50113.8])/np.linalg.norm(np.array([26580.6, +35.8, - 50113.8])),
              202507 : np.array([26580.4, +35.3, - 50118.9])/np.linalg.norm(np.array([26580.4, +35.3, - 50118.9])),
              202508 : np.array([26580.3, +34.6, - 50124.2])/np.linalg.norm(np.array([26580.3, +34.6, - 50124.2])),
              202509 : np.array([26580.0, +34.0, - 50129.5])/np.linalg.norm(np.array([26580.0, +34.0, - 50129.5])),
              202510 : np.array([26579.9, +33.5, - 50134.6])/np.linalg.norm(np.array([26579.9, +33.5, - 50134.6])),
              202511 : np.array([26579.7, +32.9, - 50139.8])/np.linalg.norm(np.array([26579.7, +32.9, - 50139.8])),
              202512 : np.array([26579.5, +32.3, - 50145.0])/np.linalg.norm(np.array([26579.5, +32.3, - 50145.0])),
              202601 : np.array([26579.3, +31.7, - 50150.2])/np.linalg.norm(np.array([26579.3, +31.7, - 50150.2])),
              202602 : np.array([26579.1, +31.1, - 50155.5])/np.linalg.norm(np.array([26579.1, +31.1, - 50155.5])),
              202603 : np.array([26579.0, +30.5, - 50160.3])/np.linalg.norm(np.array([26579.0, +30.5, - 50160.3])),
              202604 : np.array([26578.8, +29.9, - 50165.6])/np.linalg.norm(np.array([26578.8, +29.9, - 50165.6])),
              202605 : np.array([26578.6, +29.3, - 50170.7])/np.linalg.norm(np.array([26578.6, +29.3, - 50170.7]))
              }

def get_DU_coord(lat, long, alt, obstime, origin=coord_origin):
    # From GPS to Cartisian coordinates
    geod = Geodetic(latitude=lat, longitude=long, height=alt)
    gcs = GRANDCS(geod, obstime=obstime, location=origin)
    return gcs

def polar_scalar_product(traces,
                         vector,
                         pulse) :
    """
    Entries :
        traces : list of all 3 traces in an antenna for a CD
        vector : geomagnetic field in the array at the time of the event or arrival vector of shower
        pulse : mask indicating where the pulse is in the trace
    Output :
        scalar product between B_geo and the polarization indicated by the antenna with voltage traces
    """

    V_vect = np.zeros(3)
    # print(np.sum(pulse))
    if np.sum(pulse) > 1 :
        for k in range(3) :
            V_vect[k] = np.max(traces[k][pulse]) - np.min(traces[k][pulse])
            e_vect = V_vect / np.sqrt(np.sum(V_vect**2)) # Unitary vector in the direction of V
            scalar_product = np.dot(vector, e_vect)
    else :
        scalar_product = 2
    
    return scalar_product


def plot_loghist(x, bins, label, alpha):
    """
    Plot histogram in log scale
    """
    hist, bins = np.histogram(x, bins=bins)
    logbins = np.logspace(np.log10(bins[0]),np.log10(bins[-1]),len(bins))
    plt.hist(x, bins=logbins, label=label, alpha=alpha)
    plt.xscale('log')


def pass_matrix_eventsyst(theta_pred,
                        phi_pred,
                        coord_xyz,
                        source_point
                        ) :
    """
    Inputs :
        theta_pred : scalar, zenith angle in rad of direction arrival of an event
        phi_pred : scalar, azimuth angle in rad of direction arrival of an event
        coord_xyz : array of shape (-1,3), points to be rotated
        source_point : array of shape (3,), source point of the EAS
    Output :
        points in the coordonate system of the event, pointed by PWF,
        as a new cartesian system
    """
    Q = np.array([[-np.sin(theta_pred)*np.cos(phi_pred), -np.cos(theta_pred)*np.cos(phi_pred), np.sin(phi_pred)],
                   [-np.sin(theta_pred)*np.sin(phi_pred), -np.cos(theta_pred)*np.sin(phi_pred), -np.cos(phi_pred)],
                   [-np.cos(theta_pred), np.sin(theta_pred), 0]]).T
    new_coord = np.zeros(np.shape(coord_xyz))
    coord_translated = np.add(coord_xyz, - source_point)
    for i in range(np.shape(new_coord)[0]) :
        new_coord[i] = np.matmul(Q, coord_translated[i])
    return(new_coord)


def point_isin_cone(cone_angle,
                    coord_point_test
                    ) :
    """
    Inputs :
        cone_angle : scalar, opening angle in rad of the cone
        coord_point_test : array of shape (-1,3), points to be tested (in the coordinates system of the cone)
    Output :
        array of booleans of shape (-1,), True if point i is contained in the cone
        False otherwise
    """
    n = np.shape(coord_point_test)[0]
    mask = np.full((n), False)
    for i in range(n) :
        mask[i] = (coord_point_test[i][1]**2 + coord_point_test[i][2]**2 <= (np.sin(cone_angle)*coord_point_test[i][0])**2)
    return(mask)