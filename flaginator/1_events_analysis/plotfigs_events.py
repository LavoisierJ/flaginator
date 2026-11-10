"""
This algorithm plots the figs for events selected by the flaginator.
"""

import grand.analysis.fitting as fit
import grand.analysis.signals.extraction as ext
import grand.analysis.constants as cons
import grand.analysis.geom as geom
from grand import Geodetic

import flaginator.basics.save_figs as sf

import numpy as np
import awkward as ak
import os


year = "2026"
month = "03"

# type_of_file = "CRC_events_month.json"
type_of_file = "Flagged_events_month.json"
format = 'png'

# CRC_events = ak.from_json(f"/sps/grand/jlavoisier/output/data_treatment/{year}/{month}/{type_of_file}")

with open("/sps/grand/jlavoisier/output/data_treatment/2026/02/GP80_20260211_004035_RUN10206_CD_20dB-GP65-51DUs-512trace-FY2Float-dunhuangsiteTestGPU-CD-100000-7.root/Flagged_events.json", "rb") as f:
    CRC_events = ak.from_json(f)

save_dir = f"/sps/grand/jlavoisier/output/data_treatment/fig/{year}/{month}/"
list_antennas_xyz = np.loadtxt('/pbs/home/j/jlavoisier/flaginator/flaginator/basics/list_antennas_GP80_xyz_origin_0_rtk.txt')



for i in range(len(CRC_events)) :
    file = CRC_events[i]['fname']
    date = file.split('_')[1] + '_' + file.split('_')[2]
    root_index = CRC_events[i]['event_id']
    save_path = f"{save_dir}{file}/{root_index}/"
    os.makedirs(save_path, exist_ok=True)

    # ------- Plot arrival direction --------
    theta = CRC_events[i]['theta']
    phi = CRC_events[i]['phi']
    sf.direction_arrival(f'{save_path}/arrival.{format}',
                        root_index,
                        date,
                        np.array([theta, phi])
                        )
    
    # ------- Plot polarisation --------
    polarisation_values = CRC_events[i]['polar']
    sf.polar_distrib(f'{save_path}/polar_distrib.{format}',
                    root_index,
                    date,
                    polarisation_values
                    )
    
    # -------- Plot traces --------
    list_traces_X = CRC_events[i]['trace_X']
    list_traces_Y = CRC_events[i]['trace_Y']
    list_traces_Z = CRC_events[i]['trace_Z']
    list_traces = np.swapaxes(np.array([list_traces_X, list_traces_Y, list_traces_Z]), 0, 1)

    list_du_id = CRC_events[i]['du_id']

    sf.trace_zoom(f'{save_path}/trace_zoom.{format}',
                root_index,
                date,
                list_traces,
                list_du_id
                )

    # -------- Plot footprint --------
    time_trigger = CRC_events[i]['trig_time_sec'] + CRC_events[i]['trig_time_ns']*1e-9
    max_traces = np.max(np.max(list_traces, axis=2), axis=1)

    sf.footprint(f'{save_path}/footprint.{format}',
                root_index,
                date,
                list_antennas_xyz,
                time_trigger,
                max_traces,
                list_du_id,
                CRC_events[i]['chi2_swf'],
                list_antennas_xyz[:,0],
                save=True
                )

    # -------- Plot delay plots SWF --------
    SWF_coord = np.array([CRC_events[i]['x'], CRC_events[i]['y'], CRC_events[i]['z']])

    sf.delay_plots_SWF(f'{save_path}/delay_plots_SWF.{format}',
                        root_index,
                        date,
                        list_antennas_xyz,
                        list_du_id,
                        time_trigger,
                        SWF_coord,
                        CRC_events[i]['chi2_swf'],
                        save=True
                        )
    

    # If we are plotting information of events not cut by ADF cut, pass the ADF related plots
    if type_of_file == "Flagged_events_month.json":
        continue


    # -------- Plot ADF amplitudes --------
    peak_amps = np.array([ext.get_peak_amplitude(list_traces[k], channels=[0,1,2])
            for k in range(len(list_traces))])

    x_ants = np.zeros((len(time_trigger), 3), dtype=np.float32)
    for j in range(len(time_trigger)) :
        x_ants[j] = list_antennas_xyz[list_antennas_xyz[:,0] == list_du_id[j]][0,1:4]

    theta_adf, phi_adf, delta_omega, scaling_factor = fit.recons_ADF(theta, 
                                                                    phi, 
                                                                    peak_amps, 
                                                                    x_ants, 
                                                                    SWF_coord
                                                                    )
    eta, omega, omega_cr, l_ant, amplitude_model = fit.ADF_parameters(theta_adf, 
                                                                    phi_adf, 
                                                                    delta_omega, 
                                                                    scaling_factor, 
                                                                    x_ants, 
                                                                    SWF_coord, 
                                                                    groundAltitude=cons.groundAltitude, 
                                                                    Bvec=cons.Bvec
                                                                    )
    best_params = theta_adf, phi_adf, delta_omega, scaling_factor
    omega_cr_mean = np.mean(omega_cr)
    l_ant_mean = np.mean(geom.distance_source_antenna(x_ants,SWF_coord))

    w ,adf_f = fit.ADF_fun(l_ant_mean,
                        scaling_factor,
                        omega_cr_mean,
                        delta_omega)

    ftit_adf = (
        rf"$\Theta = {np.rad2deg(theta):.1f}^\circ, "
        rf"\Phi = {np.rad2deg(phi):.1f}^\circ, "
        rf"\chi^2_\mathrm{{adf}} / \mathrm{{ndf}} = {CRC_events[i]['chi2_adf']:.2f}$"
    )

    sf.angular_distribution_function(f'{save_path}/ADF.{format}',
                                root_index,
                                date,
                                omega,
                                peak_amps,
                                amplitude_model,
                                omega_cr_mean,
                                adf_f,
                                w,
                                ftit_adf
                                )
    
    # ---------- Plot Footprint ADF ----------

    sf.footprint_adf(f'{save_path}/footprint_adf.{format}',
                x_ants,
                list_antennas_xyz,
                theta,
                phi,
                SWF_coord,
                amplitude_model,
                omega_cr_mean,
                ftit_adf,
                save=True
                )