import numpy as np
import matplotlib.pyplot as plt

import grand.analysis.geom as geom
import grand.analysis.coords.array_shower as co


from flaginator.basics.imported_fcts import c_light, nb_points_trace

dict_channel = {0:'X', 1:'Y'}

def direction_arrival(save_path,
                      event_index,
                      date,
                      PWF_coord,
                      save=True
                      ) :
    """
    Entries :
        save_path : path to save the figure
        date : date of the event in the format YYYYMMDD_HHMMSS
        PWF_coord : zenith and azimuth angle of the event in radiants
        event_index : index of the event in the file
    Output :
        figure of the direction of arrival of the event
    """

    fig = plt.figure(figsize=(7,5))
    ax = fig.add_subplot(projection='polar')
    ax.set_ylim(0,90)
    ax.set_theta_zero_location("N")

    fig.suptitle(f"Event {event_index} on {date}",
                fontsize=19,
                wrap=True
                )

    ax.scatter(PWF_coord[1], 
            PWF_coord[0]*180/np.pi,
            label='outliers',
            s=100,
            marker="*"
            )
    if save:
        plt.savefig(save_path)
        plt.close()
    else: 
        plt.show()


def polar_distrib(save_path,
                  event_index,
                  date,
                  distrib_polar,
                  save=True
                  ) :
    """
    Entries :
        save_path : path to save the figure
        event_index : index of the event in the file
        distrib_polar : array of scalar products between V and B_geo for each antenna
    Output :
        figure of the distribution of the scalar products
    """

    plt.hist(distrib_polar, bins=20)

    plt.title(f"Event {event_index} on {date}",
                fontsize=19,
                wrap=True
                )
    plt.suptitle(f"Mean : {np.mean(np.abs(distrib_polar)):.3f}, median : {np.median(np.abs(distrib_polar)):.3f}")
            
    plt.xlabel(r"$\vec{e}_V \cdot \vec{e}_B$",
            fontsize=19)
    plt.xticks(fontsize = 17)
    plt.ylabel("Counts",
            fontsize=19)
    plt.yticks(fontsize = 17)

    plt.tight_layout()

    if save:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()


def trace_freq(save_path,
               event_index,
               date,
               list_traces,
               list_du_id,
               list_channel,
               save=True
               ) :
    """
    Entries :
        save_path : path to save the figure
        event_index : index of the event in the root file
        date : date of the event in the format YYYYMMDD_HHMMSS
        list_traces : list of traces for each antenna that detected the event
        list_du_id : list of DU ids for each antenna that detected the event
        list_channel : list of channels for each antenna that detected the event
    Output :
        figure of the triggered traces and their frequency spectrum
    """

    t = np.linspace(0, nb_points_trace*2e-9, nb_points_trace) # pulse measured on nb_points_trace*2 ns (2 ns steps)
    nb_ant = len(list_du_id)
    fig, ax = plt.subplots(nb_ant, 2,
                            figsize=(14, nb_ant*2),
                            )

    fig.suptitle(f"Run {date}", y=1)

    xmin = 0.06e8

    for j in range(nb_ant) :
        Fourier = np.fft.fft(list_traces[j][np.int32(list_channel[j])]/1000)
        freq = np.fft.fftfreq(t.shape[-1], d=2e-9)
        Fourier_plot = np.abs(Fourier)
        
        ax[j,0].plot(t*10**6, 
                    list_traces[j][np.int32(list_channel[j])]/1000, 
                    label=f"{list_du_id[j]:.0f}, {dict_channel[list_channel[j]]}")
        ax[j,1].plot(freq, 
                    Fourier_plot)
        
        ax[j,0].sharex(ax[0,0])
        ax[j,0].set_ylabel("Voltage (mV)")
        ax[j,0].legend(loc=1)
        ax[j,0].tick_params(axis="x",direction="in")
        ax[j,0].tick_params(axis="y",direction="in") 

        ax[j,1].sharex(ax[0,1])
        ax[j,1].set_xlim(xmin=xmin)
        ax[j,1].set_ylim(ymax=1.1*np.max(Fourier_plot[freq>xmin]))
        ax[j,1].set_ylabel("FFT Amplitude")
        ax[j,1].tick_params(axis="x",direction="in")
        ax[j,1].tick_params(axis="y",direction="in") 

    ax[-1,0].set_xlabel(r"Time [$\mu$s]")
    ax[-1,1].set_xlabel(r"Frequencies [Hz]")
    fig.tight_layout()

    if save:
        plt.savefig(save_path)
        plt.close()

    else:
        plt.show()


def trace_zoom(save_path,
               event_index,
               date,
               list_traces,
               list_du_id,
               save=True
               ) :
    """
    Entries :
        save_path : path to save the figure
        event_index : index of the event in the root file
        date : date of the event in the format YYYYMMDD_HHMMSS
        list_traces : list of traces for each antenna that detected the event
        list_du_id : list of DU ids for each antenna that detected the event
        date : date of the event in the format YYYYMMDD_HHMMSS
    Output :
        figure of the triggered traces with a zoom on the pulse
    """

    t = np.linspace(0, nb_points_trace*2e-9, nb_points_trace) # pulse measured on nb_points_trace*2 ns (2 ns steps)
    nb_ant = len(list_du_id)
    fig, ax = plt.subplots(nb_ant, 1,
                                figsize=(11, nb_ant*2),
                                )

    fig.suptitle(f"Run {date}", y=1)


    for j in range(nb_ant) :
        
        ax[j].plot(t*10**6, 
                    list_traces[j][0]/1000, 
                    label=f"Channel X")
        
        ax[j].plot(t*10**6, 
                    list_traces[j][1]/1000, 
                    label=f"Channel Y")
        
        ax[j].plot(t*10**6, 
                    list_traces[j][2]/1000, 
                    label=f"Channel Z")

        ax[j].set_xlim(0, 0.8)
        ax[j].sharex(ax[0])
        ax[j].title.set_text(f'DU {list_du_id[j]:.0f}')
        ax[j].set_ylabel("Voltage (mV)")
        ax[j].tick_params(axis="x",direction="in")
        ax[j].tick_params(axis="y",direction="in")
        ax[j].legend(loc=1)

    fig.tight_layout()

    if save:
        plt.savefig(save_path)

        plt.close()
    else:
        plt.show()


def footprint(save_path,
              event_index,
              date,
              list_antennas_xyz,
              time_trigger,
              max_traces,
              list_du_id,
              chi2_SWF_delay,
              list_activated_DU,
              save=True
              ) :
    """
    Entries :
        save_path : path to save the figure
        event_index : index of the event in the file
        date : date of the event in the format YYYYMMDD_HHMMSS
        list_antennas_xyz : array of all antennas in the array with their DU id and their coordinates
        time_trigger : list of time of trigger for each antenna that detected the event
        list_du_id : list of DU ids for each antenna that detected the event
        chi2_SWF_delay : chi2 of the SWF reconstruction used for the footprint plot
        list_activated_DU : list of DU ids activated during run
    Output :
        figure of the footprint of the event
    """

    list_DU = list_antennas_xyz[:,0]

    nb_ant = len(time_trigger)
    antenna_amp = np.zeros(len(list_DU))
    antenna_time_arrival = np.zeros(len(list_DU)) - 100
    antenna_active = np.zeros(len(list_DU), dtype=bool)


    for j in range(nb_ant) :
        # antenna_j = list_antennas[list_antennas[:,0]==np.int32(DU_id_i[j,1])]
        antenna_j = np.argwhere(np.int32(list_DU) == np.int32(list_du_id[j]))
        antenna_amp[antenna_j] = max_traces[j]/1000 # in mV
        antenna_time_arrival[antenna_j] = time_trigger[j]
        
    for l in range(len(list_DU)) :
        if list_DU[l] in list_activated_DU :
            index = np.argwhere(list_activated_DU == list_DU[l])
            antenna_active[index] = True

    mask_trig_ant = (antenna_time_arrival >-10)
    min_arrival_time = np.min(antenna_time_arrival[mask_trig_ant])
    antenna_time_arrival_delay = antenna_time_arrival - min_arrival_time

    antenna_coord = list_antennas_xyz[:,1:]


    x = np.linspace(np.min(antenna_coord[:,0]), np.max(antenna_coord[:,0]), 100)
    y = np.linspace(np.min(antenna_coord[:,1]), np.max(antenna_coord[:,1]), 100)
    X, Y = np.meshgrid(x, y)
    Z = np.zeros(np.shape(X)) + np.mean(antenna_coord[:,2])

    plt.figure(figsize=(8,6))

    plt.scatter(list_antennas_xyz[antenna_active,1], 
                    list_antennas_xyz[antenna_active,2],
                    marker="+",
                    color='black',
                    # label="active DUs"
                    )
    plt.scatter(list_antennas_xyz[np.logical_not(antenna_active),1], 
                    list_antennas_xyz[np.logical_not(antenna_active),2],
                    marker="x",
                    color='red',
                    label="dead DUs")

    for i in range(len(list_DU)) :
        plt.text(list_antennas_xyz[i,1], 
                list_antennas_xyz[i,2], 
                f"{list_DU[i]:.0f}", 
                ha='left')

    cm_time_delay = plt.cm.get_cmap('viridis')

    sc = plt.scatter(list_antennas_xyz[mask_trig_ant][:,1], 
                    list_antennas_xyz[mask_trig_ant][:,2], 
                c=antenna_time_arrival_delay[mask_trig_ant]*1e6, # in microseconds
                cmap=cm_time_delay,
                s=antenna_amp[mask_trig_ant]*10
                # alpha=alpha_time_delay
    )

    cbar_amp = plt.colorbar()

    cbar_amp.set_label(r"Time delay ($\mu$s)", rotation=270, fontsize=17, labelpad=+20)

    plt.title(f"Event {event_index}, Run {date}",
            fontsize=19)


    # plt.xticks([1000, 2000, 3000, 4000], fontsize = 15)
    plt.xlabel("Easting (m)",
            fontsize=17)
    plt.xticks(fontsize = 15)
    plt.ylabel("Northing (m)",
            fontsize=17)
    plt.yticks(fontsize = 15)
    plt.ylim([-3000, 2000])
    plt.legend(title=f"chi2 SWF delay = {chi2_SWF_delay:.2e}\n Voltage (mV)",
            *sc.legend_elements("sizes", num=3, func=lambda s:s/10),
            loc="lower left"
            )
    plt.tick_params(axis="x",direction="in")
    plt.tick_params(axis="y",direction="in")
    plt.axis('equal')

    plt.tight_layout()

    if save:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()


def delay_plots_SWF(save_path,
                    event_index,
                    date,
                    list_antennas_xyz,
                    list_du_id,
                    time_trigger,
                    SWF_coord,
                    chi2_SWF_delay,
                    save=True
                    ) :
    """
    Entries :
        save_path : path to save the figure
        event_index : index of the event in the root file
        date : date of the event in the format YYYYMMDD_HHMMSS
        list_antennas_xyz : array of all antennas in the array with their DU id and their coordinates
        list_DU : list of DU ids for each antenna that detected the event
        antenna_time_arrival : list of time of trigger for each antenna that detected the event
        SWF_coord : array of the (x, y, z) coordinates of the spherical wave fit
        chi2_SWF_delay : chi2 of the SWF reconstruction used for the delay plot
    Output :
        figure of the delay plot of the event
    """

    list_DU = list_antennas_xyz[:,0]
    nb_ant = len(time_trigger)
    antenna_time_arrival = np.zeros(len(list_DU)) - 100
    plt.figure(figsize=(7,7))
    for j in range(nb_ant) :
        # antenna_j = list_antennas[list_antennas[:,0]==np.int32(DU_id_i[j,1])]
        antenna_j = np.argwhere(np.int32(list_DU) == np.int32(list_du_id[j]))
        antenna_time_arrival[antenna_j] = time_trigger[j]
        
    mask_trig_ant_ex = np.array((antenna_time_arrival >-10))

    distance_ant_source = np.zeros(len(antenna_time_arrival[mask_trig_ant_ex]))
    coord_source_event = np.array([SWF_coord[0],
                                SWF_coord[1],
                                SWF_coord[2]])
    for j in range(len(antenna_time_arrival[mask_trig_ant_ex])) :
        distance_ant_source[j] = np.sqrt(np.sum((coord_source_event - list_antennas_xyz[mask_trig_ant_ex][j,1:])**2, axis=0))
    time_delay_rec_SWF = distance_ant_source / (c_light * 1.003) * 1e9 # in nanoseconds

    time_delay_exp = antenna_time_arrival[mask_trig_ant_ex]
    time_delay_exp_ns = time_delay_exp * 1e9
    time_delay_exp_ns = time_delay_exp_ns - np.min(time_delay_exp_ns)
    argmin = np.argmin(time_delay_exp_ns)
    mask_sort_time_delay = np.argsort(time_delay_exp_ns)
    print(antenna_time_arrival[mask_trig_ant_ex])


    time_offset = time_delay_rec_SWF[argmin]


    plt.plot(np.linspace(time_delay_exp_ns[mask_sort_time_delay][0], time_delay_exp_ns[mask_sort_time_delay][-1], 100),
            np.linspace(time_delay_exp_ns[mask_sort_time_delay][0], time_delay_exp_ns[mask_sort_time_delay][-1], 100),
            color='red')

    # print(time_offset)

    plt.scatter(time_delay_exp_ns[mask_sort_time_delay], (time_delay_rec_SWF[mask_sort_time_delay] - time_offset), # enlevé moins
                color='black')

    for i in range(np.sum(mask_trig_ant_ex)) :
        plt.text(time_delay_exp_ns[i], (time_delay_rec_SWF[i] - time_offset), 
                f"{list_DU[mask_trig_ant_ex][i]:.0f}", 
                ha='left')

    plt.title(f"Event {event_index}, Run {date}",
                        fontsize=19)
    plt.suptitle(r"$\chi^2_{SWF}$" + f" : {chi2_SWF_delay:.2E}")
    plt.xlabel("Measured time arrival (ns)",
            fontsize=17)
    plt.xticks(fontsize = 15)
    plt.ylabel("Expected time arrival (ns)",
            fontsize=17)
    plt.yticks(fontsize = 15)

    plt.tight_layout()

    if save:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()


def angular_distribution_function(save_path,
                                  event_index,
                                  date,
                                  omega,
                                  peak_amps,
                                  adf_amplitude,
                                  omega_cr_mean,
                                  adf_f,
                                  w,
                                  ftit_adf,
                                  save=True
                                  ) :

    plt.figure()
    # Peak ADC values measured at each triggered DU
    plt.plot(np.rad2deg(omega),np.asarray(peak_amps),'ob',label="max ADC @ DU") 
    plt.errorbar(np.rad2deg(omega),np.asarray(peak_amps),0.075*np.asarray(peak_amps),fmt='None',marker='o',markerfacecolor='b')
    # ADF amplitude at each DU
    plt.plot(np.rad2deg(omega),adf_amplitude,'+r',label="ADF fit @ DU")    
    # Mean Cherenkov angle for all eta values
    plt.plot([np.rad2deg(omega_cr_mean), np.rad2deg(omega_cr_mean)],[0,max(np.asarray(peak_amps))*1.5],label="mean Cherenkov angle")
    # Mean ADF model
    plt.plot(np.rad2deg(w), adf_f,"--r",label="mean ADF model")

    plt.ylim([0, max(adf_amplitude)*1.5]) 
    plt.xlim([0,1.6])
    plt.xlabel("$\omega$ (deg)",
            fontsize=17)
    plt.xticks(fontsize = 15)
    plt.ylabel("Voltage (ADC)",
            fontsize=17)
    plt.yticks(fontsize = 15)

    plt.legend(loc="best")
    plt.suptitle(f"Event {event_index}, Run {date}",
                        fontsize=19)
    plt.title(ftit_adf,
            fontsize=19)
    plt.tight_layout()
    if save:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()


def footprint_adf(save_path,
                x_ants,
                list_antennas_xyz,
                theta,
                phi,
                SWF_coord,
                amplitude_model,
                omega_cr_mean,
                ftit_adf,
                save=True
                ):
    distm = 5000  # distance in meters
    xmin, xmax = -distm-1000, distm-1000
    ymin, ymax = -distm, distm

    K = co.shower_direction_vector(theta, phi)
    Xcore = geom.compute_core(K, SWF_coord)


    npts = 100
    v_cone = geom.generate_cone_surface_vectors(K, omega_cr_mean, npts)
    # Compute intersection of cone vectors with ground → Cherenkov ellipse
    x_ell = np.zeros((npts,3))
    for i, v in enumerate(v_cone):
        x_ell[i,:] = geom.compute_core(v, SWF_coord)


    plt.figure()
    # Triggered DUs: color and size proportional to amplitude
    sc = plt.scatter(x_ants[:,0], 
                    x_ants[:,1], 
                    c=amplitude_model, 
                    cmap='viridis', 
                    s=np.asarray(amplitude_model), 
                    label="Triggered DUs") 
    # All DUs on site 
    plt.scatter(list_antennas_xyz[:,1], 
                list_antennas_xyz[:,2], 
                marker ='+', color ='red', 
                label="DUs on site") 
    plt.colorbar(sc, label='Peak amplitude (ADC)')
    # Shower direction arrow
    plt.arrow(-Xcore[1]+K[1]*1e3,Xcore[0]-K[0]*1e3, -K[1]*1e3, K[0]*1e3, head_width=1, head_length=1, fc='black', ec='black')
    # Footprint: core position (black dot) and Cherenkov ellipse (dashed line)
    plt.plot(-Xcore[1],Xcore[0],'ko')
    plt.plot(-x_ell[:,1],x_ell[:,0],'--k',linewidth=2)

    plt.xlabel('Easting [m]',
                fontsize=17)
    plt.xticks(fontsize = 15)
    plt.ylabel('Northing [m]',
                fontsize=17)
    plt.yticks(fontsize = 15)
    plt.grid(True)
    # plt.suptitle(fsuptit, fontsize = 10)
    plt.title(ftit_adf,
            fontsize=19)
    plt.legend()
    plt.axis('equal')
    plt.xlim([xmin,xmax])
    plt.ylim([ymin,ymax])
    plt.tick_params(axis="both",direction="in")
    plt.subplots_adjust(left=0.15) 

    if save:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()