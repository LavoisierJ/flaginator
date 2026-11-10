#!/bin/bash -l

# SLURM options:

#SBATCH --job-name=SWF_quant    # Nom du job
#SBATCH --output=/pbs/home/j/jlavoisier/pipeline_lab/SWF_quant/out_files/%j_model_train.log   # Standard output et error log

#SBATCH --partition=htc          # Choix de partition (htc par défaut)

#SBATCH --ntasks=1                    # Exécuter une seule tâche
#SBATCH --mem=10000                    # Mémoire en MB par défaut
#SBATCH --time=7-00:00:00             # Délai max = 7 jours

#SBATCH --mail-user=lavoisie@iap.fr   # Où envoyer l'e-mail
#SBATCH --mail-type=END,FAIL          # Événements déclencheurs (NONE, BEGIN, END, FAIL, ALL)

#SBATCH --licenses=sps                # Déclaration des ressources de stockage et/ou logicielles

# Commandes à soumettre :

conda activate grandlib_test

python flaginator.py /sps/grand/data/gp80/GrandRoot/2026/03/GP80_20260306_015525_RUN10215_CD_20dB-GP65-46DUs-512trace-FY2Float-Wonlinefilter20evts-CD-100000-305.root