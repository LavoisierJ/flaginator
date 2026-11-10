#!/bin/bash
year=2026
month=02

# Path to the directory containing the files
dir_path="/sps/grand/data/gp80/GrandRoot/$year/$month"

# Directory for the output .out files of the SLURM jobs
output_dir_out="/sps/grand/jlavoisier/output/data_treatment/$year/$month"
mkdir -p "$output_dir_out"

# If the directory does not exist, exit the script
if [ ! -d "$dir_path" ]; then
    echo "Le répertoire $dir_path n'existe pas."
    exit 1
fi

# Number of files to process
n=4000

# Get the list of files
mapfile -t listeoffiles < <(ls "$dir_path" | grep -E 'CD') 
# mapfile -t listeoffiles < <(ls "$dir_path" | grep -E 'CD.*51DUs') # if we want to process only the files with x DUs
listeoffiles=("${listeoffiles[@]:0:n}") # Take the first n files

# Files per job
files_per_job=8

# Calculate the number of jobs
num_jobs=$(( (${#listeoffiles[@]} + files_per_job - 1) / files_per_job ))

# Loop over batches of files
for ((job=0; job<num_jobs; job++)); do
    start_idx=$((job * files_per_job))
    end_idx=$((start_idx + files_per_job - 1))

    # Ensure we don't exceed the total number of files
    if [ $end_idx -ge ${#listeoffiles[@]} ]; then
        end_idx=$(( ${#listeoffiles[@]} - 1 ))
    fi

    # Extract the files for this job
    job_files=(${listeoffiles[@]:$start_idx:$files_per_job})

    # Generate a unique job name
    job_name="flag_batch_${job}.bash"

    # Create the SLURM script
    echo "#!/bin/bash" > "$job_name"
    echo "#SBATCH -t 6-00:00 -n 1 --mem 10G" >> "$job_name"
    echo "#SBATCH -o $output_dir_out/batch_${job}.out" >> "$job_name"

    # Loop over the files in this batch
    for file in "${job_files[@]}"; do
        full_path="$dir_path/$file"
        output_dir_out_file="$output_dir_out/$file"
        mkdir -p "$output_dir_out_file"
        echo "python /pbs/home/j/jlavoisier/flaginator/flaginator/treatment/all_events/flaginator_all_events.py $full_path" >> "$job_name"
    done

    # Submit the job
    sbatch "$job_name"
    rm "$job_name"
done