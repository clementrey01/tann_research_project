#!/bin/bash

# Paths to files
CONFIG_DIR="../simu_params"
RESULTS_FILE="../../../data/results/results.json"
MAIN="../../microstructure_generator/main.py"
OUTPUT_PATH="../../../data/generated_microstructures"

# Parameters
NUMBER_OF_GENERATIONS=5
DIST_TYPES=("lognormal" "normal" "uniform")
MEANS=(0.04 0.08)
STDS=(0.02 0.05)
POROSITIES=(0.1 0.3)
MIN_RADIUS_THRESHOLD=0.01
MAX_RADIUS_THRESHOLD=0.1
MIN_RADII_UNIFORM=(0.01 0.04)
MAX_RADII_UNIFORM=(0.06 0.1)
DIMENSIONS=(false)

# Initialize the results file
echo '{"lognormal": [], "normal":[], "uniform": []}' > $RESULTS_FILE

# Function to generate json config file

generate_config() {
	local exp_id=$1
	local is_3d=$2
	local dist_type=$3
	local mean=$4
	local std=$5
	local min_radius=$6
	local max_radius=$7
	local target_porosity=$8
	local config_file="${CONFIG_DIR}/config_${exp_id}.json"

	# Create the distribution variable depending on type
	if [ "$dist_type"  = "uniform" ]; then
		dist_section='"size_distribution": {
		"type": "uniform",
		"min_radius": '"$min_radius"',
		"max_radius": '"$max_radius"'
	}'
	else
		dist_section='"size_distribution": {
		"type": "'"$dist_type"'",
		"mean": '"$mean"',
		"sigma": '"$std"',
		"min_radius": '"$MIN_RADIUS_THRESHOLD"',
		"max_radius": '"$MAX_RADIUS_THRESHOLD"'
	}'
	fi

	# Define domain size depending on dimension
	if [ "$is_3d" = true ]; then
		domain_size='[1.0, 1.0, 1.0]'
		resolution='[100, 100, 100]'
	else
		domain_size='[1.0, 1.0]'
		resolution='[100, 100]'
	fi

	# Generation of the whole config file
	echo '{
	"structure_type": "sphere_packing",
	"is_3d": '"$is_3d"',
	"domain_size": '"$domain_size"',
	"resolution": '"$resolution"',
	"target_porosity": '"$target_porosity"',
	"max_attempts": 1000,
	"batch_size": 100,
	"margin": 5e-3,
	'"$dist_section"',
	"move_factor": 0.05
	}' > "$config_file"

	echo "$config_file"
}

# Function to run experiment and store values in file
run_experiments() {
	local config_path=$1
	local r_squared=0
	
	# Run experiment and save output
	output=$(python3 "$MAIN" --config "$config_path" --number $NUMBER_OF_GENERATIONS --save-dist -o "$OUTPUT_PATH" 2>&1)
	echo "$output" >&2
	
	# Extract metadata path
	metadata_path=$(echo "$output" | sed 's/\x1b\[[0-9;]*m//g'  | grep -oP 'Saved metadata to: \K.*')
	
	# Check if metadata_path was found
	if [ -n "$metadata_path" ] && [ -f "$metadata_path" ]; then
		# Read R² from metadata file
		r_squared=$(jq -r '.r_squared' "$metadata_path")
		
		# If r_squared is null or empty, set a default value
		if [ "$r_squared" = "null" ] || [ -z "$r_squared" ]; then
		    r_squared=0
		    echo "Warning: r_squared is null or empty." >&2
		fi
	else
		echo "Warning: Could not find metadata file or file does not exist." >&2
	fi

	echo "$r_squared"
}

add_results() {
	local dist_type=$1
	local exp_id=$2
	local is_3d=$3
	local mean=$4
	local std=$5
	local min_radius=$6
	local max_radius=$7
	local target_porosity=$8
	local r_squared=$9

	if [ "$dist_type" = "uniform" ]; then
		jq --argjson exp_id "$exp_id" \
		--argjson is_3d "$is_3d" \
		--argjson min_radius "$min_radius" \
		--argjson max_radius "$max_radius" \
		--argjson porosity "$target_porosity" \
		--argjson r_squared "$r_squared" \
		'.uniform += [{"experiment_id": $exp_id, "is_3d": $is_3d, "porosity": $porosity,
		"min_radius": $min_radius, "max_radius": $max_radius, "r_squared": $r_squared}]' "$RESULTS_FILE" > temp.json
	else
		jq --arg type "$dist_type" \
		--argjson exp_id "$exp_id" \
		--argjson is_3d "$is_3d" \
		--argjson mean "$mean" \
		--argjson std "$std" \
		--argjson porosity "$target_porosity" \
		--argjson r_squared "$r_squared" \
		'.[$type] += [{"experiment_id": $exp_id, "is_3d": $is_3d, "porosity": $porosity,
		"mean": $mean, "sigma": $std, "r_squared": $r_squared}]' "$RESULTS_FILE" > temp.json
	fi
	
	# Move temp to Results file
	mv temp.json "$RESULTS_FILE"
	echo "Added result for experiment $exp_id" >&2
}

# Main loop to generate experiments
exp_id=1
for is_3d in "${DIMENSIONS[@]}"; do
	for dist_type in "${DIST_TYPES[@]}"; do
		for target_porosity in "${POROSITIES[@]}"; do
			if [ "$dist_type" = "uniform" ]; then
				for min_radius in "${MIN_RADII_UNIFORM[@]}"; do
					for max_radius in "${MAX_RADII_UNIFORM[@]}"; do
					    # Check if min_radius is less than max_radius
					    if (( $(echo "$min_radius < $max_radius" | bc -l) )); then
						config_file=$(generate_config $exp_id $is_3d "$dist_type" 0 0 $min_radius $max_radius $target_porosity)
						r_squared=$(run_experiments "$config_file")
						add_results "$dist_type" $exp_id $is_3d 0 0 $min_radius $max_radius $target_porosity $r_squared
						exp_id=$((exp_id+1))
					    else
						echo "Skipping configuration: min_radius ($min_radius) is not smaller than max_radius ($max_radius)."
					    fi
					done
				done
			else
				for mean in "${MEANS[@]}"; do
					for std in "${STDS[@]}"; do
						config_file=$(generate_config $exp_id $is_3d "$dist_type" $mean $std 0 0 $target_porosity)
						r_squared=$(run_experiments "$config_file")
						add_results "$dist_type" $exp_id $is_3d $mean $std 0 0 $target_porosity $r_squared
						exp_id=$((exp_id+1))
					done
				done
			fi
		done
	done
done
