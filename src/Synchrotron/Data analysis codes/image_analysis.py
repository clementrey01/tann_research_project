import numpy as np
from scipy.ndimage import uniform_filter, map_coordinates
from skimage.filters import threshold_otsu
from sklearn.cluster import MiniBatchKMeans
from tqdm import tqdm
import warnings

warnings.filterwarnings("ignore")


class Tomography3DProcessor:
    def __init__(self, volume, target_density=None):
        """
        Initialize the 3D tomography processor.

        Parameters:
            volume : np.ndarray
                Input 3D volume (grayscale).
        """
        self.volume = volume.astype(np.float32)
        self.target_density = target_density
        self.enhanced_volume = None
        self.filtered_volume = None
        self.sauvola_binary = None
        self.kmeans_binary = None
        self.otsu_binary = None
        self.final_binary = None

    def fast_clahe_3d(self, window_size=15):
        """
        Fast approximate 3D CLAHE using vectorized local histogram normalization.

        Args:
            volume: 3D uint8 input image (0-255).
            window_size: Size of local cubic window.
            clip_limit: Clip limit for local histogram equalization (not strictly enforced here).
            nbins: Number of histogram bins.

        Returns:
            Enhanced 3D volume (uint8).
        """
        print("Applying fast CLAHE enhancement...")
        volume = self.volume.copy()
        volume = volume.astype(np.float32)
        vol_norm = volume / 255.0  # Normalize to [0,1]

        # Estimate local mean and std with uniform filter
        mean = uniform_filter(vol_norm, window_size)
        mean_sq = uniform_filter(vol_norm**2, window_size)
        std = np.sqrt(np.maximum(mean_sq - mean**2, 1e-6))

        # CLAHE-like equalization: normalize locally
        enhanced = (vol_norm - mean) / (std + 1e-6)  # Local z-score
        enhanced = np.clip(enhanced * 0.25 + 0.5, 0, 1)  # Contrast control + re-center

        enhanced_volume = (enhanced * 255).astype(np.uint8)
        self.enhanced_volume = enhanced_volume
        return enhanced_volume

    def clahe_3d_light(
        self, tile_size=(64, 64, 64), clip_limit=0.01, nbins=128, batch_size=20
    ):
        """
        Memory-efficient 3D CLAHE (Contrast Limited Adaptive Histogram Equalization)
        using coarse tile grid and linear interpolation with batch processing.

        Parameters:
            tile_size : tuple of 3 ints
                Size of tiles in (z, y, x).
            clip_limit : float
                Normalized clip limit (0–1).
            nbins : int
                Number of bins for histogram.
            batch_size : int
                Number of slices to process at once to control memory usage.

        Returns:
            ndarray
                Contrast-enhanced 3D volume.
        """

        # Normalize input to [0, 1] float32
        print("Applying light CLAHE enhancement...")
        volume = self.volume.copy()
        if volume.dtype != np.float32:
            volume = volume.astype(np.float32)
        if volume.max() > 1.0:
            volume /= 255.0

        z, y, x = volume.shape
        tz, ty, tx = tile_size

        # Compute number of tiles
        nz, ny, nx = (int(np.ceil(z / tz)), int(np.ceil(y / ty)), int(np.ceil(x / tx)))

        # Prepare histogram grid - this is the main memory structure we keep
        grid = np.zeros((nz, ny, nx, nbins), dtype=np.float32)

        # Bin edges for histogram
        bin_edges = np.linspace(0, 1, nbins + 1)

        print(f"Computing histograms for {nz}x{ny}x{nx} tiles...")
        # Fill grid with clipped histograms
        for zi in range(nz):
            for yi in range(ny):
                for xi in range(nx):
                    z0, z1 = zi * tz, min((zi + 1) * tz, z)
                    y0, y1 = yi * ty, min((yi + 1) * ty, y)
                    x0, x1 = xi * tx, min((xi + 1) * tx, x)

                    patch = volume[z0:z1, y0:y1, x0:x1].ravel()

                    hist, _ = np.histogram(patch, bins=bin_edges)
                    hist = hist.astype(np.float32)

                    # Clip histogram
                    excess = np.maximum(hist - clip_limit * patch.size, 0)
                    clipped = hist.copy()
                    clipped -= excess
                    redistributed = excess.sum() / nbins
                    clipped += redistributed

                    # CDF
                    cdf = np.cumsum(clipped)
                    cdf /= cdf[-1]  # Normalize
                    grid[zi, yi, xi] = cdf

        print(f"Processing volume in batches of {batch_size} slices...")
        # Process volume in batches to avoid memory explosion
        enhanced_volume = np.zeros_like(volume)

        for batch_start in range(0, z, batch_size):
            batch_end = min(batch_start + batch_size, z)
            batch_slices = slice(batch_start, batch_end)
            print(
                f"\rProcessing slices {batch_start + 1}-{batch_end} ({batch_end}/{z}) ",
                end="",
                flush=True,
            )

            # Get batch data
            volume_batch = volume[batch_slices]
            batch_z_size = volume_batch.shape[0]

            # Create coordinate grids for this batch only
            zz_batch, yy_batch, xx_batch = np.meshgrid(
                np.linspace(0, nz - 1, batch_z_size),
                np.linspace(0, ny - 1, y),
                np.linspace(0, nx - 1, x),
                indexing="ij",
            )

            # Process each bin separately to avoid creating huge intermediate arrays
            enhanced_batch = np.zeros_like(volume_batch)

            # Find bin indices for the entire batch
            bin_indices = (
                np.searchsorted(bin_edges, volume_batch.ravel(), side="right") - 1
            )
            bin_indices = np.clip(bin_indices, 0, nbins - 1)
            bin_indices = bin_indices.reshape(volume_batch.shape)

            # Process each unique bin index to minimize memory usage
            unique_bins = np.unique(bin_indices)

            for bin_idx in unique_bins:
                # Create mask for pixels that belong to this bin
                mask = bin_indices == bin_idx

                if not np.any(mask):
                    continue

                # Get coordinates for pixels in this bin
                coords_z = zz_batch[mask]
                coords_y = yy_batch[mask]
                coords_x = xx_batch[mask]

                # Interpolate CDF values for this bin
                interpolated_values = map_coordinates(
                    grid[..., bin_idx],
                    [coords_z, coords_y, coords_x],
                    order=1,
                    mode="nearest",
                )

                # Assign interpolated values back to the enhanced batch
                enhanced_batch[mask] = interpolated_values

            # Store the enhanced batch
            enhanced_volume[batch_slices] = enhanced_batch

            # Explicitly delete temporary arrays to free memory
            del volume_batch, zz_batch, yy_batch, xx_batch, enhanced_batch, bin_indices

        print("CLAHE enhancement complete!")
        enhanced_volume = (enhanced_volume * 255).astype(np.uint8)
        self.enhanced_volume = enhanced_volume.astype(np.float32)
        return enhanced_volume

    def guided_filter_3d(self, radius=5, beta=None):
        """
        3D Guided Filter implementation based on local mean and variance.

        Parameters:
            radius : int
                Radius of the local window.
            beta : float or None
                Regularization parameter. If None, estimated from image.

        Returns:
            np.ndarray
                Filtered 3D volume.
        """
        print("Applying 3D Guided Filter...")
        if self.enhanced_volume is not None:
            image = self.enhanced_volume.copy()
        else:
            image = self.volume.copy()

        # Local mean
        mean_I = uniform_filter(image, size=2 * radius + 1)

        # Local mean of I^2
        mean_II = uniform_filter(image**2, size=2 * radius + 1)

        # Local variance
        var_I = mean_II - mean_I**2

        if beta is None:
            # Estimate beta based on geometric mean of max and min local variances
            S2_min = np.percentile(var_I, 1)
            S2_max = np.percentile(var_I, 99)
            beta = np.sqrt(S2_min * S2_max)
            print(f"Estimated β = {beta:.4f} (from √(S2_min * S2_max))")

        # Compute a and b
        a = var_I / (var_I + beta)
        b = (1 - a) * mean_I

        # Final output
        q = a * image + b

        self.filtered_volume = q
        return q

    # def calculate_entropy(self, image):
    #     """
    #     Calculate information entropy of the image.

    #     Parameters:
    #         image : np.ndarray
    #             Input image.

    #     Returns:
    #         float
    #             Information entropy.
    #     """
    #     # Get histogram
    #     hist, _ = np.histogram(image.flatten(), bins=256, range=(0, 255))
    #     # Normalize to get probabilities
    #     p = hist / np.sum(hist)
    #     # Remove zero probabilities to avoid log(0)
    #     p = p[p > 0]
    #     # Calculate entropy
    #     entropy = -np.sum(p * np.log2(p))
    #     return entropy

    def evaluate_binarization(self, image):
        """
        Evaluate a binary volume using density deviation (to prevent over/under-segmentation)

        Parameters:
            binary (np.ndarray): Binary image.
            target_density (float): Optional target foreground density.

        Returns:
            float: error.
        """

        if self.target_density is not None:
            current_density = np.mean(image)
            density_error = abs(current_density - self.target_density)
            return density_error
        else:
            return None

    def optimize_guided_filter_radius(self, radius_range=(3, 15)):
        """
        Optimize guided filter radius based on information entropy.

        Parameters:
            radius_range : tuple
                Range of radii to test.

        Returns:
            int
                Optimal radius.
        """
        print("Optimizing guided filter radius...")
        entropies = []
        radii = range(radius_range[0], radius_range[1] + 1)

        for radius in tqdm(radii, desc="Testing radii", leave=True):
            filtered = self.guided_filter_3d(radius=radius)
            # entropy = self.calculate_entropy(filtered)
            entropy = self.evaluate_binarization(filtered)
            entropies.append(entropy)

        # Find radius with minimum entropy
        optimal_idx = np.argmin(entropies)
        optimal_radius = radii[optimal_idx]

        print(f"Optimal guided filter radius: {optimal_radius}")
        print(f"Minimum entropy: {entropies[optimal_idx]:.4f}")

        # Re-apply with optimal radius
        self.guided_filter_3d(radius=optimal_radius)

        return optimal_radius, entropies

    # def sauvola_3d(self, radius=6, c=-0.3, R=128):
    #     if self.filtered_volume is None:
    #         raise ValueError("Apply guided filter first!")
    #     print("\rApplying Sauvola clustering", end="", flush=True)
    #     volume = self.filtered_volume.copy()
    #     volume = (volume - volume.min()) / (volume.max() - volume.min()) * 255
    #     volume = volume.astype(np.float32)
    #     mean = uniform_filter(volume, size=2 * radius + 1)
    #     mean_sq = uniform_filter(volume**2, size=2 * radius + 1)
    #     std = np.sqrt(np.maximum(mean_sq - mean**2, 1e-5))
    #     threshold = mean * (1 + c * (std / R - 1))
    #     binary = volume > threshold

    #     self.sauvola_binary = binary
    #     return binary

    def sauvola_3d(self, radius_range=None, c=-0.3, R=128):
        if self.filtered_volume is None:
            raise ValueError("Apply guided filter first!")

        if radius_range is None:
            radius_range = range(2, 9)  # Default range of radii

        print("\rApplying Sauvola clustering", end="", flush=True)
        volume = self.filtered_volume.copy()
        volume = (volume - volume.min()) / (volume.max() - volume.min()) * 255
        volume = volume.astype(np.float32)

        # Initialize the binary result with zeros
        binary_result = np.zeros_like(volume, dtype=bool)

        for radius in radius_range:
            print(f"\rComputing with radius {radius}", end="", flush=True)
            mean = uniform_filter(volume, size=2 * radius + 1)
            mean_sq = uniform_filter(volume**2, size=2 * radius + 1)
            std = np.sqrt(np.maximum(mean_sq - mean**2, 1e-5))
            threshold = mean * (1 + c * (std / R - 1))
            binary = volume > threshold

            # Combine the results using logical OR
            binary_result = np.logical_or(binary_result, binary)

        self.sauvola_binary = binary_result
        return binary_result

    def otsu_3d_fast(self):
        """
        Fast 3D Otsu thresholding as an alternative to K-means.
        Much faster than K-means for simple binary segmentation.

        Returns:
            np.ndarray
                Binary image from Otsu thresholding.
        """

        print("Applying fast 3D Otsu thresholding...")

        if self.filtered_volume is None:
            raise ValueError("Apply guided filter first!")

        image = self.filtered_volume.copy()

        # Calculate Otsu threshold
        threshold = threshold_otsu(image)
        print(f"Otsu threshold: {threshold:.2f}")

        # Apply threshold
        binary = image > threshold
        self.otsu_binary = binary
        return binary

    def kmeans_3d(self, n_clusters=2, random_state=42, sample_ratio=0.1):
        """
        Fast 3D K-means clustering using MiniBatchKMeans and optional downsampling.

        Parameters:
            n_clusters : int
                Number of clusters (typically 2 for binary segmentation).
            random_state : int
                Random seed for reproducibility.
            sample_ratio : float
                Ratio of voxels to sample for clustering (0.1 = 10%).

        Returns:
            np.ndarray
                Binary image from K-means clustering.
        """
        print("Applying fast 3D K-means clustering...")

        if self.filtered_volume is None:
            raise ValueError("Apply guided filter first!")

        image = self.filtered_volume.astype(np.float32)
        flat_image = image.flatten().reshape(-1, 1)

        # Optional subsampling for faster fit
        n_samples = int(sample_ratio * flat_image.shape[0])
        idx = np.random.choice(flat_image.shape[0], n_samples, replace=False)
        sampled_pixels = flat_image[idx]

        # Use MiniBatchKMeans for speed
        kmeans = MiniBatchKMeans(
            n_clusters=n_clusters, random_state=random_state, batch_size=4096, n_init=3
        )
        kmeans.fit(sampled_pixels)

        # Predict all labels
        labels = kmeans.predict(flat_image).reshape(image.shape)

        # Determine which cluster corresponds to foreground (highest mean intensity)
        cluster_means = [np.mean(image[labels == i]) for i in range(n_clusters)]
        foreground_label = np.argmax(cluster_means)

        binary = labels == foreground_label
        self.kmeans_binary = binary
        return binary

    def optimize_sauvola_parameters(
        self, radius_range=(2, 10), c_range=(-0.6, 0.0, 0.025)
    ):
        """
        Optimize Sauvola parameters based on error or other criteria.

        Parameters:
            radius_range : tuple
                Range of radii to test.
            c_range : tuple
                (min_c, max_c, step) for c parameter.

        Returns:
            tuple
                Optimal (radius, c) parameters.
        """
        print("Optimizing Sauvola parameters...")

        if self.filtered_volume is None:
            raise ValueError("Apply guided filter first!")

        radii = range(radius_range[0], radius_range[1] + 1)
        c_values = np.arange(c_range[0], c_range[1] + c_range[2], c_range[2])

        best_error = float("inf")
        best_params = (6, -0.3)  # Default values

        results = []

        for radius in tqdm(radii, desc="Testing radii", leave=True):
            for c in c_values:
                try:
                    # Apply Sauvola with current parameters
                    binary = self.sauvola_3d(radius_range=[radius], c=c)

                    # Calculate entropy of binary result
                    error = self.evaluate_binarization(binary.astype(np.uint8) * 255)

                    results.append((radius, c, error))

                    if error < best_error:
                        best_error = error
                        best_params = (radius, c)

                except Exception as e:
                    print(f"Error with radius={radius}, c={c}: {e}")
                    continue

        print(
            f"Optimal Sauvola parameters: radius={best_params[0]}, c={best_params[1]:.2f}"
        )
        print(f"Best error: {best_error:.4f}")

        # Re-apply with optimal parameters
        self.sauvola_3d(radius_range=[best_params[0]], c=best_params[1])

        return best_params, results

    def combine_segmentations(self):
        """
        Combine Sauvola and K-means results using OR operation.

        Returns:
            np.ndarray
                Final combined binary image.
        """
        print("Combining Sauvola and K-means results...")

        if self.sauvola_binary is None or self.kmeans_binary is None:
            raise ValueError("Apply both Sauvola and K-means segmentation first!")

        # Combine using OR operation
        self.final_binary = np.logical_or(self.sauvola_binary, self.kmeans_binary)

        return self.final_binary

    def calculate_relative_density(self, binary_image):
        """
        Calculate relative density of the binary image.

        Parameters:
            binary_image : np.ndarray
                Binary image.

        Returns:
            float
                Relative density (fraction of foreground voxels).
        """
        return np.sum(binary_image) / binary_image.size

    def process_complete_pipeline(self, optimize_params=True):
        """
        Run the complete processing pipeline.

        Parameters:
            optimize_params : bool
                Whether to optimize parameters automatically.

        Returns:
            dict
                Dictionary containing all results and parameters.
        """
        print("=== Starting Complete 3D Tomography Processing Pipeline ===\n")

        results = {}
        _ = self.clahe_3d_light()
        # # Step 1: Guided Filter with optimization
        # if optimize_params:
        #     optimal_radius, entropies = self.optimize_guided_filter_radius()
        #     results["guided_filter_radius"] = optimal_radius
        #     results["guided_filter_entropies"] = entropies
        # else:
        #     self.guided_filter_3d(radius=5)
        self.guided_filter_3d(radius=5)

        # Step 2: K-means clustering
        # otsu_binary = self.otsu_3d_fast()
        kmeans_binary = self.kmeans_3d()
        results["kmeans_density"] = self.calculate_relative_density(kmeans_binary)
        # results["otsu_density"] = self.calculate_relative_density(otsu_binary)

        # Step 3: Sauvola binarization with optimization
        if optimize_params and self.target_density is not None:
            optimal_sauvola, sauvola_results = self.optimize_sauvola_parameters()
            results["sauvola_params"] = optimal_sauvola
            results["sauvola_optimization"] = sauvola_results
        else:
            self.sauvola_3d(radius_range=[6], c=-0.3)
            results["sauvola_params"] = (6, -0.3)

        results["sauvola_density"] = self.calculate_relative_density(
            self.sauvola_binary
        )

        # Step 4: Combine results
        final_binary = self.combine_segmentations()
        results["final_density"] = self.calculate_relative_density(final_binary)

        # Step 5: Calculate statistics
        results["volume_shape"] = self.volume.shape
        results["original_mean"] = np.mean(self.volume)
        results["original_std"] = np.std(self.volume)
        results["filtered_mean"] = np.mean(self.filtered_volume)
        results["filtered_std"] = np.std(self.filtered_volume)

        print("\n=== Pipeline Results ===")
        print(f"Original volume shape: {results['volume_shape']}")
        # print(f"Guided filter radius: {results['guided_filter_radius']}")
        print(
            f"Sauvola parameters: radius={results['sauvola_params'][0]}, c={results['sauvola_params'][1]:.2f}"
        )
        print(f"K-means relative density: {results['kmeans_density']:.4f}")
        print(f"Sauvola relative density: {results['sauvola_density']:.4f}")
        print(f"Final combined density: {results['final_density']:.4f}")

        return results

    def save_results(self, folder_path, filename_prefix="processed"):
        """
        Save all processing results to files.

        Parameters:
            folder_path : str
                Path to save directory.
            filename_prefix : str
                Prefix for output filenames.
        """
        print("Saving results...")

        if self.filtered_volume is not None:
            with open(f"{folder_path}{filename_prefix}_filtered.raw", "wb") as f:
                f.write(self.filtered_volume.astype(np.uint8).tobytes())

        if self.sauvola_binary is not None:
            with open(f"{folder_path}{filename_prefix}_sauvola.raw", "wb") as f:
                f.write((self.sauvola_binary.astype(np.uint8) * 255).tobytes())

        if self.kmeans_binary is not None:
            with open(f"{folder_path}{filename_prefix}_kmeans.raw", "wb") as f:
                f.write((self.kmeans_binary.astype(np.uint8) * 255).tobytes())

        if self.final_binary is not None:
            with open(f"{folder_path}{filename_prefix}_final.raw", "wb") as f:
                f.write((self.final_binary.astype(np.uint8) * 255).tobytes())

        print("Results saved successfully!")


# Example usage with your data
def main():
    # Load your data
    folder = "/home/clement/Documents/Professionnel/ENS/M2/Stage/Synchrotron/3D analysis images/"
    file = "Substack_trial.raw"

    width, height, depth = 320, 267, 300
    dtype = np.uint8
    target_density = 0.3

    print("Loading volume...")
    with open(folder + file, "rb") as f:
        volume = np.frombuffer(f.read(), dtype=dtype)

    volume = volume.reshape((depth, height, width))
    print(f"Loaded volume shape: {volume.shape}")

    # Initialize processor
    processor = Tomography3DProcessor(volume, target_density=target_density * 255)

    # Run complete pipeline with parameter optimization
    results = processor.process_complete_pipeline(optimize_params=True)

    # Save results
    processor.save_results(folder, "tomography_processed")

    return processor, results


# For quick testing without optimization
def quick_process():
    # Load your data
    folder = "/home/clement/Documents/Professionnel/ENS/M2/Stage/Synchrotron/3D analysis images/"
    file = "Substack_trial.raw"

    width, height, depth = 320, 267, 300
    dtype = np.uint8
    target_density = 0.3

    print("Loading volume...")
    with open(folder + file, "rb") as f:
        volume = np.frombuffer(f.read(), dtype=dtype)

    volume = volume.reshape((depth, height, width))

    # Initialize processor
    processor = Tomography3DProcessor(volume, target_density=target_density * 255)

    # Run pipeline with default parameters (faster)
    # processor.fast_clahe_3d(window_size=30)
    processor.clahe_3d_light()
    processor.guided_filter_3d(radius=5)
    processor.kmeans_3d()
    processor.sauvola_3d(radius_range=[1, 2, 3, 4, 5, 6, 7, 8], c=-0.2)
    processor.combine_segmentations()

    # Save results
    processor.save_results(folder, "tomography_quick")

    return processor


if __name__ == "__main__":
    # Use main() for full optimization or quick_process() for faster results
    # processor, results = main()
    processor = quick_process()  # Alternative for quick testing
