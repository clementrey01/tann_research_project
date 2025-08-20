import numpy as np
from scipy.ndimage import uniform_filter, map_coordinates
from sklearn.cluster import MiniBatchKMeans
import warnings

warnings.filterwarnings("ignore")


class Tomography2DProcessor:
    def __init__(self, image):
        """
        Initialize the 2D tomography processor.

        Parameters:
            image : np.ndarray
                Input 2D image (grayscale).
        """
        self.image = image.astype(np.float32)
        self.enhanced_image = None
        self.filtered_image = None
        self.sauvola_binary = None
        self.kmeans_binary = None
        self.otsu_binary = None
        self.final_binary = None

    def clahe_2d_light(self, tile_size=(64, 64), clip_limit=0.01, nbins=128):
        """
        Memory-efficient 2D CLAHE (Contrast Limited Adaptive Histogram Equalization)
        using coarse tile grid and linear interpolation.

        Parameters:
            tile_size : tuple of 2 ints
                Size of tiles in (height, width).
            clip_limit : float
                Normalized clip limit (0–1).
            nbins : int
                Number of bins for histogram.

        Returns:
            ndarray
                Contrast-enhanced 2D image.
        """

        print("Applying light CLAHE enhancement...")
        image = self.image.copy()

        # Normalize input to [0, 1] float32
        if image.dtype != np.float32:
            image = image.astype(np.float32)
        if image.max() > 1.0:
            image /= 255.0

        height, width = image.shape
        th, tw = tile_size

        # Compute number of tiles
        nh, nw = (int(np.ceil(height / th)), int(np.ceil(width / tw)))

        # Prepare histogram grid - this is the main memory structure we keep
        grid = np.zeros((nh, nw, nbins), dtype=np.float32)

        # Bin edges for histogram
        bin_edges = np.linspace(0, 1, nbins + 1)

        print(f"Computing histograms for {nh}x{nw} tiles...")
        # Fill grid with clipped histograms
        for hi in range(nh):
            for wi in range(nw):
                h0, h1 = hi * th, min((hi + 1) * th, height)
                w0, w1 = wi * tw, min((wi + 1) * tw, width)

                patch = image[h0:h1, w0:w1].ravel()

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
                grid[hi, wi] = cdf

        enhanced_image = np.zeros_like(image)

        # Create coordinate grids
        hh, ww = np.meshgrid(
            np.linspace(0, nh - 1, height),
            np.linspace(0, nw - 1, width),
            indexing="ij",
        )

        # Find bin indices for the entire image
        bin_indices = np.searchsorted(bin_edges, image.ravel(), side="right") - 1
        bin_indices = np.clip(bin_indices, 0, nbins - 1)
        bin_indices = bin_indices.reshape(image.shape)

        # Process each unique bin index to minimize memory usage
        unique_bins = np.unique(bin_indices)

        for bin_idx in unique_bins:
            # Create mask for pixels that belong to this bin
            mask = bin_indices == bin_idx

            if not np.any(mask):
                continue

            # Get coordinates for pixels in this bin
            coords_h = hh[mask]
            coords_w = ww[mask]

            # Interpolate CDF values for this bin
            interpolated_values = map_coordinates(
                grid[..., bin_idx],
                [coords_h, coords_w],
                order=1,
                mode="nearest",
            )

            # Assign interpolated values back to the enhanced image
            enhanced_image[mask] = interpolated_values

        print("CLAHE enhancement complete!")
        enhanced_image = (enhanced_image * 255).astype(np.uint8)
        self.enhanced_image = enhanced_image.astype(np.float32)
        return enhanced_image

    def guided_filter_2d(self, radius=5, beta=None):
        """
        2D Guided Filter implementation based on local mean and variance.

        Parameters:
            radius : int
                Radius of the local window.
            beta : float or None
                Regularization parameter. If None, estimated from image.

        Returns:
            np.ndarray
                Filtered 2D image.
        """
        print("Applying 2D Guided Filter...")
        if self.enhanced_image is not None:
            image = self.enhanced_image.copy()
        else:
            image = self.image.copy()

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

        self.filtered_image = q
        return q

    def sauvola_2d(self, radius_range=None, c=-0.3, R=128):
        """
        Apply Sauvola thresholding with multiple radii.

        Parameters:
            radius_range : range or list
                Range of radii to use for thresholding.
            c : float
                Sauvola parameter c.
            R : float
                Sauvola parameter R (dynamic range).

        Returns:
            np.ndarray
                Binary image from Sauvola thresholding.
        """
        if self.filtered_image is None:
            raise ValueError("Apply guided filter first!")

        if radius_range is None:
            radius_range = range(2, 9)  # Default range of radii

        print("Applying Sauvola thresholding...")
        image = self.filtered_image.copy()
        image = (image - image.min()) / (image.max() - image.min()) * 255
        image = image.astype(np.float32)

        # Initialize the binary result with zeros
        binary_result = np.zeros_like(image, dtype=bool)

        for radius in radius_range:
            print(f"\rComputing with radius {radius}", end="", flush=True)
            mean = uniform_filter(image, size=2 * radius + 1)
            mean_sq = uniform_filter(image**2, size=2 * radius + 1)
            std = np.sqrt(np.maximum(mean_sq - mean**2, 1e-5))
            threshold = mean * (1 + c * (std / R - 1))
            binary = image > threshold

            # Combine the results using logical OR
            binary_result = np.logical_or(binary_result, binary)

        print("\nSauvola thresholding complete!")
        self.sauvola_binary = binary_result
        return binary_result

    def kmeans_2d(self, n_clusters=2, random_state=42, sample_ratio=0.5):
        """
        Fast 2D K-means clustering using MiniBatchKMeans and optional downsampling.

        Parameters:
            n_clusters : int
                Number of clusters (typically 2 for binary segmentation).
            random_state : int
                Random seed for reproducibility.
            sample_ratio : float
                Ratio of pixels to sample for clustering (0.5 = 50%).

        Returns:
            np.ndarray
                Binary image from K-means clustering.
        """
        print("Applying fast 2D K-means clustering...")

        if self.filtered_image is None:
            raise ValueError("Apply guided filter first!")

        # Set random seed for reproducibility
        np.random.seed(random_state)

        image = self.filtered_image.astype(np.float32)
        flat_image = image.flatten().reshape(-1, 1)

        # Optional subsampling for faster fit
        n_samples = int(sample_ratio * flat_image.shape[0])
        idx = np.random.choice(flat_image.shape[0], n_samples, replace=False)
        sampled_pixels = flat_image[idx]

        # Use MiniBatchKMeans for speed
        kmeans = MiniBatchKMeans(
            n_clusters=n_clusters, random_state=random_state, batch_size=1024, n_init=3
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
                Relative density (fraction of foreground pixels).
        """
        return np.sum(binary_image) / binary_image.size

    def save_results(self, folder_path, filename_prefix="processed_2d"):
        """
        Save all processing results to files.

        Parameters:
            folder_path : str
                Path to save directory.
            filename_prefix : str
                Prefix for output filenames.
        """
        print("Saving results...")

        if self.filtered_image is not None:
            with open(f"{folder_path}{filename_prefix}_filtered.raw", "wb") as f:
                f.write(self.filtered_image.astype(np.uint8).tobytes())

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


# For quick testing
def quick_process_2d():
    """
    Quick processing function for 2D images.
    Modify the file loading section according to your data format.
    """
    # Load your data - modify this section according to your actual 2D data
    folder = "../2D analysis images/"
    file = "graded_section.raw"  # Change this to your actual 2D image file

    width, height = 2048, 9740  # Modify these dimensions for your 2D image
    dtype = np.uint8

    print("Loading 2D image...")
    try:
        with open(folder + file, "rb") as f:
            image_data = np.frombuffer(f.read(), dtype=dtype)

        # For 2D: reshape to (height, width)
        image = image_data.reshape((height, width))

    except FileNotFoundError:
        print(f"File {folder + file} not found. Creating a test image instead.")
        # Create a test image if file doesn't exist
        image = np.random.randint(0, 256, (height, width), dtype=np.uint8)

    # Initialize processor
    processor = Tomography2DProcessor(image)

    # Run pipeline
    processor.clahe_2d_light(tile_size=(32, 32))  # Smaller tiles for 2D
    processor.guided_filter_2d(radius=5)
    processor.kmeans_2d(sample_ratio=0.5)  # Higher sampling ratio for 2D
    processor.sauvola_2d(radius_range=[1, 2, 3, 4, 5, 6, 7, 8], c=-0.2)
    processor.combine_segmentations()

    # Calculate and print density
    if processor.final_binary is not None:
        density = processor.calculate_relative_density(processor.final_binary)
        print(f"Final binary image relative density: {density:.4f}")

    # Save results
    processor.save_results(folder, "graded_2d")

    return processor


if __name__ == "__main__":
    processor = quick_process_2d()
