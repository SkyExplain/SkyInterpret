import numpy as np
import healpy as hp
from scipy.ndimage import map_coordinates

def image_to_map(imgs: np.ndarray, nside: int = 256) -> np.ndarray:
    """
    Inverts a Cartesian projected image batch back to Healpix maps.
    (SHAP format -> Healpix maps)
    Args:
        imgs: Input tensor of shape (N, H, W, 1) or (N, H, W).
              Expected shape for Nside 256 is roughly (N, 128, 256, 1).
        nside: The Healpix Nside resolution (default 256).
        
    Returns:
        Healpix maps of shape (N, Npix, 1).
    """
    #Inputs are (N, H, W) for processing
    if imgs.ndim == 4:
        imgs = imgs[..., 0]  #Remove channel dim temporarily for interpolation
    
    N, H, W = imgs.shape
    npix = hp.nside2npix(nside)
    
    #-----------------------------------------------
    #Generate Spherical Coordinates for every Healpix pixel
    #-----------------------------------------------
    #theta: colatitude [0, pi] (North to South)
    #phi: longitude [0, 2pi] 
    theta, phi = hp.pix2ang(nside, np.arange(npix))
    
    #-----------------------------------------------
    #Map Spherical Coordinates (theta, phi) to Image Coordinates (y, x)
    #-----------------------------------------------
    # --- Y Coordinate (Latitude) ---
    #map_to_image (cartview) maps North (theta=0) to row 0, South (theta=pi) to row H
    y_coords = (theta / np.pi) * (H - 1)
    
    # --- X Coordinate (Longitude) ---
    #map_to_image (cartview) defaults to flip='astro'.
    #Astro convention: East is Left. 
    #X axis usually spans range [180, -180] degrees.
    #phi from pix2ang is [0, 2pi].
    
    # Shift phi to be [-pi, pi] to match the standard projection center
    phi_shifted = np.where(phi > np.pi, phi - 2 * np.pi, phi)
    
    # In 'astro' projection (default), x=0 corresponds to +pi (+180 deg)
    # and x=W corresponds to -pi (-180 deg).
    # Formula: x = ((pi - phi) / (2pi)) * W
    # Let's derive: 
    # if phi = pi (left edge), x = 0
    # if phi = 0 (center), x = W/2
    # if phi = -pi (right edge), x = W
    
    x_coords = (np.pi - phi_shifted) / (2 * np.pi) * (W - 1)
    
    # Stack coordinates for interpolation: shape (2, Npix)
    coords = np.stack([y_coords, x_coords])

    #--------------------------------
    #Vectorized Interpolation
    #--------------------------------
    # We loop over the batch because N_pix is large, making a full 3D interpolation 
    # memory-heavy. Looping N times is fast enough.
    
    reconstructed_maps = np.zeros((N, npix), dtype=np.float32)
    
    for i in range(N):
        # order=1 (bilinear) is standard. order=0 is nearest neighbor.
        reconstructed_maps[i] = map_coordinates(
            imgs[i], 
            coords, 
            order=1, 
            mode='wrap' # Wrap handles the longitude edge cases (x < 0 or x > W)
        )
        
    #Restore channel dimension
    return reconstructed_maps[..., np.newaxis]