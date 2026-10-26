"""
Optimal workflow for working with EMODnet Baltic Sea bathymetry:
1. Manually download tiles once
2. Cache them locally
3. Use fast local interpolation for all subsequent queries
This provides maximum speed, reliability, and resolution.
"""

import numpy as np
import xarray as xr
from scipy.interpolate import RegularGridInterpolator
from pathlib import Path
from typing import Dict, Tuple, List
import json


class EMODNetBathymetry:
    """
    Optimized bathymetry handler using pre-downloaded EMODnet tiles.
    This approach provides the best performance and maximum resolution.
    """

    def __init__(self, tiles_dir="./emodnet_tiles"):
        """
        Initialize with directory containing downloaded NetCDF tiles.

        Parameters:
        -----------
        tiles_dir : str
            Directory with downloaded .nc files
        """
        self.tiles_dir = Path(tiles_dir)
        self.tiles_dir.mkdir(exist_ok=True)

        # Cache for loaded data
        self.interpolators: Dict[str, RegularGridInterpolator] = {}
        self.tile_bounds: Dict[str, Tuple[float, float, float, float]] = {}
        self.datasets: Dict[str, xr.Dataset] = {}

        # Load tile metadata
        self._scan_available_tiles()

        print(f"Initialized with {len(self.tile_bounds)} available tiles")

    def _scan_available_tiles(self):
        """
        Scan directory for available NetCDF tiles and extract their bounds.
        """
        for nc_file in self.tiles_dir.glob("*.nc"):
            try:
                ds = xr.open_dataset(nc_file)

                # Detect coordinate variables
                lat_var = self._find_coord(ds, ["lat", "latitude", "y"])
                lon_var = self._find_coord(ds, ["lon", "longitude", "x"])

                if lat_var and lon_var:
                    lats = ds[lat_var].values
                    lons = ds[lon_var].values

                    bounds = (float(lons.min()), float(lons.max()), float(lats.min()), float(lats.max()))

                    tile_id = nc_file.stem
                    self.tile_bounds[tile_id] = bounds

                    print(
                        f"Found tile: {tile_id} - "
                        f"Lon: [{bounds[0]:.2f}, {bounds[1]:.2f}], "
                        f"Lat: [{bounds[2]:.2f}, {bounds[3]:.2f}]"
                    )

                ds.close()

            except Exception as e:
                print(f"Warning: Could not process {nc_file.name}: {e}")

    def _find_coord(self, ds: xr.Dataset, candidates: List[str]) -> str:
        """Find coordinate variable from list of candidates."""
        for name in candidates:
            if name in ds.coords or name in ds.variables:
                return name
        return None

    def _load_tile(self, tile_id: str):
        """
        Load a tile into memory and create interpolator.
        """
        if tile_id in self.interpolators:
            return  # Already loaded

        nc_file = self.tiles_dir / f"{tile_id}.nc"
        if not nc_file.exists():
            raise FileNotFoundError(f"Tile {tile_id} not found at {nc_file}")

        # Open dataset
        ds = xr.open_dataset(nc_file)

        # Find variables
        depth_var = self._find_coord(ds, ["elevation", "z", "depth", "bat"])
        lat_var = self._find_coord(ds, ["lat", "latitude", "y"])
        lon_var = self._find_coord(ds, ["lon", "longitude", "x"])

        # Extract arrays
        lats = ds[lat_var].values
        lons = ds[lon_var].values
        depths = ds[depth_var].values

        # Handle 2D depth array
        if depths.ndim == 2:
            if depths.shape != (len(lats), len(lons)):
                if depths.shape == (len(lons), len(lats)):
                    depths = depths.T

        # Create interpolator
        interpolator = RegularGridInterpolator(
            (lats, lons), depths, method="linear", bounds_error=False, fill_value=np.nan
        )

        self.interpolators[tile_id] = interpolator
        self.datasets[tile_id] = ds

        print(
            f"Loaded tile {tile_id}: {len(lats)}x{len(lons)} grid, "
            f"Resolution: ~{(lats[1] - lats[0]) * 60:.3f} arc-min"
        )

    def _find_tile_for_point(self, lon: float, lat: float) -> str:
        """
        Find which tile contains a given point.
        """
        for tile_id, (lon_min, lon_max, lat_min, lat_max) in self.tile_bounds.items():
            if lon_min <= lon <= lon_max and lat_min <= lat <= lat_max:
                return tile_id
        return None

    def get_depth(self, lons: np.ndarray, lats: np.ndarray, preload_tiles: bool = True) -> np.ndarray:
        """
        Get sea depths for given coordinates.

        Parameters:
        -----------
        lons : array-like
            Longitude coordinates (degrees East)
        lats : array-like
            Latitude coordinates (degrees North)
        preload_tiles : bool
            If True, preload all needed tiles at once

        Returns:
        --------
        np.ndarray : Depths (negative = below sea level)
        """
        lons = np.atleast_1d(lons)
        lats = np.atleast_1d(lats)

        if len(lats) != len(lons):
            raise ValueError("lats and lons must have same length")

        # Find all needed tiles
        needed_tiles = set()
        for lon, lat in zip(lons, lats):
            tile_id = self._find_tile_for_point(lon, lat)
            if tile_id:
                needed_tiles.add(tile_id)

        if not needed_tiles:
            print("Warning: No tiles found for given coordinates")
            return np.full(len(lats), np.nan)

        # Preload tiles if requested
        if preload_tiles:
            for tile_id in needed_tiles:
                if tile_id not in self.interpolators:
                    self._load_tile(tile_id)

        # Interpolate depths
        depths = np.full(len(lats), np.nan)

        for i, (lon, lat) in enumerate(zip(lons, lats)):
            tile_id = self._find_tile_for_point(lon, lat)

            if tile_id and tile_id in self.interpolators:
                try:
                    depth = self.interpolators[tile_id]([[lat, lon]])[0]
                    if not np.isnan(depth):
                        depths[i] = depth
                except Exception as e:
                    print(f"Warning: Interpolation failed for ({lon}, {lat}): {e}")

        return depths

    def get_tile_info(self) -> Dict:
        """
        Get information about available tiles.
        """
        return {"total_tiles": len(self.tile_bounds), "tiles": self.tile_bounds}

    def download_instructions(self):
        """
        Print instructions for downloading tiles.
        """
        print("\n" + "=" * 70)
        print("INSTRUCTIONS FOR DOWNLOADING EMODnet BALTIC SEA TILES")
        print("=" * 70)
        print("1. Go to: https://portal.emodnet-bathymetry.eu/")
        print("2. Click on 'Data' → 'Download DTM tiles'")
        print("3. For Baltic Sea, download these tiles:")
        print("   - Tiles covering coordinates: 9°E-31°E, 53°N-66°N")
        print("   - Recommended tiles: C3-C6, D3-D5, B4-B6, A4-A5")
        print("4. Select format: NetCDF")
        print("5. Save files to:", self.tiles_dir.absolute())
        print("6. File naming: Keep original names (e.g., 'C4_2024.nc')")
        print("Direct download link:")
        print("https://portal.emodnet-bathymetry.eu/#downloads")
        print("Alternative: Use QGIS to visualize coverage first:")
        print("- Add WCS Layer: https://ows.emodnet-bathymetry.eu/wcs")
        print("- Identify exact tiles needed")
        print("=" * 70 + "\n")

    def close_all(self):
        """Close all open datasets."""
        for ds in self.datasets.values():
            ds.close()
        self.datasets.clear()
        self.interpolators.clear()


# Example usage
if __name__ == "__main__":
    # Initialize
    bath = EMODNetBathymetry(tiles_dir=r"B:\Public\=info=\_charts\Baltic_EMODnet_Bathymetry\2024")

    # If no tiles found, show download instructions
    if not bath.tile_bounds:
        bath.download_instructions()
    else:
        # Example coordinates across Baltic Sea
        test_lons = np.array([18.0686, 24.7536, 12.5, 20.5, 26.0])
        test_lats = np.array([59.3293, 59.4370, 55.0, 63.5, 60.0])

        print("\nGetting depths for test coordinates...")
        depths = bath.get_depth(test_lons, test_lats)

        # Display results
        print("\nResults:")
        print("-" * 70)
        for lon, lat, depth in zip(test_lons, test_lats, depths):
            if np.isnan(depth):
                status = "No data"
            elif depth < 0:
                status = f"Depth: {-depth:.1f} m"
            else:
                status = f"Land elevation: {depth:.1f} m"

            print(f"Lon: {lon:7.3f}°E, Lat: {lat:6.3f}°N - {status}")

        # Show tile info
        print("\n" + "=" * 70)
        print("Available tiles:")
        for tile_id, bounds in bath.tile_bounds.items():
            print(
                f"  {tile_id}: Lon [{bounds[0]:.1f}, {bounds[1]:.1f}], Lat [{bounds[2]:.1f}, {bounds[3]:.1f}]"
            )

        bath.close_all()
