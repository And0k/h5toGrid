"""
Optimal solution: EMODnet REST API for point queries.
Minimal data transfer - returns only depth values for requested coordinates.
No need to download entire tiles or regions.
"""

import requests
import numpy as np
from typing import Union, List, Tuple, Optional
from dataclasses import dataclass

@dataclass
class DepthResult:
    """
    Container for depth query results from EMODnet.
    All depth values in meters relative to LAT (Lowest Astronomical Tide).
    """
    longitude: float
    latitude: float
    min_depth: Optional[float]
    max_depth: Optional[float]
    avg_depth: Optional[float]
    stdev: Optional[float]
    num_surfaces: Optional[int]
    smoothed: Optional[float]
    source: str  # 'emodnet' or 'gebco'

    def __str__(self):
        if self.avg_depth is None:
            return f"({self.longitude:.4f}, {self.latitude:.4f}): No data"
        return f"({self.longitude:.4f}, {self.latitude:.4f}): {self.avg_depth:.1f}m depth"


def get_depth_emodnet(lon: float, lat: float, timeout: int = 10) -> Optional[DepthResult]:
    """
    Get depth from EMODnet REST API for a single point.

    Parameters:
    -----------
    lon : float
        Longitude (degrees East)
    lat : float
        Latitude (degrees North)
    timeout : int
        Request timeout in seconds

    Returns:
    --------
    DepthResult or None
        Depth information or None if request fails

    Notes:
    ------
    - Response contains min, max, avg depth and standard deviation
    - Data is from EMODnet DTM 2024 (1/16 arc-minute resolution ~115m)
    - Depths are negative for below sea level, positive for land elevation
    - Very efficient: typically ~1-2 KB response per point
    """
    url = "https://rest.emodnet-bathymetry.eu/depth/point"

    # Construct WKT POINT geometry
    params = {
        'geom': f'POINT({lon} {lat})'
    }

    try:
        response = requests.get(url, params=params, timeout=timeout)
        response.raise_for_status()

        data = response.json()

        # EMODnet returns depths as positive values (we negate to match convention)
        return DepthResult(
            longitude=lon,
            latitude=lat,
            min_depth=-data.get('min') if data.get('min') is not None else None,
            max_depth=-data.get('max') if data.get('max') is not None else None,
            avg_depth=-data.get('avg') if data.get('avg') is not None else None,
            stdev=data.get('stdev'),
            num_surfaces=data.get('elementarySurfaces'),
            smoothed=-data.get('smoothed') if data.get('smoothed') is not None else None,
            source='emodnet'
        )

    except requests.exceptions.RequestException as e:
        print(f"EMODnet API error for ({lon}, {lat}): {e}")
        return None
    except (KeyError, ValueError) as e:
        print(f"EMODnet response parsing error for ({lon}, {lat}): {e}")
        return None


def get_depth_gebco_fallback(lon: float, lat: float, timeout: int = 10) -> Optional[DepthResult]:
    """
    Fallback: Get depth from third-party GEBCO API (opentopodata.org).

    Parameters:
    -----------
    lon : float
        Longitude (degrees East)
    lat : float
        Latitude (degrees North)
    timeout : int
        Request timeout in seconds

    Returns:
    --------
    DepthResult or None

    Notes:
    ------
    - Uses GEBCO 2020 data (15 arc-second resolution ~450m)
    - Less accurate than EMODnet for Baltic Sea
    - Free public API with rate limits
    """
    url = "https://api.opentopodata.org/v1/gebco2020"

    params = {
        'locations': f'{lat},{lon}'
    }

    try:
        response = requests.get(url, params=params, timeout=timeout)
        response.raise_for_status()

        data = response.json()

        if data['status'] == 'OK' and data['results']:
            elevation = data['results'][0]['elevation']

            return DepthResult(
                longitude=lon,
                latitude=lat,
                min_depth=elevation,
                max_depth=elevation,
                avg_depth=elevation,
                stdev=None,
                num_surfaces=None,
                smoothed=elevation,
                source='gebco'
            )

        return None

    except requests.exceptions.RequestException as e:
        print(f"GEBCO API error for ({lon}, {lat}): {e}")
        return None
    except (KeyError, ValueError) as e:
        print(f"GEBCO response parsing error for ({lon}, {lat}): {e}")
        return None


def get_depths_batch(lons: np.ndarray, lats: np.ndarray,
                     use_gebco_fallback: bool = True,
                     delay: float = 0.1) -> List[DepthResult]:
    """
    Get depths for multiple points with automatic fallback to GEBCO.

    Parameters:
    -----------
    lons : array-like
        Longitude coordinates
    lats : array-like
        Latitude coordinates
    use_gebco_fallback : bool
        If True, use GEBCO as fallback when EMODnet fails
    delay : float
        Delay between requests in seconds (be nice to the API)

    Returns:
    --------
    list of DepthResult
        Results for each point (may contain None for failed queries)

    Notes:
    ------
    - Adds small delay between requests to avoid overwhelming servers
    - Tries EMODnet first (better resolution for Baltic Sea)
    - Falls back to GEBCO if EMODnet fails
    """
    import time

    lons = np.atleast_1d(lons)
    lats = np.atleast_1d(lats)

    if len(lons) != len(lats):
        raise ValueError("lons and lats must have same length")

    results = []

    for i, (lon, lat) in enumerate(zip(lons, lats)):
        # Try EMODnet first
        result = get_depth_emodnet(lon, lat)

        # Fallback to GEBCO if needed
        if result is None and use_gebco_fallback:
            print(f"EMODnet failed for point {i+1}, trying GEBCO...")
            result = get_depth_gebco_fallback(lon, lat)

        results.append(result)

        # Be nice to the API
        if i < len(lons) - 1:
            time.sleep(delay)

    return results


def get_depth_simple(lon: float, lat: float) -> Optional[float]:
    """
    Simple function to get just the average depth value.

    Parameters:
    -----------
    lon : float
        Longitude (degrees East)
    lat : float
        Latitude (degrees North)

    Returns:
    --------
    float or None
        Average depth in meters (negative = below sea level)
    """
    result = get_depth_emodnet(lon, lat)

    if result and result.avg_depth is not None:
        return result.avg_depth

    # Try GEBCO fallback
    result = get_depth_gebco_fallback(lon, lat)
    return result.avg_depth if result else None


# Example usage
if __name__ == "__main__":
    print("="*70)
    print("SINGLE POINT QUERY - EMODnet REST API")
    print("="*70)

    # Single point query (Stockholm archipelago)
    lon, lat = 18.0686, 59.3293

    result = get_depth_emodnet(lon, lat)

    if result:
        print(f"\nCoordinates: {lon}°E, {lat}°N")
        print(f"Average depth: {result.avg_depth:.1f} m")
        for param in ["min_depth", "max_depth", "stdev"]:
            try:
                print(f"{param.replace('_', ' ')}: {getattr(result, param):.1f} m")
            except TypeError:  # unsupported format string passed to NoneType.__format__
                pass
        print(f"Grid cells used: {result.num_surfaces}")
        print(f"Source: {result.source}")

    print("\n" + "="*70)
    print("BATCH QUERY - Multiple points with fallback")
    print("="*70)

    # Multiple points
    test_lons = np.array([18.0686, 24.7536, 12.5, 20.5, 26.0])
    test_lats = np.array([59.3293, 59.4370, -55.0, -63.5, -60.0])

    results = get_depths_batch(test_lons, test_lats)

    print(f"\nQueried {len(results)} points")
    print("-" * 70)

    for i, result in enumerate(results, 1):
        if result and result.avg_depth is not None:
            depth_str = f"{abs(result.avg_depth):.1f}m {'depth' if result.avg_depth < 0 else 'elevation'}"
            print(f"{i}. {result.longitude:7.3f}°E, {result.latitude:6.3f}°N: {depth_str} ({result.source})")
        else:
            print(f"{i}. {test_lons[i-1]:7.3f}°E, {test_lats[i-1]:6.3f}°N: No data")

    print(f"\nTotal data transfer: ~{len(results) * 1.5:.1f} KB")

    print("\n" + "="*70)
    print("SIMPLE API - Just get depth value")
    print("="*70)

    depth = get_depth_simple(18.0686, 59.3293)
    print(f"\nDepth at (18.0686°E, 59.3293°N): {depth:.1f} m")