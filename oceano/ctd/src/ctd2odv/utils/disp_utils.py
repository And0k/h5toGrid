import numpy as np
import pandas as pd


def num_to_hex(n):
    """Converts an integer 0-255 to a two-digit hex string."""
    # Ensure input is within valid range and integer
    n_int = int(round(max(0, min(255, n))))
    return format(n_int, '02x')

def interpolate_color(color1_rgb, color2_rgb, factor):
    """Linearly interpolates between two RGB colors."""
    # Clamp factor to [0, 1]
    factor = max(0.0, min(1.0, factor))
    r1, g1, b1 = color1_rgb
    r2, g2, b2 = color2_rgb
    r = r1 + (r2 - r1) * factor
    g = g1 + (g2 - g1) * factor
    b = b1 + (b2 - b1) * factor
    return (r, g, b)

def rgb_to_hex(rgb_tuple):
    """Converts an RGB tuple to a hex color string."""
    r, g, b = rgb_tuple
    return f"#{num_to_hex(r)}{num_to_hex(g)}{num_to_hex(b)}"


# --- Styling Function --- (Modified for split normalization)
def style_outliers(s, low_q=None, high_q=None, q=0.05):
    """
    Styles outliers based on separate normalization for low/high ranges

    1. Low outliers (bottom 5%) should be colored on a scale from blue (at column minimum) to white
    (approaching the 5th percentile, `q_low`).
    2. High outliers (top 5%) should be colored on a scale from white (approaching the 95th percentile,
    `q_high`) to red (at column maximum).
    3. Values between the 5th and 95th percentiles should not be colored.
    """
    q_low = s.quantile(low_q or q)
    q_high = s.quantile(high_q or 1-q)
    s_min, s_max = s.min(), s.max()

    # Define colors
    blue_rgb = (0, 0, 255)
    white_rgb = (255, 255, 255)
    red_rgb = (255, 0, 0)

    # Initialize styles as empty strings
    styles = [''] * len(s)

    # Calculate ranges, handle potential division by zero
    range_low = q_low - s_min
    range_high = s_max - q_high

    # Apply styles only to outliers
    for i, v in s.items():
        if pd.isna(v):
            continue  # Skip NaN values

        try:
            idx_pos = s.index.get_loc(i)
            # Handle cases where get_loc returns slice or array (non-unique index)
            if isinstance(idx_pos, (slice, np.ndarray)):
                # A more robust solution would iterate through positions if needed
                continue # Skip non-unique indices

            # if the index corresponds to an outlier
            if v < q_low:
                # Normalize within [s_min, q_low] -> [0, 1]
                factor = (v - s_min) / range_low if range_low > 0 else 0.5
                # Interpolate between blue and white
                rgb_color = interpolate_color(blue_rgb, white_rgb, factor)
            elif v > q_high:
                # Normalize within [q_high, s_max] -> [0, 1]
                factor = (v - q_high) / range_high if range_high > 0 else 0.5
                # Interpolate between white and red
                rgb_color = interpolate_color(white_rgb, red_rgb, factor)
            else:
                continue  # No style for non-outliers
            color_hex = rgb_to_hex(rgb_color)

            if color_hex and isinstance(idx_pos, int):
                styles[idx_pos] = f'background-color: {color_hex}'

        except KeyError:
            pass # Should not happen with s.items()
    # df.style.apply expects a list/array of styles of the same shape
    return styles

# columns/rows/header properties
style_props_common = [
    ("line-height", "1"),
    ("font-size", "12px"),
    ("padding", "0 6px"),  # decreased only vertical padding
]
my_df_style = [
    {"selector": "td", "props": style_props_common[:-2]},
    {"selector": "tr", "props": style_props_common},
    {
        "selector": "th",
        "props": style_props_common
        + [
            ("max-width", "200px"),  # Optional: Limit max width to encourage wrapping
            ("word-wrap", "break-word"),
            ("white-space", "normal"),
        ],
    },
    {
        "selector": "td:hover",
        "props": [("background-color", "white"), ("font-weight", "bolder")],
    },
]


# Variant with matplotlib
if False:
    import matplotlib.colors
    import matplotlib.pyplot as plt

    # Function to style outliers in a column
    def style_outliers(s, cmap_name='viridis', low_q=0.05, high_q=0.95):
        """
        Styles outliers in a Series with a background color based on a colormap.
        Usage:
        # Apply the styling function column-wise
        df.style.apply(style_outliers, cmap_name='viridis', axis=0)
        """
        q_low = s.quantile(low_q)
        q_high = s.quantile(high_q)
        is_outlier = (s < q_low) | (s > q_high)

        cmap = plt.get_cmap(cmap_name)
        # Normalize based on the full range of the column for continuous color
        norm = matplotlib.colors.Normalize(vmin=s.min(), vmax=s.max())

        # Initialize styles as empty strings
        styles = [''] * len(s)

        # Apply styles only to outliers
        for i, v in s.items(): # Use items() to get index and value
            if is_outlier.get(i, False): # Check if the index exists in the boolean Series
                color = matplotlib.colors.rgb2hex(cmap(norm(v)))
                styles[i] = f'background-color: {color}'

        return pd.Series(styles, index=s.index) # Return styles as a Series with the original index
